"""
eval.py -- Step 5a: evaluate a trained model on WHOLE scans.

Runs full-scan inference (all ~300k points, not just one chunk), computes
mIoU / per-class IoU / overall accuracy, and writes one predicted label per
original point to  <out>/preds/<scan>_pred.npy  -- exactly what
volume_calc.py consumes next.

The locked test split must only be evaluated ONCE, at the very end:
  python eval.py --ckpt runs/edgeconv/best.pt --data-dir data --subset test
Use --subset val for any intermediate checks.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dataset import load_scan, split_columns, full_scan_chunks, SEED
from models.edgeconv import EdgeConvSeg
from train import confusion, metrics_from_confusion, get_device, load_json


def predict_edgeconv(model, arr, npoints, passes, use_rgb, device):
    """Chunk-cover the scan `passes` times and vote by summing logits."""
    n = arr.shape[0]
    votes = np.zeros((n, 2), dtype=np.float32)
    with torch.no_grad():
        for sel, pts, feats in full_scan_chunks(arr, npoints, passes,
                                                use_rgb, seed=SEED):
            logits = model(pts.unsqueeze(0).to(device),
                           feats.unsqueeze(0).to(device))
            votes[sel] += logits[0].softmax(-1).cpu().numpy()
    return votes.argmax(-1).astype(np.uint8)


def predict_sonata(backbone, head, transform, arr, device):
    from models import sonata_seg
    xyz, rgb, label = split_columns(arr)
    point = sonata_seg.build_point_dict(xyz, rgb=rgb, label=label)
    point = transform(point)
    with torch.no_grad():
        feat, out = sonata_seg.encode_full_resolution(backbone, point,
                                                      device=device, grad=False)
        logits = head(feat)
        # map grid-sampled predictions back to every original point
        full = sonata_seg.upcast_to_original(logits, out)
        return full.argmax(-1).cpu().numpy().astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="e.g. runs/edgeconv/best.pt")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--split", default="split.json")
    ap.add_argument("--subset", choices=["val", "test"], default="test")
    ap.add_argument("--out", default=None, help="default: results/<model>")
    ap.add_argument("--passes", type=int, default=3,
                    help="voting passes for chunk models (edgeconv)")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = get_device(args.device)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model_name = ckpt["model"]
    out_dir = Path(args.out or f"results/{model_name}")
    (out_dir / "preds").mkdir(parents=True, exist_ok=True)

    if model_name == "edgeconv":
        use_rgb = bool(cfg.get("use_rgb", False))
        model = EdgeConvSeg(extra_feats=cfg.get("extra_feats", 3 if use_rgb else 0),
                            k=cfg.get("k", 20)).to(device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        npoints = cfg.get("npoints", 4096)
    elif model_name == "sonata":
        from models import sonata_seg
        backbone = sonata_seg.load_backbone(
            device=device, download_root=cfg.get("download_root"))
        if ckpt.get("backbone_state"):
            backbone.load_state_dict(ckpt["backbone_state"])
        backbone.eval()
        head = sonata_seg.SegHead(num_classes=2).to(device)
        # LazyLinear: one dummy forward to materialize, then load weights
        transform = sonata_seg.default_transform()
        warm_name = load_json(args.split)[args.subset][0]
        warm = load_scan(str(Path(args.data_dir) / warm_name))
        with torch.no_grad():
            xyz, rgb, lbl = split_columns(warm)
            p = sonata_seg.build_point_dict(xyz, rgb=rgb, label=lbl)
            f, _ = sonata_seg.encode_full_resolution(backbone, transform(p),
                                                     device=device)
            head(f)
        head.load_state_dict(ckpt["head_state"])
        head.eval()
    else:
        raise ValueError(f"unknown model in checkpoint: {model_name}")

    split = load_json(args.split)
    files = split[args.subset]
    print(f"evaluating {model_name} on {args.subset} set "
          f"({len(files)} scans) ...")

    conf_total = np.zeros((2, 2), dtype=np.int64)
    per_file = {}
    for name in files:
        arr = load_scan(str(Path(args.data_dir) / name))
        _, _, gt = split_columns(arr)
        if model_name == "edgeconv":
            pred = predict_edgeconv(model, arr, npoints, args.passes,
                                    use_rgb, device)
        else:
            pred = predict_sonata(backbone, head, transform, arr, device)
        np.save(out_dir / "preds" / f"{Path(name).stem}_pred.npy", pred)
        c = confusion(pred, gt)
        conf_total += c
        m = metrics_from_confusion(c)
        per_file[name] = m
        print(f"  {name:32s} mIoU {m['miou']:.4f} | "
              f"powder IoU {m['iou_wood_powder']:.4f}")

    overall = metrics_from_confusion(conf_total)
    print("\n=== overall ===")
    for k, v in overall.items():
        print(f"  {k:16s} {v:.4f}")

    with open(out_dir / f"metrics_{args.subset}.json", "w") as fh:
        json.dump({"overall": overall, "per_file": per_file,
                   "ckpt": str(args.ckpt)}, fh, indent=2)
    print(f"\npredictions -> {out_dir/'preds'}   "
          f"metrics -> {out_dir}/metrics_{args.subset}.json")
    print("next step:  python volume_calc.py --data-dir <data> "
          f"--labels {out_dir/'preds'} --split split.json --subset {args.subset}")


if __name__ == "__main__":
    main()
