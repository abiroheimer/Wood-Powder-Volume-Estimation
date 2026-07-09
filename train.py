"""
train.py -- Step 4: train a segmentation model.

Supported models:
  --model edgeconv   from-scratch DGCNN-style net (pure PyTorch, runs on
                     native Windows). Trains on fixed-size random chunks.
  --model sonata     fine-tune a head on the frozen SONATA pre-trained
                     encoder (needs the sonata package, see README).
                     Trains on whole grid-sampled scans, batch size 1.

Shared, fixed for fair comparison across the whole team:
  seed 42 | weighted cross-entropy (weights from stats.json) | AdamW |
  cosine LR schedule | best checkpoint chosen by validation mIoU.

Examples
--------
  python train.py --model edgeconv --data-dir data --out runs/edgeconv
  python train.py --model sonata   --data-dir data --out runs/sonata
"""

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import (ChunkDataset, load_scan, split_columns, augment,
                     SEED)
from models.edgeconv import EdgeConvSeg


# --------------------------------------------------------------------------- #
#  small shared utilities
# --------------------------------------------------------------------------- #
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(arg: str) -> torch.device:
    if arg != "auto":
        return torch.device(arg)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def confusion(pred: np.ndarray, gt: np.ndarray, ncls: int = 2) -> np.ndarray:
    """Rows = ground truth, cols = prediction."""
    m = np.zeros((ncls, ncls), dtype=np.int64)
    idx = gt * ncls + pred
    m += np.bincount(idx, minlength=ncls * ncls).reshape(ncls, ncls)
    return m


def metrics_from_confusion(m: np.ndarray) -> dict:
    tp = np.diag(m).astype(np.float64)
    fp = m.sum(0) - tp
    fn = m.sum(1) - tp
    iou = tp / np.maximum(tp + fp + fn, 1)
    return {"iou_non_target": float(iou[0]),
            "iou_wood_powder": float(iou[1]),
            "miou": float(iou.mean()),
            "overall_acc": float(tp.sum() / max(m.sum(), 1))}


def load_json(path):
    with open(path) as fh:
        return json.load(fh)


# --------------------------------------------------------------------------- #
#  EdgeConv training (chunk based)
# --------------------------------------------------------------------------- #
def train_edgeconv(args, device, split, weights):
    train_ds = ChunkDataset(args.data_dir, split["train"], npoints=args.npoints,
                            training=True, use_rgb=args.use_rgb,
                            chunks_per_scan=args.chunks_per_scan)
    val_ds = ChunkDataset(args.data_dir, split["val"], npoints=args.npoints,
                          training=False, use_rgb=args.use_rgb,
                          chunks_per_scan=args.val_chunks, seed=args.seed)
    # num_workers=0 is the safe default on Windows
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=args.workers, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers)

    extra = 3 if args.use_rgb else 0
    model = EdgeConvSeg(extra_feats=extra, k=args.k,
                        dropout=args.dropout).to(device)
    lr = args.lr if args.lr else 1e-3
    opt = torch.optim.AdamW(model.parameters(), lr=lr,
                            weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    crit = nn.CrossEntropyLoss(weight=weights.to(device))

    def run_val():
        model.eval()
        conf = np.zeros((2, 2), dtype=np.int64)
        with torch.no_grad():
            for pts, feats, lbl in val_dl:
                logits = model(pts.to(device), feats.to(device))
                pred = logits.argmax(-1).cpu().numpy().reshape(-1)
                conf += confusion(pred, lbl.numpy().reshape(-1))
        return metrics_from_confusion(conf)

    return model, opt, sched, crit, train_dl, run_val, {"extra_feats": extra}


def edgeconv_epoch(model, opt, crit, train_dl, device):
    model.train()
    total, nb = 0.0, 0
    for pts, feats, lbl in train_dl:
        opt.zero_grad(set_to_none=True)
        logits = model(pts.to(device), feats.to(device))
        loss = crit(logits.reshape(-1, 2), lbl.to(device).reshape(-1))
        loss.backward()
        opt.step()
        total += loss.item()
        nb += 1
    return total / max(nb, 1)


# --------------------------------------------------------------------------- #
#  SONATA training (whole scans, frozen backbone by default)
# --------------------------------------------------------------------------- #
def prepare_sonata(args, device):
    from models import sonata_seg
    sonata_seg.require_sonata()
    backbone = sonata_seg.load_backbone(device=device,
                                        download_root=args.download_root)
    head = sonata_seg.SegHead(num_classes=2, dropout=args.dropout).to(device)
    transform = sonata_seg.default_transform()
    freeze = not args.unfreeze_backbone
    if freeze:
        backbone.eval()
        for p in backbone.parameters():
            p.requires_grad_(False)
    return backbone, head, transform, freeze


def sonata_forward_scan(backbone, head, transform, arr, device, training,
                        freeze, rng=None):
    """One whole scan through SONATA. Returns (logits, labels) at the
    grid-sampled resolution plus the point structure (for up-casting)."""
    from models import sonata_seg
    xyz, rgb, label = split_columns(arr)
    if training and rng is not None:
        xyz = augment(xyz.copy(), rng)
    point = sonata_seg.build_point_dict(xyz, rgb=rgb, label=label)
    point = transform(point)
    labels_grid = point["segment"].clone().long()
    feat, out = sonata_seg.encode_full_resolution(
        backbone, point, device=device, grad=(training and not freeze))
    if freeze:
        feat = feat.detach()
    logits = head(feat)
    return logits, labels_grid.to(device), out


def train_sonata_loop(args, device, split, weights, out_dir):
    from models import sonata_seg  # noqa: F401  (validates install early)
    backbone, head, transform, freeze = prepare_sonata(args, device)
    lr = args.lr if args.lr else (1e-3 if freeze else 1e-4)
    params = head.parameters() if freeze else \
        list(head.parameters()) + list(backbone.parameters())
    # LazyLinear needs one forward pass before the optimizer sees its params
    warm = load_scan(str(Path(args.data_dir) / split["train"][0]))
    with torch.no_grad():
        sonata_forward_scan(backbone, head, transform, warm, device,
                            training=False, freeze=True)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    crit = nn.CrossEntropyLoss(weight=weights.to(device))

    log_rows, best = [], -1.0
    rng = np.random.default_rng(args.seed)
    for epoch in range(1, args.epochs + 1):
        head.train()
        if not freeze:
            backbone.train()
        order = rng.permutation(len(split["train"]))
        total = 0.0
        for i in order:
            arr = load_scan(str(Path(args.data_dir) / split["train"][i]))
            opt.zero_grad(set_to_none=True)
            logits, lbl, _ = sonata_forward_scan(
                backbone, head, transform, arr, device, True, freeze, rng)
            loss = crit(logits, lbl)
            loss.backward()
            opt.step()
            total += loss.item()
        sched.step()

        head.eval()
        conf = np.zeros((2, 2), dtype=np.int64)
        with torch.no_grad():
            for name in split["val"]:
                arr = load_scan(str(Path(args.data_dir) / name))
                logits, lbl, _ = sonata_forward_scan(
                    backbone, head, transform, arr, device, False, True)
                conf += confusion(logits.argmax(-1).cpu().numpy(),
                                  lbl.cpu().numpy())
        m = metrics_from_confusion(conf)
        train_loss = total / len(split["train"])
        print(f"epoch {epoch:3d} | loss {train_loss:.4f} | "
              f"val mIoU {m['miou']:.4f} (powder {m['iou_wood_powder']:.4f})")
        log_rows.append([epoch, sched.get_last_lr()[0], train_loss,
                         m["miou"], m["iou_non_target"],
                         m["iou_wood_powder"], m["overall_acc"]])
        state = {"model": "sonata", "head_state": head.state_dict(),
                 "backbone_state": (backbone.state_dict()
                                    if not freeze else None),
                 "freeze": freeze, "epoch": epoch, "val": m,
                 "config": vars(args)}
        torch.save(state, out_dir / "last.pt")
        if m["miou"] > best:
            best = m["miou"]
            torch.save(state, out_dir / "best.pt")
    return log_rows, best


# --------------------------------------------------------------------------- #
#  main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["edgeconv", "sonata"], required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--split", default="split.json")
    ap.add_argument("--stats", default="stats.json")
    ap.add_argument("--out", default=None, help="default: runs/<model>")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=None,
                    help="default: edgeconv 1e-3, sonata head 1e-3 / full 1e-4")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--use-rgb", action="store_true")
    ap.add_argument("--dropout", type=float, default=0.4)
    # edgeconv / chunk options
    ap.add_argument("--npoints", type=int, default=4096,
                    help="points per chunk. AGREE ON ONE VALUE WITH THE TEAM.")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--chunks-per-scan", type=int, default=8,
                    help="random train chunks drawn per scan per epoch")
    ap.add_argument("--val-chunks", type=int, default=4)
    ap.add_argument("--k", type=int, default=20, help="kNN size for EdgeConv")
    ap.add_argument("--workers", type=int, default=0,
                    help="DataLoader workers. Keep 0 on Windows.")
    # sonata options
    ap.add_argument("--unfreeze-backbone", action="store_true",
                    help="full fine-tune instead of head-only (slower)")
    ap.add_argument("--download-root", default=None,
                    help="cache dir for SONATA pretrained weights")
    args = ap.parse_args()

    seed_everything(args.seed)
    device = get_device(args.device)
    print(f"device: {device}")

    split = load_json(args.split)
    stats = load_json(args.stats)
    weights = torch.tensor(stats["class_weights"], dtype=torch.float32)
    print(f"class weights (non-target, wood-powder): "
          f"{[round(w, 3) for w in stats['class_weights']]}")

    out_dir = Path(args.out or f"runs/{args.model}")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config.json", "w") as fh:
        json.dump(vars(args), fh, indent=2, default=str)

    t0 = time.time()
    if args.model == "sonata":
        log_rows, best = train_sonata_loop(args, device, split, weights, out_dir)
    else:
        model, opt, sched, crit, train_dl, run_val, extra_cfg = \
            train_edgeconv(args, device, split, weights)
        log_rows, best = [], -1.0
        for epoch in range(1, args.epochs + 1):
            loss = edgeconv_epoch(model, opt, crit, train_dl, device)
            sched.step()
            m = run_val()
            print(f"epoch {epoch:3d} | loss {loss:.4f} | "
                  f"val mIoU {m['miou']:.4f} (powder {m['iou_wood_powder']:.4f})")
            log_rows.append([epoch, sched.get_last_lr()[0], loss, m["miou"],
                             m["iou_non_target"], m["iou_wood_powder"],
                             m["overall_acc"]])
            state = {"model": "edgeconv", "model_state": model.state_dict(),
                     "epoch": epoch, "val": m,
                     "config": {**vars(args), **extra_cfg}}
            torch.save(state, out_dir / "last.pt")
            if m["miou"] > best:
                best = m["miou"]
                torch.save(state, out_dir / "best.pt")

    with open(out_dir / "log.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["epoch", "lr", "train_loss", "val_miou",
                    "iou_non_target", "iou_wood_powder", "overall_acc"])
        w.writerows(log_rows)
    print(f"\nbest val mIoU: {best:.4f} | checkpoints + log.csv in {out_dir} "
          f"| {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
