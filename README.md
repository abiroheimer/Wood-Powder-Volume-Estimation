# Wood Powder Volume Pipeline

Point-cloud segmentation + volume calculation for the wood-powder OJT project.
`.las` scans -> binary segmentation (wood powder vs non-target) -> ground-plane
volume estimation, plus a no-AI geometric baseline.

Everything here was smoke-tested end to end on synthetic scans with known
analytic volumes (see "Validation results" below) -- the plumbing works; your
job is to run it on the real 64 scans on the GPU PC.

## Contents

```
pipeline/
├── convert_las.py          Step 1  .las/.laz -> .npy  (xyz [+rgb] + label)
├── dataset.py              Step 2  split 44/8/12, stats/class weights, loaders
├── train.py                Step 3  --model edgeconv | sonata
├── eval.py                 Step 4  full-scan mIoU + per-point predictions
├── volume_calc.py          Step 5  volume: heightmap | poisson | convexhull
├── geometric_baseline.py   Phase 1 no-AI baseline (plane -> above -> volume)
├── models/
│   ├── edgeconv.py         from-scratch DGCNN-style net (pure PyTorch)
│   └── sonata_seg.py       SONATA frozen-encoder + linear/MLP head
├── tests/make_synthetic.py fake scans with KNOWN volumes for smoke tests
└── requirements.txt
```

## Quickstart (real data)

```bash
pip install -r requirements.txt          # + torch for your CUDA, see file

# 1. convert (inspect first to confirm which field holds the label!)
python convert_las.py --input-dir raw_las --inspect
python convert_las.py --input-dir raw_las --output-dir data \
    --label-field classification --positive-class 1        # adjust to yours

# 2. fixed split (44/8/12, seed 42) + class weights
python dataset.py split --data-dir data --out split.json
python dataset.py stats --data-dir data --split split.json --out stats.json

# 3. day-1 sanity: volume math with ground-truth labels ("oracle")
#    and the no-AI baseline. No training needed.
python volume_calc.py --data-dir data --split split.json --subset val \
    --labels gt --out volumes_oracle_val.csv
python geometric_baseline.py --data-dir data --split split.json --subset val

# 4. train
python train.py --model edgeconv --data-dir data --split split.json \
    --stats stats.json --epochs 100
# SONATA (after "SONATA setup" below):
python train.py --model sonata --data-dir data --split split.json \
    --stats stats.json --epochs 50

# 5. evaluate on val while iterating; touch test ONCE at the very end
python eval.py --ckpt runs/edgeconv/best.pt --data-dir data \
    --split split.json --subset val
python eval.py --ckpt runs/edgeconv/best.pt --data-dir data \
    --split split.json --subset test

# 6. volumes from predictions (+ error columns once you have true volumes)
python volume_calc.py --data-dir data --split split.json --subset test \
    --labels results/edgeconv/preds --gt-volumes gt_volumes.json
```

`gt_volumes.json` is simply `{"scan_stem": volume_in_m3, ...}`.

## Smoke test (no real data needed)

```bash
python tests/make_synthetic.py --out-dir raw_las_synth --n-scans 6
python convert_las.py --input-dir raw_las_synth --output-dir data_synth --with-rgb
python dataset.py split --data-dir data_synth --out split.json
python dataset.py stats --data-dir data_synth --split split.json --out stats.json
python train.py --model edgeconv --data-dir data_synth --split split.json \
    --stats stats.json --epochs 15 --npoints 1024 --batch-size 2
python eval.py --ckpt runs/edgeconv/best.pt --data-dir data_synth \
    --split split.json --subset test
python volume_calc.py --data-dir data_synth --split split.json --subset test \
    --labels results/edgeconv/preds --gt-volumes raw_las_synth/gt_volumes.json
```

### Validation results (this exact smoke test, CPU, seed 42)

| stage | result |
|---|---|
| volume math, ground-truth labels ("oracle") | heightmap **0.22%** / poisson **0.07%** mean abs. error vs analytic hemisphere volume |
| geometric baseline (no AI) | **~21%** mean error -- it counts the clutter box + wall, which is exactly why segmentation is needed |
| EdgeConv, 12 epochs | val mIoU **0.956**, test mIoU **0.959** |
| volume from *predicted* labels | heightmap **0.56%** / poisson **0.13%** error |

## The three volume methods

* **heightmap** (default) -- rasterize pile points onto a grid aligned with
  the RANSAC ground plane, average height per 2 cm cell, morphological
  closing + nearest-neighbour fill for scan shadows, integrate. This is the
  standard surveying DEM method for stockpiles. It is much more robust to
  segmentation noise than meshing: one stray cluster of false positives
  shifts a few cells, whereas it can balloon a Poisson mesh. If stray
  *below-surface* points survive cleaning, switch `--height-stat p95`.
* **poisson** -- replicates the reference paper (normals -> Poisson mesh ->
  signed prism summation to the plane). Keep it for direct comparability
  with the baseline's 17.5% figure.
* **convexhull** -- upper-bound sanity check. Piles aren't convex, so this
  should always be >= the others; if it isn't, something is wrong upstream.

Report **oracle vs predicted** volume error side by side: oracle error is
the floor imposed by the volume math itself; the gap between them is what
better segmentation can still buy.

## Model choice & licenses (verified July 2026)

| model | code license | pretrained weights | verdict |
|---|---|---|---|
| EdgeConv/DGCNN (ours, from scratch) | this repo | none needed | safe everywhere, Windows-native |
| SONATA | Apache-2.0 | **CC BY-NC 4.0 (non-commercial!)** | fine for the OJT *research* comparison; flag to mentors before any commercial use. Long-term fix: self-pretrain with Pointcept (Apache) on license-clean data |
| PointMamba | **Apache-2.0** (repo README's MIT mention is outdated -- LICENSE file is Apache) | ShapeNet ckpts carry dataset terms; train from scratch | good Mamba-track option; needs `mamba_ssm` => WSL2 |
| HydraMamba | Apache-2.0 | -- | repo too immature (3 commits, classification demo only); stretch goal |
| PCM (PointCloudMamba) | **no LICENSE file** | -- | rejected: unlicensed = all rights reserved |
| RandLA-Net | NC | -- | rejected per project constraint |

Note: SONATA *is* a self-supervised-pretrained PTv3 encoder. Since a
teammate runs supervised PTv3, frame your SONATA run as the "does
pretraining help at n=64?" ablation -- that's a stronger story than a
fourth architecture anyway.

## SONATA setup

Native Windows lacks `flash-attn` wheels, but SONATA officially supports a
no-flash config (`enable_flash=False`), which `models/sonata_seg.py` falls
back to automatically. Still, WSL2 + Ubuntu is the smoothest route:

```bash
# inside WSL2, with the CUDA torch already installed
pip install spconv-cu121 huggingface_hub timm
pip install torch-scatter -f https://data.pyg.org/whl/torch-<TORCH_VER>+cu121.html
git clone https://github.com/facebookresearch/sonata
cd sonata && python setup.py install
# optional but faster: pip install flash-attn --no-build-isolation
```

First run downloads the pretrained encoder from HuggingFace
(`facebook/sonata`). Default training freezes the encoder and trains only
the small head (`--unfreeze-backbone` for full fine-tuning at lr 1e-4).

## Team-consistency contract

For results to be comparable across the five of you, everyone must share:

1. the same `split.json` (generate once, commit it, never regenerate);
2. seed 42;
3. the same class weights (`stats.json`);
4. the same points-per-chunk if the model is chunk-based (default 4096);
5. test set evaluated exactly once, at the end.

## Troubleshooting

* `laspy` can't read `.laz` -> `pip install "laspy[lazrs]"`.
* Wrong/empty labels after convert -> run `--inspect` and set
  `--label-field` / `--positive-class` accordingly.
* DataLoader hangs on Windows -> keep `--workers 0` (default).
* CUDA OOM (edgeconv) -> lower `--batch-size`, then `--npoints`, then `--k`.
* CUDA OOM (sonata) -> it grid-samples at 2 cm; increase the grid size in
  `sonata.transform.default()` or crop scans.
* Geometric baseline picks the wrong plane -> lower `--plane-thresh` or
  check the scan actually contains mostly floor.
* Volumes look too small and `n_pile_clean << n_pile_raw` -> clustering is
  fragmenting; pass an explicit `--dbscan-eps` (meters).
