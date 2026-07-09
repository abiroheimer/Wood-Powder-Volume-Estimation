"""
dataset.py -- Step 2: shared data loading for ALL models.

Everything every model needs lives here so that experiments stay comparable:
  * fixed train/val/test split          ->  python dataset.py split ...
  * class weights for the loss          ->  python dataset.py stats ...
  * one Dataset class (ChunkDataset)    ->  used by train.py for every model
  * full-scan inference helper          ->  used by eval.py

Data convention (produced by convert_las.py):
  .npy of shape (N, 4) = [x, y, z, label]  or (N, 7) = [x, y, z, r, g, b, label]

Team consistency contract (do not change without telling everyone):
  seed = 42, split file = split.json, normalization = center + unit sphere,
  loss weights from stats.json, npoints identical across models.
"""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

try:
    import torch
    from torch.utils.data import Dataset
except ImportError:  # allow split/stats to run without torch installed
    torch = None
    Dataset = object

SEED = 42


# --------------------------------------------------------------------------- #
#  basic helpers
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=None)
def load_scan(path: str) -> np.ndarray:
    """Load one converted scan, cached in RAM (64 scans x ~5-10 MB is fine)."""
    return np.load(path).astype(np.float32)


def split_columns(arr: np.ndarray):
    """(N,4) or (N,7) array -> xyz (N,3), rgb (N,3) or None, label (N,)"""
    xyz = arr[:, :3]
    label = arr[:, -1].astype(np.int64)
    rgb = arr[:, 3:6] if arr.shape[1] == 7 else None
    return xyz, rgb, label


def normalize_chunk(xyz: np.ndarray):
    """Zero-center and scale to the unit sphere. Returns normalized copy."""
    centroid = xyz.mean(axis=0, keepdims=True)
    xyz = xyz - centroid
    scale = np.max(np.linalg.norm(xyz, axis=1)) + 1e-8
    return xyz / scale


def augment(xyz: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Training-time augmentation for piles on a floor: rotate around the
    vertical axis, mirror in x/y, small scaling and jitter. Never rotate
    around x/y -- gravity direction is meaningful for this task."""
    theta = rng.uniform(0, 2 * np.pi)
    c, s = np.cos(theta), np.sin(theta)
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
    xyz = xyz @ rot.T
    if rng.random() < 0.5:
        xyz[:, 0] *= -1
    if rng.random() < 0.5:
        xyz[:, 1] *= -1
    xyz = xyz * rng.uniform(0.9, 1.1)
    xyz = xyz + np.clip(rng.normal(0, 0.005, xyz.shape), -0.02, 0.02).astype(np.float32)
    return xyz


# --------------------------------------------------------------------------- #
#  split + stats (run once, share the json files with the whole team)
# --------------------------------------------------------------------------- #
def make_split(data_dir: str, out: str, seed: int = SEED,
               counts=(44, 8, 12)) -> dict:
    files = sorted(p.name for p in Path(data_dir).glob("*.npy"))
    n = len(files)
    if n == 0:
        raise FileNotFoundError(f"no .npy scans in {data_dir}")
    n_train, n_val, n_test = counts
    if n != sum(counts):
        # keep the same ratios if the dataset isn't exactly 64 files
        n_test = max(1, round(n * counts[2] / sum(counts)))
        n_val = max(1, round(n * counts[1] / sum(counts)))
        n_train = n - n_val - n_test
        print(f"WARNING: {n} scans found (expected {sum(counts)}). "
              f"Using split {n_train}/{n_val}/{n_test}.")
    rng = np.random.default_rng(seed)
    order = list(files)
    rng.shuffle(order)
    split = {"seed": seed,
             "train": sorted(order[:n_train]),
             "val": sorted(order[n_train:n_train + n_val]),
             "test": sorted(order[n_train + n_val:])}
    with open(out, "w") as fh:
        json.dump(split, fh, indent=2)
    print(f"wrote {out}: {len(split['train'])} train / "
          f"{len(split['val'])} val / {len(split['test'])} test")
    print("TEST SET IS LOCKED. Do not look at it until the final evaluation.")
    return split


def make_stats(data_dir: str, split_file: str, out: str) -> dict:
    """Count classes over the TRAIN scans only and derive loss weights.
    weight_c = total / (num_classes * count_c)  (balanced inverse frequency)"""
    with open(split_file) as fh:
        split = json.load(fh)
    counts = np.zeros(2, dtype=np.int64)
    for name in split["train"]:
        _, _, label = split_columns(load_scan(str(Path(data_dir) / name)))
        counts += np.bincount(label, minlength=2)
    weights = counts.sum() / (2.0 * np.maximum(counts, 1))
    stats = {"train_counts": {"non_target": int(counts[0]), "wood_powder": int(counts[1])},
             "class_weights": [float(weights[0]), float(weights[1])]}
    with open(out, "w") as fh:
        json.dump(stats, fh, indent=2)
    print(f"wrote {out}: counts={counts.tolist()}  weights={np.round(weights, 3).tolist()}")
    return stats


# --------------------------------------------------------------------------- #
#  the one shared Dataset (fixed-size chunks) -- used by every chunk model
# --------------------------------------------------------------------------- #
class ChunkDataset(Dataset):
    """Serves fixed-size random chunks of scans.

    A 'chunk' is `npoints` points sampled uniformly at random from a scan.
    Because the sample is uniform over the whole scan, each chunk has nearly
    the same centroid/scale as the full scan, so per-chunk normalization
    matches full-scan normalization -- this is what makes train-time chunks
    and eval-time chunks consistent.
    """

    def __init__(self, data_dir, files, npoints=4096, training=True,
                 use_rgb=False, chunks_per_scan=8, seed=SEED):
        self.paths = [str(Path(data_dir) / f) for f in files]
        self.npoints = npoints
        self.training = training
        self.use_rgb = use_rgb
        # validation also supports multiple chunks per scan; they are
        # deterministic (seeded by index) so val mIoU is comparable per epoch
        self.chunks_per_scan = chunks_per_scan
        self.seed = seed

    def __len__(self):
        return len(self.paths) * self.chunks_per_scan

    def __getitem__(self, idx):
        path = self.paths[idx // self.chunks_per_scan]
        arr = load_scan(path)
        xyz, rgb, label = split_columns(arr)
        n = xyz.shape[0]

        if self.training:
            rng = np.random.default_rng()          # fresh randomness each epoch
        else:
            rng = np.random.default_rng(self.seed + idx)  # deterministic val

        replace = n < self.npoints
        sel = rng.choice(n, self.npoints, replace=replace)
        xyz, label = xyz[sel].copy(), label[sel]
        feats = rgb[sel].copy() if (self.use_rgb and rgb is not None) else None

        if self.training:
            xyz = augment(xyz, rng)
        xyz = normalize_chunk(xyz)

        pts = torch.from_numpy(xyz.astype(np.float32))
        lbl = torch.from_numpy(label)
        if feats is not None:
            return pts, torch.from_numpy(feats), lbl
        return pts, torch.zeros(self.npoints, 0), lbl


# --------------------------------------------------------------------------- #
#  full-scan inference: cover every point of a 300k-point scan with chunks
# --------------------------------------------------------------------------- #
def full_scan_chunks(arr: np.ndarray, npoints: int, passes: int = 3,
                     use_rgb: bool = False, seed: int = SEED):
    """Yield (orig_indices, pts_tensor, feats_tensor) chunks that together
    cover every point of the scan `passes` times (different random grouping
    each pass -> simple test-time vote that stabilizes chunk-border points)."""
    xyz, rgb, _ = split_columns(arr)
    n = xyz.shape[0]
    for p in range(passes):
        rng = np.random.default_rng(seed + p)
        order = rng.permutation(n)
        pad = (-n) % npoints
        if pad:
            order = np.concatenate([order, rng.choice(n, pad, replace=True)])
        for start in range(0, len(order), npoints):
            sel = order[start:start + npoints]
            chunk = normalize_chunk(xyz[sel].copy())
            pts = torch.from_numpy(chunk.astype(np.float32))
            if use_rgb and rgb is not None:
                feats = torch.from_numpy(rgb[sel].copy())
            else:
                feats = torch.zeros(npoints, 0)
            yield sel, pts, feats


# --------------------------------------------------------------------------- #
#  CLI
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("split", help="create the fixed train/val/test split")
    sp.add_argument("--data-dir", required=True)
    sp.add_argument("--out", default="split.json")
    sp.add_argument("--seed", type=int, default=SEED)

    st = sub.add_parser("stats", help="compute class weights from the train set")
    st.add_argument("--data-dir", required=True)
    st.add_argument("--split", default="split.json")
    st.add_argument("--out", default="stats.json")

    args = ap.parse_args()
    if args.cmd == "split":
        make_split(args.data_dir, args.out, args.seed)
    elif args.cmd == "stats":
        make_stats(args.data_dir, args.split, args.out)
