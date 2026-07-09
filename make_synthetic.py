"""
tests/make_synthetic.py -- generate fake .las scans with KNOWN volumes.

Each synthetic scan contains, like a real one:
  * a floor plane (label 0)
  * a hemispherical "wood powder" pile of radius r (label 1)
        -> true volume is exactly (2/3) * pi * r^3
  * a clutter box + a wall strip (label 0) -- these are what the geometric
    baseline wrongly counts and the AI models must learn to exclude.

Writes gt_volumes.json next to the .las files so the whole pipeline
(convert -> split -> train -> eval -> volume) can be smoke-tested end to end
and the volume methods can be validated against analytic ground truth.

  python tests/make_synthetic.py --out-dir raw_las --n-scans 6
"""

import argparse
import json
from pathlib import Path

import laspy
import numpy as np


def hemisphere_surface(rng, center, r, n):
    """Points ON the upper surface of a hemisphere (what a scanner sees)."""
    phi = rng.uniform(0, 2 * np.pi, n)
    cos_t = rng.uniform(0, 1, n)          # uniform over the spherical cap
    sin_t = np.sqrt(1 - cos_t ** 2)
    pts = np.column_stack([r * sin_t * np.cos(phi),
                           r * sin_t * np.sin(phi),
                           r * cos_t])
    pts += rng.normal(0, 0.0015, pts.shape)   # 1.5 mm scanner noise
    return pts + center


def box_surface(rng, origin, size, n):
    """Points on the top + 4 sides of an axis-aligned box (clutter)."""
    sx, sy, sz = size
    faces = []
    counts = rng.multinomial(n, [0.3, 0.175, 0.175, 0.175, 0.175])
    top = np.column_stack([rng.uniform(0, sx, counts[0]),
                           rng.uniform(0, sy, counts[0]),
                           np.full(counts[0], sz)])
    faces.append(top)
    for i, (fix_axis, fix_val) in enumerate(
            [(0, 0), (0, sx), (1, 0), (1, sy)]):
        m = counts[i + 1]
        p = np.column_stack([rng.uniform(0, sx, m),
                             rng.uniform(0, sy, m),
                             rng.uniform(0, sz, m)])
        p[:, fix_axis] = fix_val
        faces.append(p)
    pts = np.vstack(faces) + rng.normal(0, 0.0015, (n, 3))
    return pts + origin


def make_scan(rng, r, n_scale=1.0):
    pile_c = np.array([rng.uniform(-0.4, 0.4), rng.uniform(-0.4, 0.4), 0.0])
    parts, labels = [], []

    n_floor = int(25000 * n_scale)
    floor = np.column_stack([rng.uniform(-1.5, 1.5, n_floor),
                             rng.uniform(-1.5, 1.5, n_floor),
                             rng.normal(0, 0.002, n_floor)])
    # scanner can't see the floor under the pile: carve that disk out
    keep = np.linalg.norm(floor[:, :2] - pile_c[:2], axis=1) > r
    parts.append(floor[keep]); labels.append(np.zeros(keep.sum()))

    n_dome = int(18000 * n_scale * (r / 0.4) ** 2)  # ~constant point density
    dome = hemisphere_surface(rng, pile_c, r, n_dome)
    parts.append(dome); labels.append(np.ones(len(dome)))

    box = box_surface(rng, np.array([1.0, -1.2, 0.0]),
                      (0.3, 0.3, 0.25), int(4000 * n_scale))
    parts.append(box); labels.append(np.zeros(len(box)))

    n_wall = int(5000 * n_scale)
    wall = np.column_stack([np.full(n_wall, 1.5) + rng.normal(0, 0.002, n_wall),
                            rng.uniform(-1.5, 1.5, n_wall),
                            rng.uniform(0, 0.6, n_wall)])
    parts.append(wall); labels.append(np.zeros(n_wall))

    xyz = np.vstack(parts)
    lbl = np.concatenate(labels).astype(np.uint8)
    order = rng.permutation(len(xyz))
    return xyz[order], lbl[order]


def write_las(path, xyz, lbl, rng):
    header = laspy.LasHeader(point_format=3, version="1.2")
    header.scales = np.array([0.001, 0.001, 0.001])
    header.offsets = xyz.min(axis=0)
    las = laspy.LasData(header)
    las.x, las.y, las.z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    las.classification = lbl                       # 1 = wood powder
    base = np.where(lbl[:, None] == 1,
                    np.array([[150, 100, 60]]),    # brown-ish pile
                    np.array([[120, 120, 125]]))   # gray floor/clutter
    rgb = np.clip(base + rng.normal(0, 8, (len(lbl), 3)), 0, 255)
    las.red, las.green, las.blue = (rgb * 257).astype(np.uint16).T
    las.write(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default="raw_las")
    ap.add_argument("--n-scans", type=int, default=6)
    ap.add_argument("--n-scale", type=float, default=1.0,
                    help="scale point counts (use <1 for quick CPU tests)")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    radii = np.linspace(0.30, 0.50, args.n_scans)
    gt = {}
    for i, r in enumerate(radii):
        xyz, lbl = make_scan(rng, r, args.n_scale)
        name = f"synthetic_{i:02d}"
        write_las(out / f"{name}.las", xyz, lbl, rng)
        gt[name] = round(float(2.0 / 3.0 * np.pi * r ** 3), 6)
        print(f"{name}.las  r={r:.2f} m  true V={gt[name]:.5f} m^3  "
              f"({len(xyz):,} pts, {lbl.sum():,} powder)")
    with open(out / "gt_volumes.json", "w") as fh:
        json.dump(gt, fh, indent=2)
    print(f"wrote {out/'gt_volumes.json'}")


if __name__ == "__main__":
    main()
