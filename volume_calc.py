"""
volume_calc.py -- Step 5b: pile volume from a segmented point cloud.

Pipeline per scan:
  1. fit the ground plane (RANSAC)
  2. select pile points   (predicted labels | ground-truth labels | geometric)
  3. clean them           (statistical outlier removal + DBSCAN clustering)
  4. compute volume with up to three methods:

     heightmap  (DEFAULT, recommended) -- rasterize pile points onto a grid
                aligned with the ground plane, take a robust height per cell,
                fill interior holes, integrate height x cell area. This is
                the standard surveying "DEM" method for stockpiles. It is
                far more robust to segmentation noise than meshing: a few
                stray false-positive points barely move a cell height,
                whereas they can balloon a Poisson mesh.
     poisson    -- replicates the reference paper: normals -> Poisson mesh
                -> signed triangular-prism summation to the ground plane.
                Kept so results are directly comparable with the baseline.
     convexhull -- cheap upper-bound sanity check (a pile is not convex,
                so this should always be >= the other two).

Label sources (--labels):
  <dir>       directory with <scan>_pred.npy files written by eval.py
  gt          use ground-truth labels = the "oracle". Comparing oracle
              volume error vs. predicted volume error tells you whether the
              remaining error comes from segmentation or from the volume
              math itself -- report both!
  geometric   no labels at all: everything above the ground plane is "pile"
              (this is the Phase-1 no-AI baseline; see geometric_baseline.py)

Example:
  python volume_calc.py --data-dir data --split split.json --subset test \
      --labels results/edgeconv/preds --gt-volumes gt_volumes.json
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError, cKDTree


# --------------------------------------------------------------------------- #
#  ground plane
# --------------------------------------------------------------------------- #
def fit_ground_plane(xyz, dist_thresh=0.03, iterations=2000, seed=42,
                     up=None, max_tilt_deg=25.0, max_planes=8):
    """RANSAC ground plane, constrained to be roughly horizontal.
    up=None: auto-detect as the axis with the smallest extent."""
    xyz = xyz.astype(np.float64)
    if up is None:
        up = np.zeros(3)
        up[np.argmin(xyz.max(0) - xyz.min(0))] = 1.0
    up = np.asarray(up, dtype=np.float64)
    up /= np.linalg.norm(up)

    pts = xyz.copy()
    for _ in range(max_planes):
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts)
        plane, inliers = pcd.segment_plane(distance_threshold=dist_thresh,
                                           ransac_n=3, num_iterations=iterations)
        n = np.asarray(plane[:3]); d = float(plane[3])
        norm = np.linalg.norm(n); n, d = n / norm, d / norm
        tilt = np.degrees(np.arccos(min(abs(float(n @ up)), 1.0)))
        if tilt <= max_tilt_deg:
            h = xyz @ n + d
            if np.median(h[h != 0]) < 0:       # orient pile side positive
                n, d = -n, -d
            return n, d
        keep = np.ones(len(pts), dtype=bool)   # that was a wall: remove, retry
        keep[inliers] = False
        pts = pts[keep]
        if len(pts) < 5000:
            break
    # fallback: horizontal plane through the low percentile along `up`
    h0 = np.percentile(xyz @ up, 2)
    return up, -float(h0)

def plane_frame(n: np.ndarray):
    """Two unit vectors u, v spanning the plane (right-handed with n)."""
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(n, a)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    return u, v


def to_plane_coords(xyz, n, d, u, v):
    """Return (uu, vv, h): 2D coordinates on the plane + height above it."""
    return xyz @ u, xyz @ v, xyz @ n + d


# --------------------------------------------------------------------------- #
#  pile selection + cleaning
# --------------------------------------------------------------------------- #
def clean_pile(pile_xyz: np.ndarray, dbscan_eps: float = None,
               min_points: int = 20, keep: str = "major",
               sor_neighbors: int = 20, sor_std: float = 2.0):
    """Statistical outlier removal, then DBSCAN. keep = 'largest' | 'major'
    (clusters with >= 10% of the largest cluster's points; handles multiple
    piles in one scan) | 'all'. Returns the cleaned points."""
    if len(pile_xyz) < min_points:
        return pile_xyz
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pile_xyz.astype(np.float64))
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=sor_neighbors,
                                            std_ratio=sor_std)
    pts = np.asarray(pcd.points)
    if len(pts) < min_points or keep == "all":
        return pts
    if dbscan_eps is None:
        # eps = 2x the median distance to the min_points-th neighbour, so a
        # typical point has ~min_points neighbours within eps (DBSCAN core)
        sub = pts[np.random.default_rng(0).choice(
            len(pts), min(len(pts), 5000), replace=False)]
        k = min(min_points + 1, len(sub))
        dnn, _ = cKDTree(pts).query(sub, k=k)
        dbscan_eps = max(2.0 * float(np.median(dnn[:, -1])), 1e-3)
    labels = np.asarray(pcd.cluster_dbscan(eps=dbscan_eps,
                                           min_points=min_points))
    if labels.max() < 0:
        return pts
    sizes = np.bincount(labels[labels >= 0])
    if keep == "largest":
        keep_ids = {int(sizes.argmax())}
    else:  # 'major'
        keep_ids = set(np.nonzero(sizes >= 0.10 * sizes.max())[0].tolist())
    return pts[np.isin(labels, list(keep_ids))]


# --------------------------------------------------------------------------- #
#  volume method 1: height-map / DEM integration (recommended)
# --------------------------------------------------------------------------- #
def heightmap_volume(uu, vv, h, cell: float = 0.02, stat: str = "mean",
                     close_iter: int = 2):
    """Grid the pile footprint at `cell` meters, robust height per cell,
    fill fully-enclosed empty cells (scan shadows), integrate.

    stat='mean' is the right default when the points lie ON the pile surface
    (LiDAR): the cell mean is an unbiased estimate of the surface height.
    'max'/'p95' are only better if stray below-surface points survive
    cleaning (e.g. floor points mislabelled as pile)."""
    if len(uu) == 0:
        return 0.0, {}
    h = np.maximum(h, 0.0)
    iu = np.floor((uu - uu.min()) / cell).astype(np.int64)
    iv = np.floor((vv - vv.min()) / cell).astype(np.int64)
    W, Hn = iu.max() + 1, iv.max() + 1
    grid = np.full((W, Hn), -np.inf)
    if stat == "mean":
        s = np.zeros((W, Hn))
        c = np.zeros((W, Hn))
        np.add.at(s, (iu, iv), h)
        np.add.at(c, (iu, iv), 1.0)
        nz = c > 0
        grid[nz] = s[nz] / c[nz]
    elif stat == "max":
        np.maximum.at(grid, (iu, iv), h)
    else:  # 'p95' -- robust to any surviving outlier points
        cell_id = iu * Hn + iv
        order = np.argsort(cell_id, kind="stable")
        cid, hh = cell_id[order], h[order]
        starts = np.flatnonzero(np.r_[True, cid[1:] != cid[:-1]])
        ends = np.r_[starts[1:], len(cid)]
        for s, e in zip(starts, ends):
            grid[cid[s] // Hn, cid[s] % Hn] = np.percentile(hh[s:e], 95)
    occupied = np.isfinite(grid)
    # close small gaps, then fill interior holes with the nearest cell height
    closed = ndimage.binary_closing(occupied, structure=np.ones((3, 3)),
                                    iterations=close_iter)
    closed |= occupied
    holes = closed & ~occupied
    if holes.any():
        _, (ii, jj) = ndimage.distance_transform_edt(~occupied,
                                                     return_indices=True)
        grid[holes] = grid[ii[holes], jj[holes]]
    grid[~closed] = 0.0
    grid[grid < 0] = 0.0
    volume = float(grid[closed].sum() * cell * cell)
    info = {"cells": int(closed.sum()), "holes_filled": int(holes.sum()),
            "footprint_m2": float(closed.sum() * cell * cell)}
    return volume, info


# --------------------------------------------------------------------------- #
#  volume method 2: Poisson mesh + signed prism sum (baseline replication)
# --------------------------------------------------------------------------- #
def prism_sum(verts_uvh: np.ndarray, tris: np.ndarray) -> float:
    """Sum of signed prisms between each mesh triangle and the ground plane:
    V = sum( signed_2D_area(tri projected to plane) * mean height )."""
    p1, p2, p3 = (verts_uvh[tris[:, i]] for i in range(3))
    area2d = 0.5 * ((p2[:, 0] - p1[:, 0]) * (p3[:, 1] - p1[:, 1])
                    - (p3[:, 0] - p1[:, 0]) * (p2[:, 1] - p1[:, 1]))
    mean_h = (p1[:, 2] + p2[:, 2] + p3[:, 2]) / 3.0
    return float(abs(np.sum(area2d * mean_h)))


def poisson_volume(pile_xyz, n, d, u, v, depth: int = 8,
                   density_quantile: float = 0.05):
    if len(pile_xyz) < 50:
        return 0.0, {"note": "too few points"}
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pile_xyz.astype(np.float64))
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(20))
    # piles are scanned from above -> orienting normals along the plane
    # normal is consistent enough for Poisson
    pcd.orient_normals_to_align_with_direction(n)
    mesh, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=depth)
    dens = np.asarray(dens)
    mesh.remove_vertices_by_mask(dens < np.quantile(dens, density_quantile))
    verts = np.asarray(mesh.vertices)
    tris = np.asarray(mesh.triangles)
    if len(tris) == 0:
        return 0.0, {"note": "empty mesh"}
    uu, vv, h = to_plane_coords(verts, n, d, u, v)
    h = np.maximum(h, 0.0)  # clamp the closed mesh's underside to the plane
    vol = prism_sum(np.column_stack([uu, vv, h]), tris)
    return vol, {"n_vertices": int(len(verts)), "n_triangles": int(len(tris))}


# --------------------------------------------------------------------------- #
#  volume method 3: convex hull (upper-bound sanity check)
# --------------------------------------------------------------------------- #
def convexhull_volume(uu, vv, h):
    if len(uu) < 4:
        return 0.0
    h = np.maximum(h, 0.0)
    top = np.column_stack([uu, vv, h])
    bottom = np.column_stack([uu, vv, np.zeros_like(h)])
    try:
        return float(ConvexHull(np.vstack([top, bottom])).volume)
    except QhullError:
        return 0.0


# --------------------------------------------------------------------------- #
#  per-scan driver
# --------------------------------------------------------------------------- #
def process_scan(arr: np.ndarray, label_mode: str, pred: np.ndarray = None,
                 methods=("heightmap", "poisson", "convexhull"),
                 cell: float = 0.02, height_stat: str = "max",
                 above_thresh: float = 0.02, clusters: str = "major",
                 plane_thresh: float = 0.01, dbscan_eps: float = None):
    xyz = arr[:, :3].astype(np.float64)
    gt = arr[:, -1].astype(np.int64)

    # fit the ground plane on non-pile points when labels exist (more robust
    # than fitting on everything, since a huge pile could hijack RANSAC)
    if label_mode == "gt":
        sel = gt == 1
        plane_pts = xyz[~sel] if (~sel).sum() > 1000 else xyz
    elif label_mode == "pred":
        sel = pred.astype(bool)
        plane_pts = xyz[~sel] if (~sel).sum() > 1000 else xyz
    else:  # geometric
        sel = None
        plane_pts = xyz
    n, d, = fit_ground_plane(plane_pts, dist_thresh=plane_thresh)
    u, v = plane_frame(n)

    if sel is None:  # geometric mode: pile = everything above the plane
        h_all = xyz @ n + d
        sel = h_all > above_thresh

    pile = xyz[sel]
    n_raw = int(sel.sum())
    pile = clean_pile(pile, keep=clusters, dbscan_eps=dbscan_eps)
    row = {"n_pile_raw": n_raw, "n_pile_clean": int(len(pile))}
    if len(pile) == 0:
        for m in methods:
            row[f"vol_{m}"] = 0.0
        return row

    uu, vv, hh = to_plane_coords(pile, n, d, u, v)
    if "heightmap" in methods:
        vol, _ = heightmap_volume(uu, vv, hh, cell=cell, stat=height_stat)
        row["vol_heightmap"] = vol
    if "poisson" in methods:
        vol, _ = poisson_volume(pile, n, d, u, v)
        row["vol_poisson"] = vol
    if "convexhull" in methods:
        row["vol_convexhull"] = convexhull_volume(uu, vv, hh)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--split", default="split.json")
    ap.add_argument("--subset", choices=["val", "test", "all"], default="test")
    ap.add_argument("--labels", default="gt",
                    help="'gt' | 'geometric' | directory of *_pred.npy")
    ap.add_argument("--methods", default="heightmap,poisson,convexhull")
    ap.add_argument("--cell", type=float, default=0.15,
                    help="height-map cell size in meters")
    ap.add_argument("--height-stat", choices=["mean", "max", "p95"],
                    default="mean")
    ap.add_argument("--above-thresh", type=float, default=0.02,
                    help="geometric mode: min height above plane (m)")
    ap.add_argument("--clusters", choices=["largest", "major", "all"],
                    default="major")
    ap.add_argument("--plane-thresh", type=float, default=0.01)
    ap.add_argument("--dbscan-eps", type=float, default=None)
    ap.add_argument("--gt-volumes", default=None,
                    help="json {scan_stem: true_volume_m3} to add error columns")
    ap.add_argument("--out", default="volumes.csv")
    args = ap.parse_args()

    with open(args.split) as fh:
        split = json.load(fh)
    files = (split["train"] + split["val"] + split["test"]
             if args.subset == "all" else split[args.subset])

    if args.labels == "gt":
        mode, pred_dir = "gt", None
    elif args.labels == "geometric":
        mode, pred_dir = "geometric", None
    else:
        mode, pred_dir = "pred", Path(args.labels)

    gt_vol = {}
    if args.gt_volumes:
        with open(args.gt_volumes) as fh:
            gt_vol = json.load(fh)

    methods = tuple(m.strip() for m in args.methods.split(","))
    rows = []
    for name in files:
        arr = np.load(Path(args.data_dir) / name)
        stem = Path(name).stem
        pred = None
        if mode == "pred":
            pred = np.load(pred_dir / f"{stem}_pred.npy")
        row = {"scan": stem, "labels": mode}
        row.update(process_scan(arr, mode, pred, methods=methods,
                                cell=args.cell, height_stat=args.height_stat,
                                above_thresh=args.above_thresh,
                                clusters=args.clusters,
                                plane_thresh=args.plane_thresh,
                                dbscan_eps=args.dbscan_eps))
        if stem in gt_vol:
            row["vol_true"] = gt_vol[stem]
            for m in methods:
                key = f"vol_{m}"
                if key in row and gt_vol[stem] > 0:
                    row[f"err_{m}_%"] = round(
                        100.0 * (row[key] - gt_vol[stem]) / gt_vol[stem], 2)
        rows.append(row)
        printable = {k: (round(v, 5) if isinstance(v, float) else v)
                     for k, v in row.items()}
        print(printable)

    # summary of |error| per method if ground truth was given
    if gt_vol:
        print("\n=== volume error summary (mean / median of |error| %) ===")
        for m in methods:
            errs = [abs(r[f"err_{m}_%"]) for r in rows if f"err_{m}_%" in r]
            if errs:
                print(f"  {m:11s} mean {np.mean(errs):6.2f}%   "
                      f"median {np.median(errs):6.2f}%   (n={len(errs)})")

    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(args.out, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
