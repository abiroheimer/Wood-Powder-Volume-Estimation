"""
convert_las.py -- Step 1: convert annotated .las/.laz scans to .npy arrays.

Output per scan: float32 array of shape (N, 4) -> [x, y, z, label]
                 (or (N, 7) -> [x, y, z, r, g, b, label] with --with-rgb)
  * x, y, z  : meters, centered on the scan mean (offset saved in manifest.json)
  * label    : 1.0 = wood powder (target), 0.0 = everything else
  * r, g, b  : normalized to [0, 1]

Typical usage
-------------
  # 1) First look at what's inside your files (find where the labels live):
  python convert_las.py --input-dir raw_las --inspect

  # 2) Convert. By default the label is read from the LAS 'classification'
  #    field and points whose value == --positive-class become label 1:
  python convert_las.py --input-dir raw_las --output-dir data \
      --label-field classification --positive-class 1 --with-rgb
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

try:
    import laspy
except ImportError:
    sys.exit("laspy is not installed. Run:  pip install laspy   "
             "(for .laz files:  pip install 'laspy[lazrs]')")


def inspect_file(path: Path) -> None:
    """Print the dimensions stored in a LAS file and the value counts of
    integer-like fields, so you can find where the annotation labels live."""
    las = laspy.read(path)
    print(f"\n=== {path.name} | {len(las.points):,} points | "
          f"point format {las.header.point_format.id} ===")
    dims = [d.name for d in las.point_format.dimensions]
    print("dimensions:", ", ".join(dims))
    # Show value counts for the fields that usually hold labels.
    for cand in ("classification", "user_data", "point_source_id",
                 "intensity", "label", "scalar_field", "Classification"):
        if cand in dims:
            vals = np.asarray(las[cand])
            uniq, cnt = np.unique(vals, return_counts=True)
            if len(uniq) <= 20:
                pairs = ", ".join(f"{u}:{c:,}" for u, c in zip(uniq, cnt))
                print(f"  {cand}: {pairs}")
            else:
                print(f"  {cand}: {len(uniq)} unique values "
                      f"(min {vals.min()}, max {vals.max()}) -- probably not a label field")


def convert_file(path: Path, out_dir: Path, label_field: str,
                 positive_class: int, with_rgb: bool) -> dict:
    """Convert one LAS file. Returns a manifest entry."""
    las = laspy.read(path)
    dims = {d.name for d in las.point_format.dimensions}

    # laspy applies scale/offset automatically -> real coordinates (float64).
    xyz = np.column_stack([np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)])

    # Center each scan on its mean. This keeps float32 precise even when the
    # LAS uses huge UTM-style coordinates. Volume is translation invariant,
    # but we still record the offset in the manifest in case it's ever needed.
    offset = xyz.mean(axis=0)
    xyz = (xyz - offset).astype(np.float32)

    if label_field not in dims:
        raise KeyError(
            f"'{label_field}' not found in {path.name}. "
            f"Run with --inspect to see available fields. Fields: {sorted(dims)}")
    raw = np.asarray(las[label_field])
    label = (raw == positive_class).astype(np.float32)
    n_pos = int(label.sum())
    if n_pos == 0:
        print(f"  WARNING: {path.name} has 0 wood-powder points with "
              f"{label_field} == {positive_class}. Check --positive-class.")

    cols = [xyz]
    has_rgb = False
    if with_rgb:
        if {"red", "green", "blue"} <= dims:
            rgb = np.column_stack([np.asarray(las.red),
                                   np.asarray(las.green),
                                   np.asarray(las.blue)]).astype(np.float32)
            # LAS stores color as 16-bit, but some writers only fill 8 bits.
            rgb /= 65535.0 if rgb.max() > 255 else 255.0
            cols.append(rgb)
            has_rgb = True
        else:
            print(f"  NOTE: {path.name} has no RGB fields; writing XYZ+label only.")

    label = label.reshape(-1, 1)
    arr = np.concatenate(cols + [label], axis=1)

    out_path = out_dir / (path.stem + ".npy")
    np.save(out_path, arr)
    return {
        "file": out_path.name,
        "n_points": int(arr.shape[0]),
        "n_powder": n_pos,
        "powder_frac": round(n_pos / max(arr.shape[0], 1), 4),
        "has_rgb": has_rgb,
        "offset": [float(v) for v in offset],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-dir", required=True, help="folder with .las/.laz files")
    ap.add_argument("--output-dir", default="data", help="where to write .npy files")
    ap.add_argument("--label-field", default="classification",
                    help="LAS dimension holding the annotation (default: classification)")
    ap.add_argument("--positive-class", type=int, default=1,
                    help="value in --label-field that means 'wood powder' (default: 1)")
    ap.add_argument("--with-rgb", action="store_true", help="also export RGB colors")
    ap.add_argument("--inspect", action="store_true",
                    help="only print file contents, convert nothing")
    args = ap.parse_args()

    in_dir = Path(args.input_dir)
    files = sorted(list(in_dir.glob("*.las")) + list(in_dir.glob("*.laz")) +
                   list(in_dir.glob("*.LAS")) + list(in_dir.glob("*.LAZ")))
    if not files:
        sys.exit(f"No .las/.laz files found in {in_dir.resolve()}")

    if args.inspect:
        for f in files:
            inspect_file(f)
        return

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for f in files:
        print(f"converting {f.name} ...")
        manifest.append(convert_file(f, out_dir, args.label_field,
                                     args.positive_class, args.with_rgb))

    with open(out_dir / "manifest.json", "w") as fh:
        json.dump(manifest, fh, indent=2)
    total = sum(m["n_points"] for m in manifest)
    pos = sum(m["n_powder"] for m in manifest)
    print(f"\nDone. {len(manifest)} scans, {total:,} points, "
          f"{pos:,} wood-powder points ({pos / total:.1%}).")
    print(f"Wrote {out_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
