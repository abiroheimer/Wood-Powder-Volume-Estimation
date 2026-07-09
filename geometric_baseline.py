"""
geometric_baseline.py -- Phase 1: the NO-AI volume baseline.

RANSAC ground plane  ->  keep points above the plane  ->  outlier removal +
clustering  ->  volume. No labels, no model, no training.

Why run this first:
  * It validates the entire volume-measurement half of the pipeline on day 1,
    before any model has been trained. If the volume math is broken, you find
    out here, not in week 3.
  * It sets the floor every AI model must beat. If a trained model produces a
    WORSE volume error than this, something is wrong with that model run.
  * Its known failure mode is exactly the argument for AI: anything else
    sitting above the floor (boxes, tools, walls near the pile) gets counted
    as pile. Compare its per-scan error to the AI pipeline's in the report.

Usage:
  python geometric_baseline.py --data-dir data --split split.json \
      --subset test --gt-volumes gt_volumes.json
"""

import sys

import volume_calc


def main():
    argv = sys.argv[1:]
    if "--labels" in argv:
        sys.exit("geometric_baseline.py always uses --labels geometric; "
                 "use volume_calc.py directly for other label sources.")
    sys.argv = [sys.argv[0]] + argv + ["--labels", "geometric"]
    if "--out" not in argv:
        sys.argv += ["--out", "volumes_geometric.csv"]
    volume_calc.main()


if __name__ == "__main__":
    main()
