#!/usr/bin/env python3
"""SuperFlex / SuperDec-compatible splits: 13 categories, ONet's official lists.

Draws 10 test objects per category from test.lst (data/evolve/test_sf.json, with
ONet's points.npz for IoU), then train (20 per category from train.lst) and val
(2 per category from val.lst) de-duplicated against both test sets
(data/evolve/splits_sf.json), and caches the 4096 farthest-point ground-truth
points SuperFlex evaluates on. Zero model calls; downloads about 1.3 MB per
object (plus the occupancy file for test).

Both output files ship with the repository. This script shows how they were made;
it overwrites them only with --yes. To download the objects of the shipped
splits, use fetch_objects.py instead.

Usage:
    python scripts/make_splits_sf.py --yes
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from physdec.evolve import splits_sf  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--yes", action="store_true", help="draw again and overwrite the shipped split files")
    args = ap.parse_args()
    if not args.yes:
        print(f"this redraws and overwrites {splits_sf.TEST_SF_PATH} and {splits_sf.SPLITS_SF_PATH}; "
              "add --yes to do it (fetch_objects.py downloads the shipped splits' objects)")
        return 0

    def progress(i, n, done, total, elapsed, entry):
        if i == n or i % 20 == 0:
            print(f"    [{i:>3}/{n}] {entry.category:<11} {done / 1e6:6.1f}/{total / 1e6:.1f} MB", flush=True)

    summary = splits_sf.make(progress=progress)
    summary["gt_sampled"] = splits_sf.precompute_gt()
    print(json.dumps(summary, indent=1))
    print(f"wrote {splits_sf.TEST_SF_PATH} and {splits_sf.SPLITS_SF_PATH}")
    return 0 if not summary["exhausted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
