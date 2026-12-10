#!/usr/bin/env python3
"""Download the ShapeNet objects of a manifest (views, cameras, point cloud) from ONet's public archive.

Reads only the needed members of Occupancy Networks' ``dataset_small_v1.1.zip`` over HTTP range requests (about
1.3 MB per object, plus the archive's index once) into ``data/evolve/shapenet/<synset>/<model_id>/``, where the
manifests point, and caches each object's 4096 farthest-point reference points (``pointcloud_4096.npz``), which
are the evaluation target. Objects already on disk are skipped. ``--occupancy`` also fetches ONet's IoU points
(``points.npz``).

Usage:
    python scripts/fetch_objects.py --manifest data/evolve/test_sf585.json
    python scripts/fetch_objects.py --manifest data/evolve/test_sf585.json --keys sf_chair_45   # one object
    python scripts/fetch_objects.py --manifest data/evolve/splits_sf.json          # the train / val objects
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from physdec.evolve import splits  # noqa: E402
from physdec.evolve.protocol_sf import gt_points  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", nargs="+", required=True)
    ap.add_argument("--keys", nargs="+", help="only these objects of the manifests (their key, e.g. sf_chair_45)")
    ap.add_argument("--occupancy", action="store_true", help="also ONet's points.npz (for IoU)")
    args = ap.parse_args()
    objs = [o for m in args.manifest for o in json.loads(Path(m).read_text())["objects"]]
    if args.keys:
        unknown = sorted(set(args.keys) - {o.get("key") for o in objs})
        if unknown:
            raise SystemExit(f"not in the manifests: {', '.join(unknown)}")
        objs = [o for o in objs if o.get("key") in args.keys]
    wave = sorted({(o["category"], o["obj_id"]) for o in objs})
    print(f"{len(wave)} objects; fetching the missing ones", flush=True)

    def progress(i, n, done, total, elapsed, entry):
        print(f"  [{i:>4}/{n}] {entry.category:<11} {done / 1e6:7.1f}/{total / 1e6:.1f} MB", flush=True)

    splits.download(wave, progress=progress, with_occupancy=args.occupancy)
    for c, i in wave:
        gt_points(splits.object_dir(c, i))
    missing = [o.get("key", o["obj_id"]) for o in objs
               if not all((ROOT / p).exists() for p in (o["npz"], o["image"], *o.get("views", [])))]
    if missing:
        raise SystemExit(f"still missing: {missing[:5]}{' ...' if len(missing) > 5 else ''}")
    print(f"done: {len(wave)} objects under {splits.POOL_DIR.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
