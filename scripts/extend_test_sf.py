#!/usr/bin/env python3
"""Draw more ShapeNet test objects after ``test_sf.json`` and ``test_sf_extra.json`` (or ``--after``), by the same rule.

Per category: ONet's official ``test.lst`` in ``splits.official_order``'s seeded order, the next ``--per``
complete objects (views, cameras, point cloud, occupancy) after the last one either set used. Keys go on
from theirs (``sf_<category>_20`` ...).

Unlike those two, each candidate is also checked against the training and val objects (``splits_sf.json``),
by the rules the paper states for training data, turned round: the same model id, a ground-truth point
cloud within ``DEDUP_CHAMFER`` of a same-category training object, or a main view with DINOv2 cosine above
``IMAGE_DEDUP_COSINE`` to any training view. A dropped candidate is replaced by the next. ``--audit`` runs the
same check on an existing manifest and only reports.

Zero model calls; downloads from ONet's public zip.

Usage:
    python scripts/extend_test_sf.py --per 20 --out data/evolve/test_sf_more.json
    python scripts/extend_test_sf.py --per 15 --out data/evolve/test_sf_more15.json \
        --after data/evolve/test_sf.json data/evolve/test_sf_extra.json data/evolve/test_sf_more.json
    python scripts/extend_test_sf.py --audit data/evolve/test_sf_extra.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from physdec.evolve import guard  # noqa: E402
from physdec.evolve import splits as S  # noqa: E402
from physdec.evolve import splits_sf as SF  # noqa: E402
from physdec.evolve.config import DEDUP_CHAMFER, IMAGE_DEDUP_COSINE  # noqa: E402

EARLIER = (ROOT / "data/evolve/test_sf.json", ROOT / "data/evolve/test_sf_extra.json")


def fetch(wave: list[tuple[str, str]], with_occupancy: bool = False, tries: int = 6) -> None:
    """``splits.download``, retried: ONet's server drops long range-request sessions now and then, and
    what has landed stays on disk, so each try resumes."""
    for k in range(tries):
        try:
            return S.download(wave, with_occupancy=with_occupancy)
        except Exception as e:  # remotezip.RemoteIOError, requests' connection errors
            if k == tries - 1:
                raise
            print(f"  download interrupted ({type(e).__name__}), retrying in {10 * (k + 1)} s")
            time.sleep(10 * (k + 1))


class TrainRefs:
    """Fingerprints of every training and val object: clouds by category, main-view embeddings."""

    def __init__(self, embedder: S.Embedder):
        objs = json.loads(SF.SPLITS_SF_PATH.read_text())["objects"]
        fetch([(o["category"], o["obj_id"]) for o in objs])   # views and point clouds not on disk
        self.ids = {o["obj_id"] for o in objs}
        self.clouds: dict[str, list[tuple[str, np.ndarray]]] = {}
        for o in objs:
            self.clouds.setdefault(o["category"], []).append((o["obj_id"], S.load_cloud(ROOT / o["npz"])))
        self.keys = [o["obj_id"] for o in objs]
        self.embeddings = embedder([Image.open(ROOT / o["image"]) for o in objs])

    def reason(self, c: str, obj_id: str, fp: S.Fingerprint) -> tuple[str | None, dict]:
        """Why a test candidate must go (None if it may stay), and how near it came."""
        near = min(((S.cloud_distance(fp.cloud, x), i) for i, x in self.clouds.get(c, [])), default=(float("inf"), ""))
        sims = self.embeddings @ fp.embedding
        j = int(np.argmax(sims))
        stats = {"nearest_train_chamfer": round(near[0], 4), "nearest_train_by_chamfer": near[1],
                 "max_train_cosine": round(float(sims[j]), 4), "nearest_train_by_cosine": self.keys[j]}
        if obj_id in self.ids:
            return "same model id as a training object", stats
        if near[0] < DEDUP_CHAMFER:
            return f"point cloud within {near[0]:.3f} of a training object", stats
        if sims[j] > IMAGE_DEDUP_COSINE:
            return f"main view cosine {sims[j]:.3f} to a training view", stats
        return None, stats


def draw(per: int, out: Path, after: tuple[Path, ...] = EARLIER, seed: int = SF.SEED_SF) -> None:
    earlier = [o for p in after for o in json.loads(p.read_text())["objects"]]
    order = S.official_order("test", seed, SF.CATEGORIES_SF)
    embedder = S.Embedder()
    print("fingerprinting the training and val objects ...")
    refs = TrainRefs(embedder)
    fp = S.pool_fingerprint(embedder)
    rows, dropped = [], []
    with guard.allow_test("extend_test_sf: drawing more test objects"):
        for c in SF.CATEGORIES_SF:
            used = [o for o in earlier if o["category"] == c]
            cursor = max(order[c].index(o["model_id"]) for o in used) + 1
            first = max(int(o["key"].rsplit("_", 1)[1]) for o in used) + 1
            picked = []
            while len(picked) < per and cursor < len(order[c]):
                wave = order[c][cursor:cursor + per - len(picked) + S.SPARE]
                cursor += len(wave)
                fetch([(c, i) for i in wave], with_occupancy=True)
                for i in wave:
                    if len(picked) == per or not SF.complete(c, i, True):
                        continue
                    why, stats = refs.reason(c, i, fp(c, i))
                    if why:
                        dropped.append({"category": c, "obj_id": i, "why": why, **stats})
                    else:
                        picked.append((i, stats))
            print(f"  {c:12s} {len(picked)} drawn, {sum(d['category'] == c for d in dropped)} dropped")
            for k, (i, stats) in enumerate(picked):
                d = S.object_dir(c, i)
                rows.append({"key": f"sf_{c}_{first + k}", "model_id": i, **SF._entry(c, i), "split": "test",
                             "occupancy": S._rel(d / "points.npz"), "order_index": order[c].index(i),
                             "dedup": stats})
    out.write_text(json.dumps({
        "seed": seed, "per_category": per, "categories": list(SF.CATEGORIES_SF), "n_objects": len(rows),
        "extends": [str(p.resolve().relative_to(ROOT)) for p in after],
        "source": "ONet dataset_small_v1.1.zip, official test.lst per category; order = numpy "
                  "default_rng([seed, int(synset)]).permutation of the sorted ids; the next complete objects "
                  "after the earlier sets', skipping near-duplicates of training and val objects",
        "dedup": {"against": str(SF.SPLITS_SF_PATH.relative_to(ROOT)), "encoder": embedder.revision,
                  "chamfer_below": DEDUP_CHAMFER, "cosine_above": IMAGE_DEDUP_COSINE},
        "dropped": dropped, "objects": rows}, indent=2))
    print(f"{len(rows)} objects, {len(dropped)} dropped -> {out}")


def audit(manifest: Path) -> None:
    embedder = S.Embedder()
    refs = TrainRefs(embedder)
    fp = S.pool_fingerprint(embedder)
    hits, near = [], []
    with guard.allow_test("extend_test_sf: auditing a test set against training"):
        for o in json.loads(manifest.read_text())["objects"]:
            why, stats = refs.reason(o["category"], o["model_id"], fp(o["category"], o["model_id"]))
            near.append((stats["nearest_train_chamfer"], stats["max_train_cosine"]))
            if why:
                hits.append((o["key"], why, stats))
    print(f"{manifest.name}: {len(near)} objects, {len(hits)} near-duplicates of training/val objects")
    for k, why, st in hits:
        print(f"  {k}: {why} (train {st['nearest_train_by_chamfer'] or st['nearest_train_by_cosine']})")
    cd, cos = np.array(near).T
    print(f"  nearest training Chamfer: min {cd.min():.3f}, median {np.median(cd):.3f}; "
          f"max cosine: max {cos.max():.3f}, median {np.median(cos):.3f}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--per", type=int, default=20, help="objects per category")
    ap.add_argument("--out", default=str(ROOT / "data/evolve/test_sf_more.json"))
    ap.add_argument("--audit", help="only check this manifest against the training and val objects")
    ap.add_argument("--after", nargs="+", type=Path, default=list(EARLIER),
                    help="the sets to continue after (default: test_sf.json and test_sf_extra.json)")
    args = ap.parse_args()
    if args.audit:
        audit(Path(args.audit))
    else:
        draw(args.per, Path(args.out), tuple(args.after))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
