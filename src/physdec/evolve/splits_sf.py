"""SuperFlex / SuperDec-compatible splits (decision 2026-10-15).

SuperFlex and SuperDec train on ONet's ShapeNet release (``dataset_small_v1.1.zip``,
the archive this project already reads), 13 categories, with the official
``train.lst`` / ``val.lst`` / ``test.lst`` per category (Choy et al.), and test on
the whole test list. Calling a language model on all 8751 test objects is out of
reach, so this keeps their pools and categories and samples from each:

* test -- 10 per category from ``test.lst`` in a seeded order (``test_sf.json``,
  keys ``sf_<category>_<k>``; with ONet's ``points.npz`` for IoU);
* train -- 20 per category from ``train.lst``: the round-1 train objects of the
  nine categories they share come first, the rest (and the four new categories:
  airplane, rifle, loudspeaker, telephone) in the same seeded order;
* val -- 2 per category from ``val.lst`` (round 1 drew val from the train list).

Train and val are checked against both test sets (this one and the 45-object
benchmark) by the round-1 rules -- same id, a near-duplicate point cloud, or a
near-identical main view -- and a dropped candidate is replaced by the next.
The test sample itself is not filtered: it is a plain random sample of their
test split, with the seed and order recorded so anyone can redraw it.

Zero model calls. Train/val go to ``splits_sf.json`` in ``splits.json``'s format.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from ..data.catalog import SYNSETS
from . import guard
from . import splits as S

CATEGORIES_SF = tuple(sorted(SYNSETS.values()))
N_TRAIN_SF, N_VAL_SF, N_TEST_SF = 20, 2, 10
SEED_SF = 0
SPLITS_SF_PATH = S.EVOLVE_DATA / "splits_sf.json"
TEST_SF_PATH = guard.TEST_SF


def _entry(c: str, obj_id: str) -> dict:
    d = S.object_dir(c, obj_id)
    return {"obj_id": obj_id, "category": c, "synset": S._synset(c),
            "image": S._rel(d / "img_choy2016" / "000.jpg"),
            "views": [S._rel(d / "img_choy2016" / f"{i:03d}.jpg") for i in range(S.N_VIEWS)],
            "cameras": S._rel(d / "img_choy2016" / "cameras.npz"), "npz": S._rel(d / "pointcloud.npz")}


def complete(c: str, obj_id: str, with_occupancy: bool = False) -> bool:
    d = S.object_dir(c, obj_id)
    files = [d / "pointcloud.npz", *(d / "img_choy2016" / f"{i:03d}.jpg" for i in range(S.N_VIEWS))]
    return all(f.exists() for f in files) and (not with_occupancy or (d / "points.npz").exists())


def make_test(seed: int = SEED_SF, n: int = N_TEST_SF, progress=None, log=print) -> list[dict]:
    """The first ``n`` complete objects per category of the seeded test order."""
    order = S.official_order("test", seed, CATEGORIES_SF)
    rows = []
    with guard.allow_test("splits_sf: drawing the SuperFlex-compatible test set"):
        for c in CATEGORIES_SF:
            picked, cursor = [], 0
            while len(picked) < n and cursor < len(order[c]):
                wave = order[c][cursor:cursor + n - len(picked) + S.SPARE]
                cursor += len(wave)
                S.download([(c, i) for i in wave], progress, with_occupancy=True)
                picked += [i for i in wave if complete(c, i, True)][: n - len(picked)]
            log(f"  test {c:12s} {len(picked)}")
            for k, obj_id in enumerate(picked):
                d = S.object_dir(c, obj_id)
                rows.append({"key": f"sf_{c}_{k}", "model_id": obj_id, **_entry(c, obj_id), "split": "test",
                             "occupancy": S._rel(d / "points.npz"), "order_index": order[c].index(obj_id)})
    TEST_SF_PATH.parent.mkdir(parents=True, exist_ok=True)
    TEST_SF_PATH.write_text(json.dumps({
        "seed": seed, "per_category": n, "categories": list(CATEGORIES_SF), "n_objects": len(rows),
        "source": "ONet dataset_small_v1.1.zip, official test.lst per category; order = "
                  "numpy default_rng([seed, int(synset)]).permutation of the sorted ids",
        "objects": rows}, indent=2))
    guard.reload()
    return rows


def test_refs(embedder) -> S.TestReferences:
    """Fingerprints of both test sets, for de-duplicating train and val."""
    clouds: dict[str, list[np.ndarray]] = {}
    mains, rows = [], []
    with guard.allow_test("splits_sf: dedup fingerprints"):
        old = json.loads(guard.BENCHMARK.read_text())["objects"]
        new = json.loads(TEST_SF_PATH.read_text())["objects"]
        for o in old + new:
            clouds.setdefault(o["category"], []).append(S.load_cloud(S.ROOT / o["npz"]))
            main = S.ROOT / o["image"]
            mains.append(Image.open(main))
            rows.append({"obj_id": o["model_id"], "category": o["category"]})
        embeddings = embedder(mains)
    return S.TestReferences(clouds, embeddings, {c: S.DEDUP_CHAMFER for c in clouds}, rows)


def make(seed: int = SEED_SF, progress=None, log=print) -> dict:
    """Draw the test set, then train and val against it; write both files."""
    log("drawing the test set from test.lst ...")
    test = make_test(seed, progress=progress, log=log)
    embedder = S.Embedder()
    log("fingerprinting both test sets ...")
    refs = test_refs(embedder)
    fp = S.pool_fingerprint(embedder)
    kept = {}
    if S.LEGACY_SPLITS_PATH.exists():
        for o in json.loads(S.LEGACY_SPLITS_PATH.read_text())["objects"]:
            if o["split"] == "train":
                kept.setdefault(o["category"], []).append(o["obj_id"])
    train_order = S.official_order("train", seed, CATEGORIES_SF)
    train_cands = {c: kept.get(c, []) + [i for i in train_order[c] if i not in kept.get(c, [])]
                   for c in CATEGORIES_SF}
    log("choosing train (round-1 objects first) ...")
    train = S.choose(train_cands, fp, refs, N_TRAIN_SF, prefetch=lambda w: S.download(w, progress))
    log("choosing val from val.lst ...")
    val = S.choose(S.official_order("val", seed, CATEGORIES_SF), fp, refs, N_VAL_SF,
                   prefetch=lambda w: S.download(w, progress))
    objects = []
    for split, choice in (("train", train), ("val", val)):
        for c in sorted(choice.accepted):
            for obj_id, stats in choice.accepted[c]:
                objects.append({**_entry(c, obj_id), "split": split, "dedup": stats,
                                "kept_from_round1": split == "train" and obj_id in kept.get(c, [])})
    guard.assert_not_test([o["obj_id"] for o in objects])
    SPLITS_SF_PATH.write_text(json.dumps({
        "seed": seed, "protocol": "SuperFlex/SuperDec: ONet ShapeNet, 13 categories, official lists",
        "source_lists": {"train": "ONet train.lst", "val": "ONet val.lst"},
        "encoder": embedder.revision, "cloud_points": S.CLOUD_POINTS,
        "thresholds": {c: round(t, 4) for c, t in refs.thresholds.items()},
        "dropped": [{"category": c, "obj_id": i, "why": w, **st}
                    for ch in (train, val) for c, i, w, st in ch.dropped],
        "objects": objects}, indent=2))
    return {"test": len(test), "train": sum(o["split"] == "train" for o in objects),
            "val": sum(o["split"] == "val" for o in objects),
            "kept_from_round1": sum(o.get("kept_from_round1", False) for o in objects),
            "dropped": len(train.dropped) + len(val.dropped), "exhausted": train.exhausted + val.exhausted}


def extend_labels(log=print) -> int:
    """Rows in labels.csv for the train/val objects that have none, with pieces_ref
    counted from the ground truth; every existing row and value is kept. Support
    comes from a VLM labelling pass (``splits.vlm_support``). Test objects get no row."""
    import csv

    with S.LABELS_PATH.open() as fh:
        rows = list(csv.DictReader(fh))
    have = {r["obj_id"] for r in rows}
    added = 0
    for o in json.loads(SPLITS_SF_PATH.read_text())["objects"]:
        if o["obj_id"] in have:
            continue
        pieces = S.gt_pieces(np.load(S.ROOT / o["npz"])["points"])
        rows.append({**{k: "" for k in S.LABEL_COLUMNS}, "obj_id": o["obj_id"], "split": o["split"],
                     "category": o["category"], "human_checked": "0", "pieces_ref": str(pieces)})
        added += 1
    with S.LABELS_PATH.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=S.LABEL_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    log(f"  {added} label rows added")
    return added


def fill_refs_from_teacher(log=print) -> int:
    """parts_ref / materials_ref for train objects that have none, from their
    round-2 teacher result (the M6 rule, ``teacher.references_from``)."""
    import csv

    from ..superquadric import PrimitiveSet
    from . import review, teacher

    train = {o["obj_id"] for o in json.loads(SPLITS_SF_PATH.read_text())["objects"] if o["split"] == "train"}
    with S.LABELS_PATH.open() as fh:
        rows = list(csv.DictReader(fh))
    n = 0
    for r in rows:
        if r["obj_id"] not in train or (r.get("parts_ref") and r.get("materials_ref")):
            continue
        rep = review.teacher_report(r["obj_id"])
        if rep is None:
            continue
        parts, materials, _ = teacher.references_from(PrimitiveSet.from_dict(rep["final"]))
        r["parts_ref"] = r.get("parts_ref") or json.dumps(parts, sort_keys=True)
        r["materials_ref"] = r.get("materials_ref") or json.dumps(materials, sort_keys=True)
        n += 1
    with S.LABELS_PATH.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=S.LABEL_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    log(f"  references filled for {n} train objects")
    return n


def precompute_gt(log=print) -> int:
    """The 4096 farthest-point GT points (SuperFlex's input and target), for every split."""
    from .protocol_sf import gt_points

    n = 0
    with guard.allow_test("splits_sf: GT preprocessing"):
        rows = json.loads(TEST_SF_PATH.read_text())["objects"] + json.loads(SPLITS_SF_PATH.read_text())["objects"]
        for o in rows:
            d = S.ROOT / Path(o["npz"]).parent
            if not (d / "pointcloud_4096.npz").exists():
                gt_points(d)
                n += 1
    log(f"  {n} objects sampled to 4096 points")
    return n
