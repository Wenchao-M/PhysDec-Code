"""Train/val sampling: deterministic, de-duplicated, and never touching the test set.

The selection logic is tested on fakes (no network, no encoder). The last group
checks the real data/evolve/splits.json when it exists, which is the acceptance
check for M2: 90 / 18, ten and two per category, zero overlap with the test set.
"""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from physdec.evolve import guard, splits
from physdec.evolve.config import CATEGORIES, LEGACY_CATEGORIES

ROOT = Path(__file__).resolve().parents[2]
A_TEST_ID = next(iter(sorted(guard.TEST_IDS)))


def fp(x: float, emb=(1.0, 0.0)) -> splits.Fingerprint:
    """A one-point cloud at (x, 0, 0) and a 2-d embedding."""
    e = np.asarray(emb, dtype=float)
    return splits.Fingerprint(np.array([[x, 0.0, 0.0]]), e / np.linalg.norm(e))


# Test set for one category: clouds at x = 0, 1, 2 -> nearest-neighbour Chamfer 100
# (x100 units), median 100, threshold 50. One test view, embedding (0, 1).
REFS = splits.TestReferences(
    clouds={"chair": [fp(0).cloud, fp(1).cloud, fp(2).cloud]},
    embeddings=np.array([[0.0, 1.0]]),
    thresholds={"chair": 50.0},
    rows=[],
)


def test_threshold_is_half_the_median_nearest_test_neighbour():
    assert splits.thresholds({"chair": REFS.clouds["chair"]}) == {"chair": pytest.approx(50.0)}


def test_each_dedup_rule_drops_what_it_should():
    assert splits.dedup_reason("new", "chair", fp(5.0), REFS)[0] is None
    assert "same model id" in splits.dedup_reason(A_TEST_ID, "chair", fp(5.0), REFS)[0]
    assert "point cloud" in splits.dedup_reason("new", "chair", fp(0.2), REFS)[0]
    assert "cosine" in splits.dedup_reason("new", "chair", fp(5.0, emb=(0.1, 1.0)), REFS)[0]


def test_dropped_candidates_are_replaced_in_seeded_order():
    order = {"chair": ["a", "dup", "b", A_TEST_ID, "c", "d", "e"]}
    prints = {"a": fp(5), "dup": fp(0.1), "b": fp(6), "c": fp(7), "d": fp(8), "e": fp(9)}
    prints[A_TEST_ID] = fp(10)
    fetched = []
    choice = splits.choose(order, lambda c, i: prints[i], REFS, n_keep=4,
                           prefetch=lambda wave: fetched.extend(wave))
    assert [i for i, _ in choice.accepted["chair"]] == ["a", "b", "c", "d"]
    assert {i for _, i, _, _ in choice.dropped} == {"dup", A_TEST_ID}
    assert not choice.exhausted
    assert ("chair", "a") in fetched


def test_the_kept_set_does_not_depend_on_how_many_spares_are_fetched(monkeypatch):
    order = {"chair": [f"m{i}" for i in range(20)]}
    prints = {f"m{i}": fp(5 + i if i % 3 else 0.1) for i in range(20)}  # every third is a dup
    kept = []
    for spare in (0, 1, 4, 10):
        monkeypatch.setattr(splits, "SPARE", spare)
        c = splits.choose(order, lambda _c, i: prints[i], REFS, n_keep=6)
        kept.append([i for i, _ in c.accepted["chair"]])
    assert all(k == kept[0] for k in kept)


def test_running_out_of_candidates_is_reported():
    choice = splits.choose({"chair": ["a", "b"]}, lambda c, i: fp(5), REFS, n_keep=3)
    assert choice.exhausted == ["chair"] and len(choice.accepted["chair"]) == 2


def test_incomplete_objects_are_dropped_not_crashed_on():
    choice = splits.choose({"chair": ["a", "b"]}, lambda c, i: None if i == "a" else fp(5),
                           REFS, n_keep=1)
    assert [i for i, _ in choice.accepted["chair"]] == ["b"]
    assert choice.dropped[0][2] == "incomplete files"


def test_rewriting_labels_keeps_hand_entered_values(tmp_path):
    path = tmp_path / "labels.csv"
    objs = [{"obj_id": "a", "split": "train", "category": "chair"}]
    tests = [{"obj_id": A_TEST_ID, "category": "lamp"}]
    splits.write_labels(objs, tests, path)
    rows = list(csv.DictReader(path.open()))
    rows[0]["support"], rows[0]["human_checked"] = "free_standing", "1"
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=splits.LABEL_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    splits.write_labels(objs, tests, path)
    again = {r["obj_id"]: r for r in csv.DictReader(path.open())}
    assert again["a"]["support"] == "free_standing" and again["a"]["human_checked"] == "1"
    assert again[A_TEST_ID]["split"] == "test" and again[A_TEST_ID]["support"] == ""


def test_prefill_only_fills_empty_cells_and_never_marks_checked(tmp_path):
    path = tmp_path / "labels.csv"
    splits.write_labels([{"obj_id": "a", "split": "train", "category": "chair"},
                         {"obj_id": "b", "split": "train", "category": "lamp"},
                         {"obj_id": "c", "split": "train", "category": "car"}], [], path)
    rows = list(csv.DictReader(path.open()))
    next(r for r in rows if r["obj_id"] == "c")["support"] = "lies_flat"  # a human decided this
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=splits.LABEL_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    assert splits.prefill_support(path) == 1
    got = {r["obj_id"]: r for r in csv.DictReader(path.open())}
    assert got["a"]["support"] == "free_standing" and got["a"]["human_checked"] == "0"
    assert got["b"]["support"] == "", "lamps are left for a human"
    assert got["c"]["support"] == "lies_flat", "never overwrites"


class Replies:
    def __init__(self, *texts):
        self.texts = list(texts)

    def complete(self, system, turns, max_tokens=4096):
        return self.texts.pop(0)


def test_a_vlm_support_answer_must_be_one_of_the_five(tmp_path):
    view = tmp_path / "v.png"
    from PIL import Image
    Image.new("RGB", (8, 8)).save(view)
    ok = splits.vlm_support(Replies('{"support": "Wall_Mounted", "confidence": 0.9, "reason": "x"}'), [view])
    assert ok["vlm_support"] == "wall_mounted" and ok["confidence"] == 0.9
    retried = splits.vlm_support(Replies('{"support": "ceiling"}', '{"support": "handheld"}'), [view])
    assert retried["vlm_support"] == "handheld"
    gave_up = splits.vlm_support(Replies("nope", '{"support": "floating"}'), [view])
    assert gave_up["vlm_support"] == "" and gave_up["reason"].startswith("unavailable")
    assert "category" not in splits.SUPPORT_PROMPT.lower(), "the model is not told the category"


def test_prelabels_fill_gaps_and_flag_disagreement_without_overwriting(tmp_path, monkeypatch):
    labels, vlm = tmp_path / "labels.csv", tmp_path / "vlm.csv"
    monkeypatch.setattr(splits, "LABELS_PATH", labels)
    monkeypatch.setattr(splits, "SUPPORT_VLM_PATH", vlm)
    with labels.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=splits.LABEL_COLUMNS)
        w.writeheader()
        for obj, cat, sup, checked in (("empty", "lamp", "", "0"), ("agree", "chair", "free_standing", "0"),
                                       ("clash", "car", "free_standing", "0"), ("unsure", "lamp", "", "0"),
                                       ("human", "table", "free_standing", "1")):
            w.writerow({"obj_id": obj, "split": "train", "category": cat, "support": sup,
                        "parts_ref": "", "materials_ref": "", "human_checked": checked})
    with vlm.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=splits.SUPPORT_VLM_COLUMNS)
        w.writeheader()
        for obj, sup, conf in (("empty", "wall_mounted", 0.95), ("agree", "free_standing", 0.9),
                               ("clash", "lies_flat", 0.9), ("unsure", "free_standing", 0.4),
                               ("human", "wall_mounted", 0.99)):
            w.writerow({"obj_id": obj, "split": "train", "category": "", "vlm_support": sup,
                        "confidence": conf, "reason": "", "model": "m"})
    review = splits.apply_prelabels()
    got = {r["obj_id"]: r for r in csv.DictReader(labels.open())}
    assert got["empty"]["support"] == "wall_mounted"
    assert got["clash"]["support"] == "free_standing", "a disagreement is flagged, not applied"
    assert got["human"]["support"] == "free_standing", "a human's label is never touched"
    assert all(r["human_checked"] == ("1" if o == "human" else "0") for o, r in got.items())
    assert {r["obj_id"] for r in review} == {"clash", "unsure"}


def box_cloud(centre, half, n, rng):
    """Points on the surface of an axis-aligned box."""
    p = rng.uniform(-1, 1, (n, 3))
    axis = rng.integers(0, 3, n)
    p[np.arange(n), axis] = np.sign(p[np.arange(n), axis] + 1e-9)
    return np.asarray(centre) + p * np.asarray(half)


def test_ground_truth_pieces_are_counted_and_debris_ignored():
    rng = np.random.default_rng(0)
    big = box_cloud((0, 0, 0), (0.3, 0.2, 0.2), 20000, rng)
    apart = box_cloud((0.8, 0, 0), (0.1, 0.1, 0.1), 6000, rng)  # a loose speaker
    touching = box_cloud((0.4, 0, 0), (0.1, 0.1, 0.1), 6000, rng)  # flush against the body
    debris = box_cloud((-0.9, 0.5, 0), (0.01, 0.01, 0.01), 50, rng)  # 0.2% of the points
    assert splits.gt_pieces(big) == 1
    assert splits.gt_pieces(np.vstack([big, apart])) == 2
    assert splits.gt_pieces(np.vstack([big, touching])) == 1
    assert splits.gt_pieces(np.vstack([big, apart, debris])) == 2


def test_pieces_ref_is_filled_for_every_object():
    if not splits.LABELS_PATH.exists():
        pytest.skip("run scripts/fetch_objects.py --manifest data/evolve/splits_sf.json first")
    rows = list(csv.DictReader(splits.LABELS_PATH.open()))
    assert all(r["pieces_ref"].isdigit() and int(r["pieces_ref"]) >= 1 for r in rows)


def test_the_applied_dedup_threshold_is_the_near_duplicate_one():
    from physdec.evolve.config import DEDUP_CHAMFER
    assert DEDUP_CHAMFER == 1.0
    if splits.SPLITS_PATH.exists():
        data = json.loads(splits.SPLITS_PATH.read_text())
        assert set(data["thresholds"].values()) == {DEDUP_CHAMFER}


# -- the real split, once generated --------------------------------------------

needs_split = pytest.mark.skipif(not splits.SPLITS_PATH.exists(),
                                 reason="run scripts/fetch_objects.py --manifest data/evolve/splits_sf.json first")


@needs_split
def test_the_real_split_has_the_right_counts_and_no_test_object():
    data = json.loads(splits.LEGACY_SPLITS_PATH.read_text())
    objs = data["objects"]
    assert sum(o["split"] == "train" for o in objs) == 90
    assert sum(o["split"] == "val" for o in objs) == 18
    for c in LEGACY_CATEGORIES:
        assert sum(o["category"] == c and o["split"] == "train" for o in objs) == 10, c
        assert sum(o["category"] == c and o["split"] == "val" for o in objs) == 2, c
    ids = [o["obj_id"] for o in objs]
    assert len(set(ids)) == len(ids)
    assert not set(ids) & guard.TEST_IDS
    guard.assert_not_test(ids + [p for o in objs for p in (o["npz"], *o["views"])])


@needs_split
def test_the_label_table_has_every_object_once():
    rows = list(csv.DictReader(splits.LABELS_PATH.open()))
    assert len({r["obj_id"] for r in rows}) == len(rows) >= 153
    bench = {o["model_id"] for o in json.loads(guard.BENCHMARK.read_text())["objects"]}
    assert {r["obj_id"] for r in rows if r["split"] == "test"} == bench, "test rows: the 45 only"
    assert all(r["support"] in ("", *splits.SUPPORT_VALUES) for r in rows)


@needs_split
@pytest.mark.skipif(not all((splits.POOL_DIR / splits._synset(c) / "train.lst").exists() for c in LEGACY_CATEGORIES),
                    reason="needs ONet's official lists (fetched by make_splits_sf.py)")
def test_the_same_seed_gives_the_same_candidate_order():
    a = splits.train_candidates(json.loads(splits.LEGACY_SPLITS_PATH.read_text())["seed"])
    b = splits.train_candidates(json.loads(splits.LEGACY_SPLITS_PATH.read_text())["seed"])
    assert a == b
    kept = [o["obj_id"] for o in json.loads(splits.LEGACY_SPLITS_PATH.read_text())["objects"]
            if o["category"] == "chair"]
    order = a["chair"]
    assert [order.index(i) for i in kept] == sorted(order.index(i) for i in kept)


@pytest.mark.skipif(not splits.pool_available() or not guard.TEST_SF.exists()
                    or not (splits.POOL_DIR / "02691156" / "train.lst").exists(),
                    reason="needs splits_sf and the downloaded pool with its official lists")
def test_the_superflex_split_matches_their_pools_and_stays_off_both_test_sets():
    objs = json.loads(splits.SPLITS_PATH.read_text())["objects"]
    test = json.loads(guard.TEST_SF.read_text())["objects"]
    for c in CATEGORIES:
        assert sum(o["category"] == c and o["split"] == "train" for o in objs) == 20, c
        assert sum(o["category"] == c and o["split"] == "val" for o in objs) == 2, c
        assert sum(o["category"] == c for o in test) == 10, c
    ids = [o["obj_id"] for o in objs]
    assert len(set(ids)) == len(ids) and not set(ids) & guard.TEST_IDS
    for o in objs + test:  # each from its official list
        split = "test" if o in test else o["split"]
        lst = splits.POOL_DIR / o["synset"] / f"{split}.lst"
        assert o.get("model_id", o["obj_id"]) in lst.read_text().split(), (o["obj_id"], split)
    by_cat = {}
    for o in test:
        by_cat.setdefault(o["category"], []).append(o["order_index"])
    assert all(v == sorted(v) for v in by_cat.values()), "test objects are taken in the seeded order"
