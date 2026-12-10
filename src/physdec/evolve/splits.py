"""Train/val sampling, de-duplication against the test set, and the label table (M2).

The 45 benchmark objects are the test set. Train and val come from the official
ONet *train* list, which is disjoint from the test list the benchmark was drawn
from. Disjoint lists are not enough on their own -- ShapeNet holds near-copies
under different ids -- so every candidate is also compared with the test set:

- same model id -> drop;
- ground-truth point-cloud Chamfer to any same-category test object below
  ``DEDUP_CHAMFER`` (a near-duplicate) -> drop. The spec's threshold, half the
  median nearest-neighbour Chamfer among that category's test objects, is still
  computed and reported; it removed similar but different objects, so it is no
  longer the one applied;
- DINOv2 embedding of the main view with cosine above 0.95 to any test object's
  main view -> drop.

A dropped candidate is replaced by the next one in the seeded order.

This module is the only code before the final evaluation that reads test data
and only for those
fingerprints and the label sheets; `splits.json` never contains a test object.
"""

from __future__ import annotations

import csv
import json
import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import guard
from .config import (
    DEDUP_CHAMFER,
    LEGACY_CATEGORIES,
    IMAGE_DEDUP_COSINE,
    N_TRAIN_PER_CATEGORY,
    N_VAL_PER_CATEGORY,
    SPLIT_SEED,
)

ROOT = Path(__file__).resolve().parents[3]
EVOLVE_DATA = ROOT / "data" / "evolve"
POOL_DIR = EVOLVE_DATA / "shapenet"
# The active train/val split is the SuperFlex-compatible one (``splits_sf``);
# round 1's nine-category split stays in ``splits.json``.
LEGACY_SPLITS_PATH = EVOLVE_DATA / "splits.json"
SPLITS_PATH = EVOLVE_DATA / "splits_sf.json"
LABELS_PATH = EVOLVE_DATA / "labels.csv"
SHEETS_DIR = EVOLVE_DATA / "label_sheets"
REPORT_PATH = EVOLVE_DATA / "dedup_report.md"
ARCHIVE_INDEX = ROOT / "data" / "ShapeNet" / ".archive_index.json.gz"

# pieces_ref is not in the spec's column list: the number of separate things the
# real object is made of (a monitor and two loose speakers is 3), so that only
# pieces beyond it count as floating (decision 2026-10-01).
LABEL_COLUMNS = ("obj_id", "split", "category", "support", "parts_ref", "materials_ref",
                 "human_checked", "pieces_ref")
SUPPORT_VALUES = ("free_standing", "wall_mounted", "lies_flat", "handheld", "airborne_or_afloat")
ENCODER = "facebook/dinov2-small"
# Two independent samples of the SAME surface are 1.44 apart (max 2.99, x100) at
# 2048 points -- as far as the thresholds themselves, so the rule measured
# sampling noise. At 32768 the floor is 0.26 (max 0.58), well under every
# category's threshold, for 0.05 s a pair.
CLOUD_POINTS = 32768
N_VIEWS = 4
SPARE = 4  # extra candidates fetched per category per wave, for replacements


# -- fingerprints ---------------------------------------------------------------


@dataclass(frozen=True)
class Fingerprint:
    cloud: np.ndarray  # (CLOUD_POINTS, 3) in the ONet frame
    embedding: np.ndarray  # main view, L2-normalised


class Embedder:
    """Frozen DINOv2-small; the CLS token of each image, L2-normalised."""

    def __init__(self, name: str = ENCODER):
        self.name = name
        self._model = self._proc = None

    def _load(self) -> None:
        if self._model is None:
            from transformers import AutoImageProcessor, AutoModel

            self._proc = AutoImageProcessor.from_pretrained(self.name)
            self._model = AutoModel.from_pretrained(self.name).eval()

    @property
    def revision(self) -> str:
        """Model name and the exact weights commit, read from the local cache path."""
        from huggingface_hub import try_to_load_from_cache

        self._load()
        cached = try_to_load_from_cache(self.name, "config.json")
        commit = Path(cached).parent.name if isinstance(cached, str) else "unknown"
        return f"{self.name}@{commit}"

    def __call__(self, images: list[Image.Image]) -> np.ndarray:
        import torch

        self._load()
        with torch.no_grad():
            out = self._model(**self._proc(images=[im.convert("RGB") for im in images],
                                           return_tensors="pt"))
        cls = out.last_hidden_state[:, 0].numpy().astype(np.float64)
        return cls / np.linalg.norm(cls, axis=1, keepdims=True)


def load_cloud(npz: Path) -> np.ndarray:
    from ..chamfer import load_gt

    return load_gt(npz, CLOUD_POINTS, seed=0)


def cloud_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Chamfer L1 x100 between two clouds already in the same canonical frame."""
    from ..chamfer import chamfer

    return chamfer(a, b).chamfer_l1 * 100.0


def thresholds(test_clouds: dict[str, list[np.ndarray]]) -> dict[str, float]:
    """Per category: half the median of each test object's nearest test neighbour."""
    out = {}
    for category, clouds in test_clouds.items():
        nn = [min(cloud_distance(c, d) for j, d in enumerate(clouds) if j != i)
              for i, c in enumerate(clouds)]
        out[category] = 0.5 * float(np.median(nn))
    return out


@dataclass
class TestReferences:
    clouds: dict[str, list[np.ndarray]]  # category -> clouds
    embeddings: np.ndarray  # every test main view, (45, D)
    thresholds: dict[str, float]  # the ones applied
    rows: list[dict]  # obj_id, category, views -- only for labels.csv and the sheets
    spec_thresholds: dict[str, float] = field(default_factory=dict)  # reported only


def test_references(embedder: Callable[[list[Image.Image]], np.ndarray]) -> TestReferences:
    """The one read of test data before the final evaluation: fingerprints and views."""
    with guard.allow_test("M2 dedup fingerprints and label sheets"):
        objects = json.loads(guard.BENCHMARK.read_text())["objects"]
        clouds: dict[str, list[np.ndarray]] = {}
        rows, mains = [], []
        for o in objects:
            clouds.setdefault(o["category"], []).append(load_cloud(ROOT / o["npz"]))
            view_dir = (ROOT / o["image"]).parent
            views = [view_dir / f"{i:03d}.jpg" for i in range(N_VIEWS)]
            rows.append({"obj_id": o["model_id"], "category": o["category"], "views": views})
            mains.append(Image.open(views[0]))
        return TestReferences(clouds, embedder(mains), {c: DEDUP_CHAMFER for c in clouds}, rows,
                              spec_thresholds=thresholds(clouds))


def dedup_reason(obj_id: str, category: str, fp: Fingerprint, refs: TestReferences,
                 cosine_max: float = IMAGE_DEDUP_COSINE) -> tuple[str | None, dict]:
    """Why a candidate must be dropped (None if it may stay), plus its margins."""
    nearest = min((cloud_distance(fp.cloud, c) for c in refs.clouds.get(category, [])),
                  default=float("inf"))
    cos = float(np.max(refs.embeddings @ fp.embedding)) if len(refs.embeddings) else -1.0
    stats = {"nearest_test_chamfer": round(nearest, 4), "max_test_cosine": round(cos, 4),
             "threshold": round(refs.thresholds.get(category, 0.0), 4)}
    if obj_id in guard.TEST_IDS:
        return "same model id as a test object", stats
    if nearest < refs.thresholds.get(category, 0.0):
        return f"point cloud within {nearest:.3f} of a test object", stats
    if cos > cosine_max:
        return f"main view cosine {cos:.3f} to a test view", stats
    return None, stats


# -- choosing ---------------------------------------------------------------------


@dataclass
class Choice:
    accepted: dict[str, list[tuple[str, dict]]] = field(default_factory=dict)
    dropped: list[tuple[str, str, str, dict]] = field(default_factory=list)  # cat, id, why, stats
    exhausted: list[str] = field(default_factory=list)


def choose(
    candidates: dict[str, list[str]],
    fingerprint: Callable[[str, str], Fingerprint | None],
    refs: TestReferences,
    n_keep: int,
    prefetch: Callable[[list[tuple[str, str]]], None] | None = None,
) -> Choice:
    """Walk each category's seeded candidate order until ``n_keep`` survive dedup.

    Candidates are fetched in waves -- the number still missing plus a few
    spares, across all categories at once -- so the downloader can batch them.
    ``fingerprint`` returns None for a candidate whose files are incomplete.
    """
    choice = Choice(accepted={c: [] for c in candidates})
    cursor = {c: 0 for c in candidates}
    while True:
        wave = []
        for c, ids in candidates.items():
            need = n_keep - len(choice.accepted[c])
            if need <= 0:
                continue
            if cursor[c] >= len(ids):
                if c not in choice.exhausted:
                    choice.exhausted.append(c)
                continue
            take = ids[cursor[c]:cursor[c] + need + SPARE]
            cursor[c] += len(take)
            wave += [(c, i) for i in take]
        if not wave:
            return choice
        if prefetch is not None:
            prefetch(wave)
        for c, obj_id in wave:
            # The kept set is the first n_keep survivors in the seeded order, so a
            # spare after the quota is filled is simply never looked at.
            if len(choice.accepted[c]) >= n_keep:
                continue
            fp = fingerprint(c, obj_id)
            if fp is None:
                choice.dropped.append((c, obj_id, "incomplete files", {}))
                continue
            why, stats = dedup_reason(obj_id, c, fp, refs)
            if why:
                choice.dropped.append((c, obj_id, why, stats))
            else:
                choice.accepted[c].append((obj_id, stats))


# -- the pool on disk -------------------------------------------------------------


def _synset(category: str) -> str:
    from ..data.catalog import resolve

    return resolve(category)


def object_dir(category: str, obj_id: str) -> Path:
    return POOL_DIR / _synset(category) / obj_id


def official_order(split: str, seed: int, categories: Iterable[str] = LEGACY_CATEGORIES) -> dict[str, list[str]]:
    """ONet's official ``split`` list (train / val / test) per category, in a seeded order."""
    from ..data.shapenet_subset import DATASET_URL, read_split_lists

    synsets = {c: _synset(c) for c in categories}
    missing = [s for s in synsets.values() if not (POOL_DIR / s / f"{split}.lst").exists()]
    if missing:
        read_split_lists(DATASET_URL, POOL_DIR, missing, split=split)
    out = {}
    for c, s in synsets.items():
        ids = sorted(line.strip() for line in (POOL_DIR / s / f"{split}.lst").read_text().splitlines()
                     if line.strip())
        rng = np.random.default_rng([seed, int(s)])
        out[c] = [ids[i] for i in rng.permutation(len(ids))]
    return out


def train_candidates(seed: int, categories: Iterable[str] = LEGACY_CATEGORIES) -> dict[str, list[str]]:
    """ONet's official train list per category, in a seeded order."""
    return official_order("train", seed, categories)


def download(wave: list[tuple[str, str]], progress=None, with_occupancy: bool = False) -> None:
    """Fetch the views, cameras and point cloud of each (category, id) not on disk,
    and with ``with_occupancy`` ONet's IoU points too."""
    from ..data.shapenet_subset import DATASET_URL, fetch, index_archive, select_models

    need = ("pointcloud.npz", "points.npz") if with_occupancy else ("pointcloud.npz",)
    todo = [(c, i) for c, i in wave if not all((object_dir(c, i) / f).exists() for f in need)]
    if not todo:
        return
    index = index_archive(DATASET_URL, cache=ARCHIVE_INDEX)
    by_synset: dict[str, set[str]] = {}
    for c, i in todo:
        by_synset.setdefault(_synset(c), set()).add(i)
    entries = select_models(index, sorted({c for c, _ in todo}), 10**9, N_VIEWS, by_synset, with_occupancy)
    fetch(entries, POOL_DIR, DATASET_URL, progress)


def pool_fingerprint(embedder) -> Callable[[str, str], Fingerprint | None]:
    def fp(category: str, obj_id: str) -> Fingerprint | None:
        d = object_dir(category, obj_id)
        views = [d / "img_choy2016" / f"{i:03d}.jpg" for i in range(N_VIEWS)]
        if not (d / "pointcloud.npz").exists() or not all(v.exists() for v in views):
            return None
        return Fingerprint(load_cloud(d / "pointcloud.npz"), embedder([Image.open(views[0])])[0])
    return fp


# -- outputs ----------------------------------------------------------------------


def _rel(p: Path) -> str:
    # not resolve(): data/ may be a symlink to a disk outside the checkout
    return Path(os.path.abspath(p)).relative_to(ROOT).as_posix()


def split_objects(choice: Choice, n_train: int) -> list[dict]:
    objects = []
    for c in sorted(choice.accepted):
        for k, (obj_id, stats) in enumerate(choice.accepted[c]):
            d = object_dir(c, obj_id)
            objects.append({
                "obj_id": obj_id, "category": c, "synset": _synset(c),
                "split": "train" if k < n_train else "val",
                "image": _rel(d / "img_choy2016" / "000.jpg"),
                "views": [_rel(d / "img_choy2016" / f"{i:03d}.jpg") for i in range(N_VIEWS)],
                "cameras": _rel(d / "img_choy2016" / "cameras.npz"),
                "npz": _rel(d / "pointcloud.npz"),
                "dedup": stats,
            })
    return objects


def pool_available() -> bool:
    """Whether the train/val objects themselves are on disk. splits.json is
    versioned; the downloaded pool (POOL_DIR) is not."""
    if not SPLITS_PATH.exists():
        return False
    objects = json.loads(SPLITS_PATH.read_text())["objects"]
    return bool(objects) and all((ROOT / p).exists() for p in objects[0]["views"])


def load_objects(split: str | None = None) -> dict[str, dict]:
    """Train/val objects by obj_id. Never contains a test object."""
    objects = json.loads(SPLITS_PATH.read_text())["objects"]
    guard.assert_not_test([o["obj_id"] for o in objects])
    return {o["obj_id"]: o for o in objects if split is None or o["split"] == split}


def write_labels(objects: list[dict], test_rows: list[dict], path: Path = LABELS_PATH) -> None:
    """The label table, keeping every hand-entered value already in it."""
    old = {}
    if path.exists():
        with path.open() as fh:
            old = {r["obj_id"]: r for r in csv.DictReader(fh)}
    rows = [{"obj_id": o["obj_id"], "split": o["split"], "category": o["category"]}
            for o in sorted(objects, key=lambda o: (o["split"] != "train", o["category"]))]
    rows += [{"obj_id": r["obj_id"], "split": "test", "category": r["category"]}
             for r in sorted(test_rows, key=lambda r: r["category"])]
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=LABEL_COLUMNS)
        w.writeheader()
        for r in rows:
            prev = old.get(r["obj_id"], {})
            w.writerow({**{k: prev.get(k, "") for k in LABEL_COLUMNS}, **r,
                        "human_checked": prev.get("human_checked") or "0"})


# Categories whose support is obvious, pre-filled for review (decision
# 2026-10-01). Lamps and displays are left empty: hanging lamps and wall-hung
# screens are common enough that a default would be wrong too often.
PREFILL_SUPPORT = {"bench": "free_standing", "cabinet": "free_standing",
                   "chair": "free_standing", "sofa": "free_standing",
                   "table": "free_standing", "car": "free_standing",
                   "watercraft": "airborne_or_afloat"}


def prefill_support(path: Path = LABELS_PATH, mapping: dict[str, str] = PREFILL_SUPPORT) -> int:
    """Fill EMPTY support cells by category. Never overwrites a value and never
    marks a row human_checked -- a pre-filled row still has to be looked at."""
    with path.open() as fh:
        rows = list(csv.DictReader(fh))
    n = 0
    for r in rows:
        if not r["support"] and r["category"] in mapping:
            r["support"] = mapping[r["category"]]
            n += 1
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=LABEL_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return n


# -- how many separate pieces the real object is (decision 2026-10-01) -------------

PIECE_CELL = 0.01  # voxel size, as a fraction of the cloud's bounding diagonal
PIECE_MIN_SHARE = 0.01  # pieces with fewer points than this are debris, not parts


def gt_pieces(points: np.ndarray, cell: float = PIECE_CELL, min_share: float = PIECE_MIN_SHARE) -> int:
    """Separate pieces in a ground-truth surface cloud.

    Points are dropped into a voxel grid of ``cell`` x the diagonal, grown by
    one voxel so that gaps narrower than about two cells (the 2% CONTACT_TOL
    the verifier uses for "touching") are bridged, and the connected regions
    holding at least ``min_share`` of the points are counted.
    """
    from scipy import ndimage

    pts = np.asarray(points, dtype=np.float64)
    lo, hi = pts.min(0), pts.max(0)
    h = cell * max(float(np.linalg.norm(hi - lo)), 1e-9)
    idx = np.floor((pts - lo) / h).astype(int)
    grid = np.zeros(idx.max(0) + 1, dtype=bool)
    grid[tuple(idx.T)] = True
    cube = np.ones((3, 3, 3), dtype=bool)
    labels, n = ndimage.label(ndimage.binary_dilation(grid, structure=cube), structure=cube)
    counts = np.bincount(labels[tuple(idx.T)], minlength=n + 1)[1:]
    return max(1, int((counts >= min_share * len(pts)).sum()))


def fill_pieces_ref(path: Path = LABELS_PATH) -> dict[str, int]:
    """Count pieces from each object's ground truth into EMPTY pieces_ref cells.

    Returns the objects with more than one piece, which a human should look at.
    """
    npz = {o["obj_id"]: ROOT / o["npz"] for o in json.loads(SPLITS_PATH.read_text())["objects"]}
    with path.open() as fh:
        rows = list(csv.DictReader(fh))
    multi = {}
    with guard.allow_test("M2 reference labels from ground truth"):
        for o in json.loads(guard.BENCHMARK.read_text())["objects"]:
            npz[o["model_id"]] = ROOT / o["npz"]
        for r in rows:
            if not r.get("pieces_ref"):
                r["pieces_ref"] = str(gt_pieces(np.load(npz[r["obj_id"]])["points"]))
            if int(r["pieces_ref"]) > 1:
                multi[r["obj_id"]] = int(r["pieces_ref"])
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=LABEL_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return multi


# -- VLM pre-labels for support (decision 2026-10-01) ------------------------------
# A model from another vendor proposes every support label from the four views
# alone; a human reviews only where it disagrees with the category default or is
# unsure. The model is not told the category, so its answer and the default are
# two independent opinions.

SUPPORT_VLM_PATH = EVOLVE_DATA / "support_vlm.csv"
SUPPORT_REVIEW_PATH = EVOLVE_DATA / "support_review.md"
SUPPORT_VLM_COLUMNS = ("obj_id", "split", "category", "vlm_support", "confidence", "reason", "model")
REVIEW_CONFIDENCE = 0.8

SUPPORT_SYSTEM = "You classify objects from photographs. Reply with a single JSON object and nothing else."
SUPPORT_PROMPT = """\
The four images show one object from different angles. How is an object like \
this held up in normal use? Answer for the object in general, not for the pose \
in these images. Choose exactly one:

- "free_standing": it rests on a floor or a table by itself (a chair, a table, \
a cabinet, a car, a desk or floor lamp with a base, a monitor on a stand).
- "wall_mounted": it is fixed to a wall or hangs from a ceiling (a sconce, a \
chandelier or pendant lamp, a picture, a wall-hung screen).
- "lies_flat": it normally rests on its side or back (a phone, a book).
- "handheld": it is carried or held in the hand (a bottle, a tool, a tablet).
- "airborne_or_afloat": it flies or floats (an aircraft, a boat).

Reply with JSON:
{"support": "one of the five", "confidence": 0.0 to 1.0, "reason": "at most 15 words"}\
"""


def vlm_support(client, views: list[Path]) -> dict:
    """One object's proposed support. A reply that will not parse is retried once."""
    from ..llm import ContentRefusal, LLMError, Turn, extract_json
    from ..llm import Image as LLMImage

    turn = Turn("user", SUPPORT_PROMPT,
                [LLMImage.from_path(v, f"view {i + 1}") for i, v in enumerate(views)])
    error = ""
    for _ in range(2):
        try:
            text = client.complete(SUPPORT_SYSTEM, [turn], max_tokens=2000)
        except ContentRefusal:
            return {"vlm_support": "", "confidence": 0.0, "reason": "unavailable: refused by the content filter"}
        try:
            d = extract_json(text)
            support = str(d.get("support", "")).strip().lower()
            if support not in SUPPORT_VALUES:
                raise LLMError(f"support {support!r} is not one of {SUPPORT_VALUES}")
            return {"vlm_support": support,
                    "confidence": float(min(max(float(d.get("confidence", 0.0)), 0.0), 1.0)),
                    "reason": str(d.get("reason", ""))[:200]}
        except (LLMError, ValueError, TypeError, AttributeError) as exc:
            error = str(exc)
    return {"vlm_support": "", "confidence": 0.0, "reason": f"unavailable: {error[:150]}"}


def _all_label_objects() -> list[dict]:
    """Train, val and test objects with their four views, for labelling only."""
    out = [{"obj_id": o["obj_id"], "split": o["split"], "category": o["category"],
            "views": [ROOT / v for v in o["views"]]}
           for o in json.loads(SPLITS_PATH.read_text())["objects"]]
    with guard.allow_test("M2 support labels"):
        for o in json.loads(guard.BENCHMARK.read_text())["objects"]:
            view_dir = (ROOT / o["image"]).parent
            out.append({"obj_id": o["model_id"], "split": "test", "category": o["category"],
                        "views": [view_dir / f"{i:03d}.jpg" for i in range(N_VIEWS)]})
    return out


def prelabel_support(client, model: str, jobs: int = 6, log=print) -> int:
    """Ask the model about every object not already in support_vlm.csv. Returns calls made."""
    from concurrent.futures import ThreadPoolExecutor

    done = {}
    if SUPPORT_VLM_PATH.exists():
        with SUPPORT_VLM_PATH.open() as fh:
            done = {r["obj_id"]: r for r in csv.DictReader(fh) if r["vlm_support"]}
    todo = [o for o in _all_label_objects() if o["obj_id"] not in done]
    log(f"{len(todo)} objects to label with {model} ({len(done)} cached)")

    def one(o: dict) -> dict:
        return {"obj_id": o["obj_id"], "split": o["split"], "category": o["category"],
                "model": model, **vlm_support(client, o["views"])}

    with guard.allow_test("M2 support labels"), ThreadPoolExecutor(max_workers=jobs) as pool:
        for row in pool.map(one, todo):
            done[row["obj_id"]] = row
            log(f"  {row['split']:5s} {row['category']:10s} {row['obj_id'][:8]}  "
                f"{row['vlm_support'] or '??':20s} {row['confidence']:.2f}  {row['reason']}")
    with SUPPORT_VLM_PATH.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=SUPPORT_VLM_COLUMNS)
        w.writeheader()
        w.writerows(sorted(done.values(), key=lambda r: (r["split"], r["category"], r["obj_id"])))
    return len(todo)


def apply_prelabels(threshold: float = REVIEW_CONFIDENCE) -> list[dict]:
    """Fill empty support cells from the model and list the rows a human must review.

    Review: the model disagrees with a value already there (the category default
    or a human's), its confidence is below ``threshold``, or it gave no answer.
    Rows a human already checked are never touched and never listed.
    """
    with SUPPORT_VLM_PATH.open() as fh:
        vlm = {r["obj_id"]: r for r in csv.DictReader(fh)}
    with LABELS_PATH.open() as fh:
        rows = list(csv.DictReader(fh))
    review = []
    for line, r in enumerate(rows, start=2):
        v = vlm.get(r["obj_id"])
        if v is None or r["human_checked"] == "1":
            continue
        proposed, conf = v["vlm_support"], float(v["confidence"] or 0.0)
        before = r["support"]
        if not before and proposed:
            r["support"] = proposed
        why = []
        if not proposed:
            why.append("the model gave no answer")
        elif before and before != proposed:
            why.append(f"prefilled {before}, the model says {proposed}")
        if proposed and conf < threshold:
            why.append(f"model confidence {conf:.2f}")
        if why:
            review.append({"line": line, **r, "vlm": proposed, "confidence": conf,
                           "reason": v["reason"], "why": "; ".join(why)})
    with LABELS_PATH.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=LABEL_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return review


def write_review(review: list[dict], model: str) -> None:
    """The review list as markdown, plus one page of the flagged objects' views."""
    by_prefix = {p.name.split("_")[-1][:-4]: p.name for p in SHEETS_DIR.glob("*_*_*_*.png")}
    lines = ["# Support label review", "",
             f"Model `{model}` gave each support label from the 4 views alone (without the category). "
             "The rows below need review: the model disagrees with the existing value, its confidence is below "
             f"{REVIEW_CONFIDENCE}, or it gave no answer. In all other rows the model agrees with the existing value "
             "(or the value was empty and the model is confident), and those answers are already written to "
             "`labels.csv`.", "",
             "To fix a row: edit column 4, `support`, in the matching row of `labels.csv`; once checked, "
             "set column 7, `human_checked`, to `1`.", "",
             "| csv line | split | category | obj_id | current value | model answer | confidence | why review | "
             "model reason | sheet |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in review:
        lines.append(f"| {r['line']} | {r['split']} | {r['category']} | `{r['obj_id'][:8]}` | "
                     f"{r['support'] or '(empty)'} | {r['vlm'] or '–'} | {r['confidence']:.2f} | "
                     f"{r['why']} | {r['reason']} | `{by_prefix.get(r['obj_id'][:8], '?')}` |")
    if not review:
        lines.append("| – | – | – | – | – | – | – | nothing to review | – | – |")
    SUPPORT_REVIEW_PATH.write_text("\n".join(lines) + "\n")

    if review:
        tile, cap, cols = 200, 34, 4
        rows_n = (len(review) + cols - 1) // cols
        page = Image.new("RGB", (cols * 2 * tile, rows_n * (tile + cap)), "white")
        d = ImageDraw.Draw(page)
        views = {o["obj_id"]: o["views"] for o in _all_label_objects()}
        for i, r in enumerate(review):
            rr, c = divmod(i, cols)
            x, y = c * 2 * tile, rr * (tile + cap)
            vs = views[r["obj_id"]]
            with guard.allow_test("M2 support labels"):
                for j, v in enumerate((vs[0], vs[2])):
                    page.paste(Image.open(v).convert("RGB").resize((tile, tile), Image.LANCZOS),
                               (x + j * tile, y + cap))
            d.text((x + 4, y + 3), f"line {r['line']}  {r['split']} {r['category']} {r['obj_id'][:8]}",
                   fill=(20, 20, 20))
            d.text((x + 4, y + 17), f"now: {r['support'] or '-'}   model: {r['vlm'] or '-'} "
                                    f"({r['confidence']:.2f})", fill=(160, 30, 30))
            d.line([(x, y), (x, y + tile + cap)], fill=(200, 200, 200))
        page.save(SHEETS_DIR / "review_support.png")


def label_sheet(obj_id: str, split: str, category: str, views: list[Path], tile: int = 256) -> Image.Image:
    head = 28
    sheet = Image.new("RGB", (2 * tile, 2 * tile + head), "white")
    for i, v in enumerate(views[:4]):
        im = Image.open(v).convert("RGB").resize((tile, tile), Image.LANCZOS)
        sheet.paste(im, ((i % 2) * tile, head + (i // 2) * tile))
    ImageDraw.Draw(sheet).text((6, 8), f"{split}  {category}  {obj_id}", fill=(20, 20, 20))
    return sheet


def write_sheets(objects: list[dict], test_rows: list[dict]) -> int:
    SHEETS_DIR.mkdir(parents=True, exist_ok=True)
    # Generated, never hand-edited: a rerun that picks different objects must
    # not leave the old ones' sheets behind to be labelled by mistake.
    for old in SHEETS_DIR.glob("*.png"):
        old.unlink()
    n = 0
    counters: dict[tuple[str, str], int] = {}
    entries = [(o["obj_id"], o["split"], o["category"], [ROOT / v for v in o["views"]])
               for o in objects]
    with guard.allow_test("M2 dedup fingerprints and label sheets"):
        entries += [(r["obj_id"], "test", r["category"], r["views"]) for r in test_rows]
        for obj_id, split, category, views in entries:
            k = counters.get((split, category), 0)
            counters[(split, category)] = k + 1
            label_sheet(obj_id, split, category, views).save(
                SHEETS_DIR / f"{split}_{category}_{k:02d}_{obj_id[:8]}.png")
            n += 1
        write_overviews(entries)
    return n


def write_overviews(entries: list[tuple[str, str, str, list[Path]]], tile: int = 180) -> None:
    """One page per category: every object's main view and a second angle, captioned
    with split and the id prefix that labels.csv rows start with."""
    by_cat: dict[str, list] = {}
    for e in entries:
        by_cat.setdefault(e[2], []).append(e)
    cols, cap = 4, 18
    for category, items in by_cat.items():
        rows = (len(items) + cols - 1) // cols
        page = Image.new("RGB", (cols * 2 * tile, rows * (tile + cap)), "white")
        d = ImageDraw.Draw(page)
        for i, (obj_id, split, _, views) in enumerate(items):
            r, c = divmod(i, cols)
            x, y = c * 2 * tile, r * (tile + cap)
            for j, v in enumerate((views[0], views[min(2, len(views) - 1)])):
                page.paste(Image.open(v).convert("RGB").resize((tile, tile), Image.LANCZOS),
                           (x + j * tile, y + cap))
            d.text((x + 4, y + 3), f"{split}  {obj_id[:8]}", fill=(20, 20, 20))
            d.line([(x, y), (x, y + tile + cap)], fill=(200, 200, 200))
        page.save(SHEETS_DIR / f"overview_{category}.png")


def write_report(choice: Choice, refs: TestReferences, objects: list[dict], seed: int,
                 encoder: str, path: Path = REPORT_PATH) -> None:
    lines = ["# Dedup report", "",
             f"- Seed {seed}; candidates come from the official ONet train list; image encoder `{encoder}`.",
             f"- Rules: same model id → drop; point-cloud Chamfer (×100, {CLOUD_POINTS} points) to any test object "
             f"of the same category below the threshold → drop; main-view embedding cosine > {IMAGE_DEDUP_COSINE} "
             "with any test main view → drop.",
             f"- The point-cloud threshold actually applied is fixed at {DEDUP_CHAMFER} (drops only near-duplicates, "
             "decided 2026-10-01); the spec's original threshold (half the median Chamfer to the nearest test object) "
             "is listed for comparison only. Two samplings of the same object differ by about 0.26 (max 0.58), "
             "which is the noise floor.",
             "", "| Category | Applied threshold | Spec threshold (for comparison) | Kept | Dropped | "
             "Nearest-test Chamfer among kept | Max cosine among kept |",
             "|---|---|---|---|---|---|---|"]
    for c in sorted(choice.accepted):
        kept = [s for _, s in choice.accepted[c]]
        dropped = [d for d in choice.dropped if d[0] == c]
        lines.append(f"| {c} | {refs.thresholds.get(c, 0):.3f} | {refs.spec_thresholds.get(c, 0):.3f} | "
                     f"{len(kept)} | {len(dropped)} | "
                     f"{min((s['nearest_test_chamfer'] for s in kept), default=float('nan')):.3f} | "
                     f"{max((s['max_test_cosine'] for s in kept), default=float('nan')):.3f} |")
    lines += ["", "## Dropped candidates", ""]
    lines += ([f"- {c} `{i}`: {why}" for c, i, why, _ in choice.dropped] or ["None."])
    if choice.exhausted:
        lines += ["", f"**Categories that ran out of candidates: {', '.join(choice.exhausted)}**"]
    n_train = sum(o["split"] == "train" for o in objects)
    n_val = sum(o["split"] == "val" for o in objects)
    lines += ["", f"Result: train {n_train}, val {n_val}, no overlap with test (guard check passed).", ""]
    path.write_text("\n".join(lines))


def make(seed: int = SPLIT_SEED, n_train: int = N_TRAIN_PER_CATEGORY,
         n_val: int = N_VAL_PER_CATEGORY, progress=None, log=print) -> dict:
    """Build splits.json, labels.csv, the label sheets and the dedup report."""
    embedder = Embedder()
    log("fingerprinting the test set ...")
    refs = test_references(embedder)
    log("ordering ONet train candidates ...")
    candidates = train_candidates(seed)
    choice = choose(candidates, pool_fingerprint(embedder), refs, n_train + n_val,
                    prefetch=lambda wave: download(wave, progress))
    objects = split_objects(choice, n_train)
    guard.assert_not_test([o["obj_id"] for o in objects]
                          + [p for o in objects for p in (o["npz"], *o["views"])])
    LEGACY_SPLITS_PATH.parent.mkdir(parents=True, exist_ok=True)
    LEGACY_SPLITS_PATH.write_text(json.dumps({
        "seed": seed, "source_list": "ONet train.lst", "encoder": embedder.revision,
        "cloud_points": CLOUD_POINTS,
        "thresholds": {c: round(t, 4) for c, t in refs.thresholds.items()},
        "spec_thresholds": {c: round(t, 4) for c, t in refs.spec_thresholds.items()},
        "objects": objects,
    }, indent=2))
    write_labels(objects, refs.rows)
    n_sheets = write_sheets(objects, refs.rows)
    write_report(choice, refs, objects, seed, embedder.revision)
    return {"train": sum(o["split"] == "train" for o in objects),
            "val": sum(o["split"] == "val" for o in objects),
            "dropped": len(choice.dropped), "exhausted": choice.exhausted, "sheets": n_sheets}
