"""Exemplar library: whole teacher decompositions of similar objects.

An entry is a delivered teacher result that is physically clean and at least as
close to the true surface as the median of its category. Retrieval embeds the
query photos with the same frozen encoder the splits use (DINOv2-small, the CLS
token averaged over the views and L2-normalised), keeps the analysis's category
when it names one, and returns the nearest entries by cosine.

An object never retrieves itself: entries remember a hash of each of their
source photos, and any entry sharing one with the query is skipped -- the only
way to tell, since serving sees image bytes and nothing else.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

CATEGORY_WORDS: dict[str, tuple[str, ...]] = {
    "chair": ("chair", "armchair", "stool", "recliner"),
    "sofa": ("sofa", "couch", "loveseat", "settee", "sectional", "chaise"),
    "bench": ("bench",),
    "table": ("table", "desk"),
    "lamp": ("lamp", "chandelier", "lantern", "sconce", "light", "lampshade"),
    "cabinet": ("cabinet", "cupboard", "dresser", "wardrobe", "drawers", "chest", "bookcase",
                "bookshelf", "shelf", "shelving", "sideboard", "nightstand", "locker"),
    "car": ("car", "vehicle", "truck", "van", "suv", "sedan", "jeep", "bus", "automobile", "coupe",
            "convertible", "roadster", "pickup", "hatchback", "limousine"),
    "display": ("monitor", "display", "screen", "tv", "television"),
    "watercraft": ("boat", "ship", "yacht", "vessel", "watercraft", "canoe", "kayak", "sailboat",
                   "submarine", "ferry", "warship", "cruiser", "tanker", "speedboat", "raft"),
    "airplane": ("airplane", "aeroplane", "plane", "aircraft", "airliner", "jetliner", "fighter",
                 "bomber", "glider", "biplane", "seaplane", "warplane"),
    "rifle": ("rifle", "gun", "shotgun", "musket", "carbine", "firearm", "sniper"),
    "loudspeaker": ("loudspeaker", "speaker", "subwoofer", "woofer", "soundbar"),
    "telephone": ("telephone", "phone", "smartphone", "cellphone", "handset", "mobile", "iphone"),
}
_WORD_TO_CATEGORY = {w: c for c, ws in CATEGORY_WORDS.items() for w in ws}

NOTE = ("Use its part breakdown and how the parts connect; take every proportion "
        "from your own photos.")


def category_of(text: str | None) -> str | None:
    """One of the nine categories from the analysis's free-text category, read
    from the head noun backwards ("table lamp" is a lamp); None if none fits."""
    toks = [t for t in re.split(r"[^a-z]+", str(text or "").lower()) if t]
    for t in reversed(toks):
        c = _WORD_TO_CATEGORY.get(t) or _WORD_TO_CATEGORY.get(t.rstrip("s"))
        if c:
            return c
    return None


def image_hash(path: Path) -> str:
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


def mean_embedding(embedder, images) -> np.ndarray:
    """Average of the per-view embeddings, L2-normalised."""
    e = np.asarray(embedder(images), dtype=np.float64).mean(axis=0)
    return e / (np.linalg.norm(e) or 1.0)


@dataclass
class Exemplar:
    id: str
    category: str
    support: str
    thumbnail: str  # relative to the snapshot directory
    embedding: list[float]
    parts: dict[str, int]  # role counts
    primitives: list[dict]
    metrics: dict
    image_hashes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def eligible(results: list[dict], rubric_gate: bool = False) -> list[dict]:
    """Physically clean results whose Chamfer is at most their category's median.

    ``results``: one dict per delivered teacher result with ``obj_id``,
    ``category``, ``chamfer``, ``pieces``, ``pieces_ref``, ``fall`` and
    ``support``. Clean = no more pieces than the real object, and no major fall
    where the reference says the object stands on the floor.

    ``rubric_gate`` (round 2) also asks for a VLM rubric score (``rubric``) at
    least the category's median, so a result that is close in Chamfer but looks
    wrong -- a ship whose bow is a separate arrowhead -- is not shown as a model
    answer. A median, not a fixed line: cars sit near 60, plain panels near 100.
    """
    out = []
    for cat in sorted({r["category"] for r in results}):
        rs = [r for r in results if r["category"] == cat and r.get("chamfer") is not None]
        if not rs:
            continue
        median = float(np.median([r["chamfer"] for r in rs]))
        graded = [r["rubric"] for r in rs if r.get("rubric") is not None]
        rubric_median = float(np.median(graded)) if graded else None
        for r in rs:
            clean = r["pieces"] <= r["pieces_ref"] and not (r["fall"] and r["support"] == "free_standing")
            looks = (not rubric_gate or (r.get("rubric") is not None and rubric_median is not None
                                         and r["rubric"] >= rubric_median))
            if clean and r["chamfer"] <= median and looks:
                out.append(r)
    return out


def compact_primitives(prims: list[dict]) -> list[dict]:
    """The fields a propose reply uses, rounded, for the prompt."""
    keep = ("name", "kind", "size", "shape", "rotation_deg", "position", "material", "form", "hole", "waist",
            "taper", "bend_deg", "bend_dir_deg", "deform_axis", "spine", "profile", "roundness", "repeat")
    out = []
    for p in prims:
        q = {k: p[k] for k in keep if k in p}
        if q.get("kind") in (None, "ellipsoid"):
            q.pop("hole", None)
            q.pop("waist", None)
        out.append(q)
    return out


def retrieve(entries: list[Exemplar], query: np.ndarray, category: str | None, k: int,
             exclude_hashes: set[str] = frozenset()) -> list[Exemplar]:
    pool = [e for e in entries if not (set(e.image_hashes) & set(exclude_hashes))]
    if category is not None:
        pool = [e for e in pool if e.category == category]
    if not pool or k <= 0:
        return []
    sims = np.array([np.asarray(e.embedding) @ query for e in pool])
    return [pool[i] for i in np.argsort(-sims, kind="stable")[:k]]
