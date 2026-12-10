"""The 13 ShapeNet categories used by Occupancy Networks / SuperDec.

SuperDec's `in-category` experiment trains on all 13; the `out-of-category`
experiment trains on the six marked ``train_split`` below and evaluates on the
remaining seven.
"""

from __future__ import annotations

SYNSETS: dict[str, str] = {
    "02691156": "airplane",
    "02828884": "bench",
    "02933112": "cabinet",
    "02958343": "car",
    "03001627": "chair",
    "03211117": "display",
    "03636649": "lamp",
    "03691459": "loudspeaker",
    "04090263": "rifle",
    "04256520": "sofa",
    "04379243": "table",
    "04401088": "telephone",
    "04530566": "watercraft",
}

NAME_TO_SYNSET: dict[str, str] = {v: k for k, v in SYNSETS.items()}

# Categories SuperDec trains on in the out-of-category experiment.
OUT_OF_CATEGORY_TRAIN = ("airplane", "bench", "chair", "lamp", "rifle", "table")
OUT_OF_CATEGORY_TEST = tuple(n for n in SYNSETS.values() if n not in OUT_OF_CATEGORY_TRAIN)


def resolve(name_or_synset: str) -> str:
    """Accept either a synset id or a human-readable category name."""
    if name_or_synset in SYNSETS:
        return name_or_synset
    key = name_or_synset.strip().lower()
    if key in NAME_TO_SYNSET:
        return NAME_TO_SYNSET[key]
    raise KeyError(f"unknown ShapeNet category {name_or_synset!r}; known: {sorted(NAME_TO_SYNSET)}")
