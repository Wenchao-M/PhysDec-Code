"""Fetch a subset of the SuperDec training data without downloading 68 GiB.

SuperDec trains on the Occupancy-Networks release of ShapeNet
(``dataset_small_v1.1.zip``). Their ``scripts/download_shapenet.sh`` pulls the
whole 68 GiB archive and then throws away everything except ``pointcloud.npz``
and the split ``.lst`` files.

The archive is served from S3 with ``Accept-Ranges: bytes``, so we read the ZIP
central directory over HTTP and pull only the members we want. We keep the
``img_choy2016`` renderings too -- SuperDec discards them because it consumes
point clouds, but they are the single-image inputs this project is built around.

Per model the archive holds::

    <synset>/<model_id>/img_choy2016/{000..023}.jpg, cameras.npz
    <synset>/<model_id>/pointcloud.npz     # 100k surface points + normals
    <synset>/<model_id>/points.npz         # occupancy samples (not needed here)
    <synset>/<model_id>/model.binvox       # voxels (not needed here)
"""

from __future__ import annotations

import gzip
import json
import posixpath
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from .catalog import SYNSETS, resolve

DATASET_URL = (
    "https://s3.eu-central-1.amazonaws.com/avg-projects/occupancy_networks/"
    "data/dataset_small_v1.1.zip"
)

# Members we keep for each selected model, matched against the basename.
KEEP_POINTCLOUD = "pointcloud.npz"
KEEP_CAMERAS = "cameras.npz"
KEEP_OCCUPANCY = "points.npz"  # ONet's IoU points; only fetched when asked for
_IMG_RE = re.compile(r"img_choy2016/(\d+)\.jpg$")
_MODEL_RE = re.compile(r"^ShapeNet/(\d{8})/([0-9a-f]+)/")


@dataclass
class ModelEntry:
    """One ShapeNet model and the archive members we want from it."""

    synset: str
    model_id: str
    # Entries of the flat archive index: {"name", "offset", "size"}.
    members: list[dict] = field(default_factory=list)

    @property
    def category(self) -> str:
        return SYNSETS.get(self.synset, self.synset)

    def sort_key(self) -> int:
        return min(m["offset"] for m in self.members)


def _open_archive(url: str = DATASET_URL):
    from remotezip import RemoteZip

    # A generous initial buffer keeps the central-directory scan to one request.
    return RemoteZip(url, initial_buffer_size=1 << 22)


def index_archive(url: str = DATASET_URL, cache: Path | None = None) -> list[dict]:
    """Read the ZIP central directory and return a lightweight member index.

    The archive holds 1.3M entries, so reading the central directory costs a
    ~150 MB transfer and about 20 s. The result is cached gzipped (~15 MB) so
    that widening the subset later is instant and free.
    """
    if cache is not None and cache.exists():
        with gzip.open(cache, "rt") as fh:
            return json.load(fh)

    with _open_archive(url) as zf:
        index = [
            {"name": info.filename, "offset": info.header_offset, "size": info.file_size}
            for info in zf.infolist()
            if not info.is_dir()
        ]

    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(".tmp")
        with gzip.open(tmp, "wt") as fh:
            json.dump(index, fh)
        tmp.replace(cache)
    return index


def wanted_member(name: str, n_views: int, with_occupancy: bool = False) -> bool:
    base = posixpath.basename(name)
    if base in (KEEP_POINTCLOUD, KEEP_CAMERAS) or (with_occupancy and base == KEEP_OCCUPANCY):
        return True
    m = _IMG_RE.search(name)
    return m is not None and int(m.group(1)) < n_views


def select_models(
    index: Sequence[dict],
    categories: Iterable[str],
    per_category: int,
    n_views: int,
    split_filter: dict[str, set[str]] | None = None,
    with_occupancy: bool = False,
) -> list[ModelEntry]:
    """Group the flat member index into per-model bundles, capped per category."""
    synsets = {resolve(c) for c in categories}
    by_model: dict[tuple[str, str], list[dict]] = {}
    for entry in index:
        m = _MODEL_RE.match(entry["name"])
        if m is None:
            continue
        synset, model_id = m.group(1), m.group(2)
        if synset not in synsets:
            continue
        if split_filter is not None and model_id not in split_filter.get(synset, set()):
            continue
        if not wanted_member(entry["name"], n_views, with_occupancy):
            continue
        by_model.setdefault((synset, model_id), []).append(entry)

    selected: list[ModelEntry] = []
    counts: dict[str, int] = {}
    # Deterministic order so repeated runs pick the same models.
    for (synset, model_id) in sorted(by_model):
        members = by_model[(synset, model_id)]
        names = {posixpath.basename(e["name"]) for e in members}
        # Require both an input image and the ground-truth surface samples.
        if KEEP_POINTCLOUD not in names or not any(_IMG_RE.search(e["name"]) for e in members):
            continue
        if counts.get(synset, 0) >= per_category:
            continue
        counts[synset] = counts.get(synset, 0) + 1
        selected.append(ModelEntry(synset, model_id, members))
    return selected


def read_split_lists(
    url: str, out_dir: Path, synsets: Iterable[str], split: str = "test"
) -> dict[str, set[str]]:
    """Pull one of the official ``train`` / ``val`` / ``test`` ``.lst`` files per synset."""
    splits: dict[str, set[str]] = {}
    with _open_archive(url) as zf:
        for synset in synsets:
            name = f"ShapeNet/{synset}/{split}.lst"
            try:
                raw = zf.read(name)
            except KeyError:
                continue
            ids = {line.strip() for line in raw.decode().splitlines() if line.strip()}
            splits[synset] = ids
            dest = out_dir / synset / f"{split}.lst"
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(raw)
    return splits


def fetch(entries: list[ModelEntry], out_dir: Path, url: str = DATASET_URL, progress=None) -> None:
    """Write the members of ``entries`` under ``out_dir``, skipping complete files.

    Extracted in archive order: remotezip reuses one streaming range request for
    members that are close together, so ordering by offset avoids a refetch
    storm (a random order would issue one HTTP request per file).
    """
    entries = sorted(entries, key=ModelEntry.sort_key)
    total_bytes = sum(m["size"] for e in entries for m in e.members)
    done_bytes = 0
    started = time.time()
    with _open_archive(url) as zf:
        for i, entry in enumerate(entries):
            for member in sorted(entry.members, key=lambda m: m["offset"]):
                dest = out_dir / Path(member["name"]).relative_to("ShapeNet")
                if dest.exists() and dest.stat().st_size == member["size"]:
                    done_bytes += member["size"]
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(zf.read(member["name"]))
                done_bytes += member["size"]
            if progress is not None:
                progress(i + 1, len(entries), done_bytes, total_bytes, time.time() - started, entry)


def download(
    out_dir: Path,
    categories: Iterable[str] | None = None,
    per_category: int = 20,
    n_views: int = 4,
    url: str = DATASET_URL,
    test_split_only: bool = True,
    progress=None,
) -> list[ModelEntry]:
    """Download the selected subset into ``out_dir`` laid out like the original."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    categories = list(categories) if categories else list(SYNSETS.values())
    synsets = [resolve(c) for c in categories]

    split_filter = None
    if test_split_only:
        split_filter = read_split_lists(url, out_dir, synsets)
        if not split_filter:
            split_filter = None

    index = index_archive(url, cache=out_dir / ".archive_index.json.gz")
    models = select_models(index, categories, per_category, n_views, split_filter)
    models.sort(key=ModelEntry.sort_key)
    fetch(models, out_dir, url, progress)

    manifest = {
        "source": url,
        "categories": categories,
        "per_category": per_category,
        "n_views": n_views,
        "test_split_only": test_split_only,
        "models": [
            {"synset": e.synset, "category": e.category, "model_id": e.model_id} for e in models
        ],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return models
