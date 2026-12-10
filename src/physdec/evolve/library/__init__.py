"""Retrieval library: snapshots and prompt injection.

A snapshot is a directory named by the hash of its content -- exemplars with
their thumbnails, insights, material priors -- so a run can name exactly which
library it used. ``Library.context`` turns one analysis and its photos into the
text and images placed in the propose turn, in a fixed order: the exemplar
(thumbnail + primitives JSON), then the insights by weight, then the material
priors. The whole block may not be longer than the current propose turn for the
same analysis (``SEED_CURRENT``): lowest-weight insights go first, then exemplars.

Nothing here scores and nothing here reads ground truth; the embedder is loaded
on the first retrieval only.
"""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class LibraryContext:
    """What retrieval adds to one propose call: text, and any images it refers to."""

    text: str = ""
    images: tuple = ()
    retrieved: dict = field(default_factory=dict)


SNAPSHOT_FILES = ("meta.json", "exemplars.json", "insights.json", "priors.json")


def snapshot_hash(directory: Path) -> str:
    """Content hash of a snapshot: its JSON files and thumbnails, in a fixed order."""
    h = hashlib.sha256()
    d = Path(directory)
    for name in SNAPSHOT_FILES:
        if name == "meta.json":
            meta = json.loads((d / name).read_text())
            meta.pop("hash", None)
            h.update(json.dumps(meta, sort_keys=True).encode())
        else:
            h.update((d / name).read_bytes())
    for p in sorted((d / "thumbs").glob("*.png")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


class Library:
    def __init__(self, directory: Path, exemplars: list, insights: list, priors: dict, meta: dict,
                 embedder=None):
        from ..config import EXEMPLAR_K, MAX_INSIGHTS, PRIOR_TOP_N

        self.directory = Path(directory)
        self.exemplars, self.insights, self.priors, self.meta = exemplars, insights, priors, meta
        self.k = int(meta.get("exemplar_k", EXEMPLAR_K))
        self.max_insights = int(meta.get("max_insights", MAX_INSIGHTS))
        self.prior_top_n = int(meta.get("prior_top_n", PRIOR_TOP_N))
        self.max_chars = meta.get("max_chars")  # None: the current propose turn for the same analysis
        self.hash = meta.get("hash", "")
        self._embedder = embedder
        self._lock = threading.Lock()  # evaluations run in threads; the encoder and the counts are shared
        self.usage: dict[str, dict[str, float]] = {}

    @classmethod
    def load(cls, directory: Path, embedder=None) -> "Library":
        from .exemplars import Exemplar
        from .insights import Insight

        d = Path(directory)
        meta = json.loads((d / "meta.json").read_text())
        return cls(d, [Exemplar(**e) for e in json.loads((d / "exemplars.json").read_text())],
                   [Insight.from_dict(i) for i in json.loads((d / "insights.json").read_text())],
                   json.loads((d / "priors.json").read_text()), meta, embedder)

    def _embed(self, images: list[Path]):
        from ...imaging import load_image
        from .exemplars import mean_embedding

        with self._lock:
            if self._embedder is None:
                from ..splits import Embedder

                self._embedder = Embedder(self.meta.get("encoder", "facebook/dinov2-small"))
            return mean_embedding(self._embedder, [load_image(p) for p in images])

    def context(self, analysis: dict[str, Any], images: list[Path]) -> LibraryContext:
        from PIL import Image

        from ...llm import Image as LLMImage
        from .exemplars import NOTE as EX_NOTE
        from .exemplars import category_of, compact_primitives, image_hash, retrieve
        from .insights import HEADER, select
        from .priors import NOTE as PRIOR_NOTE
        from .priors import prior_lines, role_of

        category = category_of(analysis.get("category"))
        names = [str(p.get("name", "")) for p in analysis.get("parts", []) or [] if isinstance(p, dict)]
        roles = {role_of(n) for n in names} - {"other"}
        exemplars = retrieve(self.exemplars, self._embed(images), category, self.k,
                             {image_hash(p) for p in images}) if self.exemplars and self.k else []
        insights = select(self.insights, category, roles, self.max_insights)
        lines, prior_roles = prior_lines(self.priors, category, names, self.prior_top_n)

        def render(exs, ins) -> str:
            blocks = []
            for n, e in enumerate(exs, 1):
                label = "library exemplar" if len(exs) == 1 else f"library exemplar {n}"
                blocks.append(
                    f'Reference decomposition of a similar object. The image "{label}" shows its photo '
                    f"(left) and that decomposition drawn in its materials (right). {EX_NOTE}\n"
                    + json.dumps({"primitives": compact_primitives(e.primitives)}, separators=(",", ":")))
            if ins:
                blocks.append(HEADER + "\n" + "\n".join(i.line() for i in ins))
            if lines:
                blocks.append(f"Material priors for parts like yours. {PRIOR_NOTE}\n" + "\n".join(lines))
            return "\n\n".join(blocks)

        cap = self.max_chars
        if cap is None:
            from ..prompt_blocks import SEED_CURRENT, SEED_CURRENT_EXT, assemble

            current = (assemble(SEED_CURRENT_EXT, None, "loop_ext") if self.meta.get("extended")
                       else assemble(SEED_CURRENT))
            cap = len(current.propose(analysis, 14))
        text = render(exemplars, insights)
        while len(text) > cap and (insights or exemplars):
            if insights:
                insights = insights[:-1]
            else:
                exemplars = exemplars[:-1]
            text = render(exemplars, insights)
        images_out = tuple(
            LLMImage.from_pil(Image.open(self.directory / e.thumbnail).convert("RGB"),
                              "library exemplar" if len(exemplars) == 1 else f"library exemplar {n}")
            for n, e in enumerate(exemplars, 1))
        retrieved = {"exemplars": [e.id for e in exemplars], "insights": [i.id for i in insights],
                     "priors": prior_roles, "category": category, "library": self.hash}
        return LibraryContext(text, images_out, retrieved)

    def record(self, retrieved: dict, score: float) -> None:
        """Count each retrieved entry's uses and the scores they came with."""
        with self._lock:
            for kind in ("exemplars", "insights"):
                for entry in retrieved.get(kind, []) or []:
                    u = self.usage.setdefault(entry, {"uses": 0, "score_sum": 0.0})
                    u["uses"] += 1
                    u["score_sum"] += float(score)

    def usage_table(self) -> dict[str, dict[str, float]]:
        return {k: {"uses": v["uses"], "mean_score": v["score_sum"] / v["uses"]}
                for k, v in sorted(self.usage.items()) if v["uses"]}


def save_snapshot(root: Path, exemplars: list, insights: list, priors: dict, meta: dict,
                  thumbnails: dict[str, Any]) -> Path:
    """Write a snapshot under ``root/<hash>/`` and return that directory.

    ``thumbnails``: exemplar id -> PIL image. Exemplar ``thumbnail`` fields are
    set to their path inside the snapshot.
    """
    import shutil
    import tempfile

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=root, prefix=".building_"))
    (tmp / "thumbs").mkdir()
    for e in exemplars:
        e.thumbnail = f"thumbs/{e.id}.png"
        thumbnails[e.id].save(tmp / e.thumbnail)
    (tmp / "exemplars.json").write_text(json.dumps([e.to_dict() for e in exemplars], indent=1))
    (tmp / "insights.json").write_text(json.dumps([i.to_dict() for i in insights], indent=1))
    (tmp / "priors.json").write_text(json.dumps(priors, indent=1, sort_keys=True))
    (tmp / "meta.json").write_text(json.dumps(meta, indent=1, sort_keys=True))
    digest = snapshot_hash(tmp)
    meta = {**meta, "hash": digest}
    (tmp / "meta.json").write_text(json.dumps(meta, indent=1, sort_keys=True))
    dest = root / digest
    if dest.exists():
        shutil.rmtree(tmp)
    else:
        tmp.rename(dest)
    return dest
