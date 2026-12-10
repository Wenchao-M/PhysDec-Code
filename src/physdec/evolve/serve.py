"""Serving mode: analyse -> propose, two model calls, no feedback loop (M4).

This is round 0 of the agent loop and nothing after it: the same conversation
(analyse turn with the photos, the analysis as the assistant turn, the propose
turn with the photos again and the exponent reference sheet), the same model
call and JSON repair (``physdec.proposal``), the same post-processing. With
``SEED_CURRENT`` and ``variant="loop"`` it sends exactly what the agent sends.

It deliberately imports nothing that scores: no Chamfer, no physics, no
MuJoCo, and it calls no renderer -- the reference sheet is read from the same
cache the agent writes. The only inputs the model sees are image bytes and
the prompts; paths, file names, ground truth and labels never enter the turns.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from PIL import Image

from ..imaging import load_image, upscale_for_vision
from ..llm import Image as LLMImage
from ..llm import LLMClient, Transcript, Turn, build_client
from ..prompts import known_camera
from ..proposal import ask_json, to_primitive_set
from .config import TASK_MODEL
from .library import LibraryContext
from .prompt_blocks import assemble, components_hash, frozen_hash, is_extended


class Library(Protocol):
    """What serving needs from a retrieval library (built in M7)."""

    def context(self, analysis: dict[str, Any], images: list[Path]) -> LibraryContext: ...


@dataclass
class ServeConfig:
    model: str = TASK_MODEL
    backend: str | None = None
    variant: str = "serving"  # S0 uses "loop"; round 2 the "_ext" variants
    max_primitives: int = 14
    repair_attempts: int = 2
    assets_dir: Path = Path(".physdec_assets")  # where the agent caches the reference sheet
    transcript: Path | None = None
    known_camera: bool = True  # tell the model the first photo's camera from cameras.npz, when there is one


@dataclass
class ServeResult:
    analysis: dict
    primitives: list[dict]  # after the existing post-processing
    category: str
    retrieved: dict  # {"exemplars": [...ids], "insights": [...ids], "priors": [...roles]}
    raw_responses: list[str]
    errors: list[str]  # JSON repair retries and the like
    calls: int
    seconds: float
    prompt: dict = field(default_factory=dict)  # variant, components and frozen hashes, model

    def to_dict(self) -> dict:
        return {"analysis": self.analysis, "category": self.category,
                "primitives": self.primitives, "retrieved": self.retrieved,
                "raw_responses": self.raw_responses, "errors": self.errors,
                "calls": self.calls, "seconds": round(self.seconds, 2), "prompt": self.prompt}


class _Recorder:
    """Passes calls through, keeping every raw reply and the count."""

    def __init__(self, client: LLMClient):
        self.client = client
        self.name = getattr(client, "name", "?")
        self.model = getattr(client, "model", "")
        self.raw: list[str] = []

    def complete(self, system: str, turns, max_tokens: int = 4096) -> str:
        text = self.client.complete(system, turns, max_tokens)
        self.raw.append(text)
        return text


def view_labels(images: list[Path]) -> list[str]:
    """The labels the agent gives its photos: relative azimuth when the ShapeNet
    camera file is beside the first image, a neutral label otherwise."""
    from ..imaging import choy_companion_views

    offsets = {Path(p).resolve(): d for p, d, _ in choy_companion_views(images[0], limit=10**6)}
    labels = ["input photo"]
    for path in images[1:]:
        d = offsets.get(Path(path).resolve())
        labels.append(f"same object, camera {d:+.0f} deg in azimuth from the first"
                      if d is not None else "same object, another view")
    return labels


def reference_sheet(assets_dir: Path) -> Image.Image:
    """The exponent reference sheet, from the agent's cache; drawn once if missing."""
    cache = Path(assets_dir) / "shape_reference.png"
    if cache.exists():
        return Image.open(cache).convert("RGB")
    from ..viz import shape_reference_sheet  # only the first time, ever

    return shape_reference_sheet(cache=cache)


def serve(images: list[Path], prompts_components: dict[str, str], library: Library | None,
          cfg: ServeConfig, client: LLMClient | None = None) -> ServeResult:
    """Decompose one object from its photos with two model calls."""
    started = time.time()
    images = [Path(p) for p in images]
    if client is None:
        client = build_client(backend=cfg.backend, model=cfg.model,
                              transcript=Transcript(cfg.transcript) if cfg.transcript else None)
    rec = _Recorder(client)
    errors: list[str] = []

    photos = [LLMImage.from_pil(upscale_for_vision(load_image(p)), label)
              for p, label in zip(images, view_labels(images))]
    base = assemble(prompts_components, None, cfg.variant)
    known = known_camera(images[0]) if cfg.known_camera else None  # None: estimated, as for any photo

    turns = [Turn("user", base.analyse + (known[1] if known else ""), photos)]
    analysis = ask_json(rec, base.system, turns, "analysis", cfg.repair_attempts, errors)
    if known:  # the measured camera, whatever the reply rounded it to
        analysis["camera"] = dict(known[0])

    ctx = library.context(analysis, images) if library is not None else None
    prompts = assemble(prompts_components, ctx, cfg.variant) if ctx is not None else base
    turns.append(Turn("assistant", json.dumps(analysis)))
    turns.append(Turn("user", prompts.propose(analysis, cfg.max_primitives),
                      [*photos,
                       LLMImage.from_pil(reference_sheet(cfg.assets_dir), "superquadric exponent reference"),
                       *prompts.propose_images]))
    payload = ask_json(rec, prompts.system, turns, "primitives", cfg.repair_attempts, errors)
    ps = to_primitive_set(payload, analysis, cfg.max_primitives, extended=is_extended(cfg.variant))

    retrieved = {"exemplars": [], "insights": [], "priors": []}
    retrieved.update(prompts.retrieved or {})
    return ServeResult(
        analysis=analysis,
        primitives=ps.to_dict()["primitives"],
        category=ps.category,
        retrieved=retrieved,
        raw_responses=rec.raw,
        errors=errors,
        calls=len(rec.raw),
        seconds=time.time() - started,
        prompt={"variant": cfg.variant, "components_hash": components_hash(prompts_components),
                "frozen_hash": frozen_hash(cfg.variant), "model": rec.model, "backend": rec.name,
                **({"known_camera": known[0]} if known else {})},
    )
