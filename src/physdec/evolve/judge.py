"""Image-only VLM judge for offline evaluation.

Chamfer and the drop test see geometry and stability; they cannot see that a
part the photo plainly has is missing, that a part exists in the reconstruction
and nowhere in the photo, that a chrome tube was drawn as wood, or that the
object faces backwards. A second model looking at pictures can.

It is shown pictures and nothing else: the original photos, the reconstruction
drawn in its materials, and the reconstruction drawn one colour per part with a
legend of colour NAMES. No JSON, no part names, no analysis, no text the
candidate produced -- so a candidate cannot argue its way past the judge, and
answers about parts come back as colours that the evaluator maps to names.

Every question starts as ``feedback_only``; a question is only ``scored`` after
calibration (M7) shows it is right about the teacher's own mistakes.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ..imaging import contact_sheet, upscale_for_vision
from ..llm import Image as LLMImage
from ..llm import LLMClient, LLMError, Turn, extract_json
from ..render import Camera, rasterize
from ..superquadric import PrimitiveSet
from ..textures import fit_camera, material_mesh, render_materials

QUESTIONS = ("orientation_consistent", "missing_parts", "extra_part_colors",
             "material_mismatch_colors", "on_ground")
CONFIG_PATH = Path(__file__).resolve().parents[3] / "data" / "evolve" / "judge_config.json"

# Names a model reads reliably, in an order that keeps neighbours distinct.
PALETTE: tuple[tuple[str, tuple[int, int, int]], ...] = (
    ("red", (220, 40, 40)), ("blue", (40, 90, 220)), ("green", (40, 170, 60)),
    ("orange", (245, 140, 20)), ("purple", (140, 60, 190)), ("yellow", (235, 210, 30)),
    ("cyan", (30, 200, 220)), ("magenta", (225, 50, 180)), ("brown", (140, 85, 40)),
    ("pink", (250, 160, 190)), ("lime", (160, 230, 50)), ("teal", (20, 130, 130)),
    ("navy", (25, 35, 110)), ("olive", (120, 120, 30)), ("maroon", (120, 20, 40)),
    ("gray", (130, 130, 130)),
)

SYSTEM = """\
You are a strict visual inspector comparing a 3D reconstruction with photographs \
of the real object. You only see images. Answer exactly the questions asked, \
from what is visible, and reply with a single JSON object and nothing else.\
"""

PROMPT = """\
The first images are photographs of one real object from several angles. Then \
come two sheets of the same 3D reconstruction of it: one drawn in the materials \
it was given, from the photo's viewpoint and from four standard views; and one \
with every part in a different flat colour, with a legend naming each colour.

Answer five questions about the reconstruction compared with the photographed \
object:

1. orientation_consistent: does the reconstruction face the same way as the \
real object -- front and back, left and right not swapped? true or false.
2. missing_parts: parts the real object clearly has that the reconstruction \
lacks, each described in a few words ("the fourth leg", "the lamp shade"). \
Empty list if none.
3. extra_part_colors: legend colours of reconstructed parts that correspond to \
nothing on the real object. Empty list if none.
4. material_mismatch_colors: legend colours of parts whose material, as drawn \
in the material sheet, clearly contradicts the photos (drawn as wood where the \
photo shows chrome, as fabric where it shows glass). Ignore shade and exact \
colour; report only clear contradictions. Empty list if none.
5. on_ground: does the reconstruction rest on a floor the way the real object \
does -- every part that should carry it touching one flat ground plane? true \
or false. If the real object does not stand on a floor at all, answer true.

Use only colour names from the legend. Reply with JSON:
{
  "orientation_consistent": true,
  "missing_parts": [],
  "extra_part_colors": [],
  "material_mismatch_colors": [],
  "on_ground": true
}\
"""


@dataclass
class JudgeResult:
    available: bool
    answers: dict | None = None
    problems: dict[str, bool] = field(default_factory=dict)  # True = the judge found a problem
    color_to_part: dict[str, str] = field(default_factory=dict)
    raw: list[str] = field(default_factory=list)
    error: str = ""

    def to_dict(self) -> dict:
        return {"available": self.available, "answers": self.answers,
                "problems": self.problems, "color_to_part": self.color_to_part,
                "raw": self.raw, "error": self.error}

    def problem_parts(self) -> dict[str, list[str]]:
        """Colour answers mapped back to part names, for the evaluator's feedback."""
        out = {}
        for q in ("extra_part_colors", "material_mismatch_colors"):
            colours = (self.answers or {}).get(q) or []
            out[q] = [self.color_to_part.get(str(c).strip().lower(), f"<{c}>") for c in colours]
        return out


def load_config(path: Path = CONFIG_PATH) -> dict[str, str]:
    """Per-question status. Missing file or question means ``feedback_only``."""
    status = {q: "feedback_only" for q in QUESTIONS}
    if path.exists():
        status.update(json.loads(path.read_text()).get("questions", {}))
    return status


def _part_colours(n: int) -> list[tuple[str, tuple[int, int, int]]]:
    if n <= len(PALETTE):
        return list(PALETTE[:n])
    # More parts than names: reuse names with a suffix rather than inventing
    # colours a model cannot name.
    return [(f"{PALETTE[i % len(PALETTE)][0]}{'' if i < len(PALETTE) else i // len(PALETTE) + 1}",
             PALETTE[i % len(PALETTE)][1]) for i in range(n)]


def judge_images(ps: PrimitiveSet, camera: dict | None = None,
                 tile: int = 260) -> tuple[Image.Image, Image.Image, dict[str, str]]:
    """The two sheets the judge sees, and the colour -> part-name key it never sees."""
    views = (("front", 0.0, 8.0), ("left", 90.0, 8.0), ("top", 0.0, 82.0),
             ("three-quarter", 35.0, 18.0))
    mesh = material_mesh(ps)
    panels = []
    if camera is not None:
        cam = Camera.from_spherical(camera.get("azimuth_deg", 35.0),
                                    camera.get("elevation_deg", 15.0), resolution=tile,
                                    orthographic=False, roll_deg=camera.get("roll_deg", 0.0))
        panels.append(("photo viewpoint", render_materials(ps, cam, mesh=mesh)))
    for name, az, el in views:
        panels.append((name, render_materials(ps, fit_camera(ps, az, el, tile), mesh=mesh)))
    material = contact_sheet(panels, tile=tile, cols=len(panels))

    colours = _part_colours(len(ps))
    rgb = np.array([c for _, c in colours], dtype=float) / 255.0 if colours else np.zeros((1, 3))
    verts, faces, fprim = ps.mesh(20, 40)
    flat = [(name, rasterize(verts, faces, fprim, fit_camera(ps, az, el, tile), rgb).to_pil())
            for name, az, el in views]
    sheet = contact_sheet(flat, tile=tile, cols=len(flat))
    per_row = 6
    rows = (len(colours) + per_row - 1) // per_row
    legend = Image.new("RGB", (sheet.width, 24 * rows + 12), "white")
    d = ImageDraw.Draw(legend)
    for i, (name, c) in enumerate(colours):
        r, k = divmod(i, per_row)
        x, y = 10 + k * (sheet.width // per_row), 6 + r * 24
        d.rectangle([x, y, x + 16, y + 16], fill=c, outline=(80, 80, 80))
        d.text((x + 22, y + 3), name, fill=(20, 20, 20))
    coloured = Image.new("RGB", (sheet.width, sheet.height + legend.height), "white")
    coloured.paste(sheet, (0, 0))
    coloured.paste(legend, (0, sheet.height))
    key = {name: (p.name or f"part{i}") for i, ((name, _), p) in enumerate(zip(colours, ps.primitives))}
    return material, coloured, key


def _parse(payload) -> dict:
    if not isinstance(payload, dict):
        raise LLMError("judge reply is not a JSON object")
    missing = [q for q in QUESTIONS if q not in payload]
    if missing:
        raise LLMError(f"judge reply lacks {missing}")
    out = {}
    for q in ("orientation_consistent", "on_ground"):
        v = payload[q]
        if isinstance(v, str):
            v = {"true": True, "false": False}.get(v.strip().lower(), v)
        if not isinstance(v, bool):
            raise LLMError(f"{q} is not a boolean: {v!r}")
        out[q] = v
    for q in ("missing_parts", "extra_part_colors", "material_mismatch_colors"):
        v = payload[q]
        if not isinstance(v, list):
            raise LLMError(f"{q} is not a list: {v!r}")
        out[q] = [str(x) for x in v]
    return out


def build_turn(photos: list[Image.Image], material: Image.Image, coloured: Image.Image) -> Turn:
    images = [LLMImage.from_pil(upscale_for_vision(p), f"photo {i + 1}")
              for i, p in enumerate(photos)]
    images += [LLMImage.from_pil(material, "reconstruction, in its materials"),
               LLMImage.from_pil(coloured, "reconstruction, one colour per part, with legend")]
    return Turn("user", PROMPT, images)


def judge(ps: PrimitiveSet, photos: list[Image.Image], client: LLMClient,
          camera: dict | None = None) -> JudgeResult:
    """Ask the five questions. A reply that will not parse is retried once and
    then reported unavailable; a transport failure is raised, never scored."""
    material, coloured, key = judge_images(ps, camera)
    turn = build_turn(photos, material, coloured)
    raw: list[str] = []
    for _ in range(2):
        text = client.complete(SYSTEM, [turn])  # transport errors propagate
        raw.append(text)
        try:
            answers = _parse(extract_json(text))
        except LLMError as exc:
            last = str(exc)
            continue
        problems = {
            "orientation_consistent": not answers["orientation_consistent"],
            "missing_parts": bool(answers["missing_parts"]),
            "extra_part_colors": bool(answers["extra_part_colors"]),
            "material_mismatch_colors": bool(answers["material_mismatch_colors"]),
            "on_ground": not answers["on_ground"],
        }
        return JudgeResult(True, answers, problems, key, raw)
    return JudgeResult(False, None, {}, key, raw, error=last)
