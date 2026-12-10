"""VLM as a judge of reconstruction quality.

Chamfer measures surface distance and nothing else: it cannot tell a bench whose
backrest was flattened into the seat from one that merely sits a little low, and
two runs of the same pipeline differ by more than most changes we want to test.
So a vision-language model is shown the input photos and the reconstruction --
pictures only, never the primitives JSON or anything the reconstruction model
wrote -- and asked how well the reconstruction captures the object.

Two modes:

* ``compare`` -- two reconstructions of the same object, A and B: which is
  better? Asked twice with the order swapped, because judges favour a position;
  a win counts only when both orders agree, otherwise it is a tie. Pairwise
  questions are what VLM judges answer most reliably (GPTEval3D, Wu et al.
  CVPR 2024, evaluates 3D generation the same way).
* ``rate`` -- one reconstruction against a fixed rubric: an overall score from 1
  to 10 and four 1-5 sub-scores.

Each reconstruction is drawn in its materials. When the photos are ShapeNet
renders with known cameras, it is drawn through each photo's own camera in turn,
turned by the yaw its silhouettes were fitted at; otherwise from its own
estimated photo viewpoint and three fixed views.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from PIL import Image as PILImage

from .imaging import (aligned_iou, choy_camera, choy_companion_views, contact_sheet, estimate_silhouette, load_image,
                      upscale_for_vision)
from .llm import Image as LLMImage
from .llm import ContentRefusal, LLMClient, LLMError, Turn, extract_json
from .render import Camera, render_views
from .superquadric import PrimitiveSet
from .textures import fit_camera, material_mesh, plain_mesh, render_materials

VIEWS = (("front-left", 35.0, 20.0), ("back-right", 215.0, 20.0), ("left side", 90.0, 8.0))
YAW_TIE_IOU = 0.03
SUBSCORES = ("shape_proportions", "parts", "placement_structure", "materials")

SYSTEM = """\
You judge 3D reconstructions of real objects. Each reconstruction is built from \
a small number of simple primitive shapes -- rounded boxes, cylinders, \
ellipsoids, tubes -- so it is blocky by design. Judge how well the primitives \
capture the object in the photos, not how realistic the rendering looks. You \
only see images. Reply with a single JSON object and nothing else.\
"""

_CRITERIA = """\
Judge in this order of importance:
1. Overall shape and proportions: the object's silhouette, its height, width and \
depth relative to each other, and each part's size relative to the others.
2. Parts: every major part of the object is there, and nothing is there that the \
object does not have.
3. Placement and structure: parts sit where they belong and attach to what holds \
them; the object would stand or hang the way the real one does.
4. Materials: each part drawn in a material the photos agree with. This matters \
least.
Ignore rendering quality, lighting and colour shades, and fine detail no \
primitive model could capture."""

COMPARE_PROMPT = """\
The first images are photographs of one real object. Then come two \
reconstructions of it, A and B, each drawn from its own guess of the photo's \
viewpoint and from three fixed views.

Which reconstruction better captures the photographed object?

""" + _CRITERIA + """

If neither is clearly better, answer "tie". Reply with JSON:
{"pairwise_winner": "A" or "B" or "tie", "margin": "slight" or "clear", \
"reason": "one sentence naming the deciding difference"}"""

RATE_PROMPT = """\
The first images are photographs of one real object. The last image is a \
reconstruction of it, drawn from its own guess of the photo's viewpoint and from \
three fixed views.

How well does the reconstruction capture the photographed object?

""" + _CRITERIA + """

Give "overall_score" from 1 to 10:
10 every major part present, proportions and placement right; unmistakably this object
7  clearly this object; small proportion or placement errors, or one minor part missing
4  recognisably this kind of object, but wrong in an important way: a major part \
missing or extra, proportions clearly off, parts floating or misplaced
1  not recognisable as this object
and each of these from 1 to 5: "shape_proportions", "parts", \
"placement_structure", "materials". Reply with JSON:
{"overall_score": n, "shape_proportions": n, "parts": n, "placement_structure": n, \
"materials": n, "main_problem": "one sentence, or 'none'"}"""


# -- rubric grading (the rubric of the supplementary material) -----------------------------------------

# 2: an open part (slats, mesh) drawn solid is charged under part_shape, once per
# part and nowhere else. Version 1 told the judge to ignore narrow slats, and the
# three judges we tried read that three ways.
RUBRIC_VERSION = 2
RUBRIC_WEIGHTS = {"proportions": 3, "placement": 3, "inventory": 2, "part_shape": 2,
                  "identity": 1, "structure": 1, "materials": 1}
ORIENTATIONS = ("yes", "no", "unsure")

GRADE_SYSTEM = """\
You grade 3D reconstructions of real objects. Each reconstruction is built from a \
small number of simple primitive shapes -- rounded boxes, cylinders, ellipsoids, \
tapered or bent blocks, tubes -- so it is blocky by design. Grade how well the \
primitives capture the object in the photos, not how realistic the rendering \
looks. You only see images. Reply with a single JSON object and nothing else.\
"""

_GRADE_HEAD_FIXED = """\
The first images are photographs of one real object. The last image is a
reconstruction of it in its materials: first from its own guess of the photo's
viewpoint, then from fixed views (front-left, back-right, left side). The
photo-viewpoint panel uses the reconstruction's own camera guess; if it is framed
differently from the photo, compare the object, not the framing. A part that is
right in one view and wrong in another counts as wrong."""

_GRADE_HEAD_MATCHED = """\
The first images are photographs of one real object. The last image is a
reconstruction of it in its materials, drawn through the camera of each
photograph in turn: the panel labelled "as photo k" matches photo k in height,
distance and lens. Only the turn around the object was fitted, to the photos'
outlines, so it can be a few degrees off; compare the object, not the framing. A
part that is right in one view and wrong in another counts as wrong."""

_GRADE_BODY = """\
Step 1. List the object's major parts, from the photos. A major part is one whose
absence would change what the object is or how it works: legs, seat, back, arms,
shade, pole, base, wheels, body, screen, stand, hull, mast, doors, drawers, top.

Step 2. Grade each criterion from 0 to 4. For each, FIRST write one or two
sentences of evidence naming the view and the part, THEN the score.

proportions -- height : width : depth, and the outline in every view.
  4 every ratio looks right (within about 10%)
  3 one ratio noticeably off (about 10-25%); outline otherwise right
  2 one ratio clearly wrong (over 25%), or two noticeably off
  1 several ratios clearly wrong; the outline is distorted
  0 proportions bear no relation to the object

placement -- each major part's size relative to the others, where it sits, what
it attaches to, left-right symmetry.
  4 every major part the right size, in the right place, attached where it should be
  3 one part noticeably too big, too small or out of place
  2 several parts mis-sized or misplaced, or one clearly wrong (a shade at the wrong
    end, legs bunched to one side)
  1 the layout is largely wrong
  0 the layout bears no relation to the object

inventory -- against your list from step 1.
  4 every major part present and nothing the object does not have
  3 one minor part missing, or one small extra part
  2 one major part missing or extra, or several minor ones
  1 several major parts missing or extra
  0 most major parts missing

part_shape -- each major part's own shape: straight or tapered, flat or curved or
bent, solid or hollow / open, round or square section, thick or thin. A part the
photos show as open -- slats, a mesh, a lattice, spokes, an open frame -- drawn as
one solid panel or block has the wrong shape, however thin its slats or bars;
count it once per part (a slatted seat and a slatted back drawn solid are two).
  4 every major part has the right shape
  3 one major part's shape is off (straight where it tapers, solid where it is open,
    flat where it curves)
  2 two or three major parts' shapes are off
  1 most parts have the wrong shape
  0 shapes bear no relation to the object

identity -- would someone recognise this exact object?
  4 unmistakably this object, its specific design included
  3 clearly this kind of object; its specific design only partly captured
  2 recognisably the category, but generic or with a misleading feature
  1 the category is guessable only with the photo beside it
  0 not recognisable

structure -- parts touch what holds them, supports reach the floor, it would stand
or hang the way the real object does.
  4 holds together and would stand or hang like the real object
  2 a visible gap, a support that misses the floor, or a doubtful balance
  0 would clearly fall apart or fall over
  (use 1 or 3 for in-between cases)

materials -- each part drawn in a material the photos agree with.
  4 every part plausible
  2 one clear contradiction (wood where the photo shows chrome)
  0 most parts contradict the photos
  (use 1 or 3 for in-between cases)

Also answer "orientation": does the reconstruction face the same way as the
object -- front and back, up and down? "yes", "no" or "unsure".

Rules:
- Do not reward detail or styling for its own sake. A plain part of the right size
  scores higher than an elaborate part of the wrong size.
- Ignore blockiness, rendering quality, lighting, exact colour shades, and details
  too small for a primitive model (screws, seams, piping). Individual slats or bars
  are not parts to count, but whether a part is open or solid is its shape.
- Charge an open part drawn solid under part_shape only: it is not a missing part
  under inventory, and a solid panel in the right material is still the right
  material.

Reply with JSON, evidence before score in every criterion:
{
  "major_parts": ["..."],
  "proportions": {"evidence": "...", "score": n},
  "placement":   {"evidence": "...", "score": n},
  "inventory":   {"evidence": "missing: ...; extra: ...", "score": n},
  "part_shape":  {"evidence": "...", "score": n},
  "identity":    {"evidence": "...", "score": n},
  "structure":   {"evidence": "...", "score": n},
  "materials":   {"evidence": "...", "score": n},
  "orientation": "yes" | "no" | "unsure"
}"""

GRADE_PROMPT = _GRADE_HEAD_FIXED + "\n\n" + _GRADE_BODY
GRADE_PROMPT_MATCHED = _GRADE_HEAD_MATCHED + "\n\n" + _GRADE_BODY


def overall_score(scores: dict[str, int]) -> float:
    """Weighted 0-100 from the 0-4 criterion scores, with the two caps."""
    total = sum(RUBRIC_WEIGHTS[k] * scores[k] for k in RUBRIC_WEIGHTS)
    out = 100.0 * total / (4 * sum(RUBRIC_WEIGHTS.values()))
    if scores["identity"] <= 1:
        out = min(out, 30.0)
    if scores["inventory"] <= 1:
        out = min(out, 50.0)
    return round(out, 1)


def _check_grade(payload: Any) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("reply is not a JSON object (truncated?)")
    out: dict[str, Any] = {"major_parts": [str(p) for p in (payload.get("major_parts") or [])]}
    scores = {}
    for k in RUBRIC_WEIGHTS:
        item = payload[k]
        s = int(round(float(item["score"])))
        if not 0 <= s <= 4:
            raise ValueError(f"{k} score {s} out of range")
        scores[k] = s
        out[k] = {"score": s, "evidence": str(item.get("evidence", ""))}
    o = str(payload.get("orientation", "unsure")).strip().lower()
    out["orientation"] = o if o in ORIENTATIONS else "unsure"
    out["overall"] = overall_score(scores)
    return out


def grade(photos: list[PILImage.Image], cand: tuple | None, client: LLMClient, sample: int = 1,
          sheet: PILImage.Image | None = None) -> dict:
    """One reconstruction graded on the rubric; ``overall`` is 0-100.

    ``cand`` is what :func:`run_candidate` returns; or pass a ready ``sheet``
    drawn through the photos' cameras (:func:`mesh_sheet`). ``sample`` > 1 marks
    a repeat. A caching proxy answers a byte-identical request from its cache, so a
    repeat must differ by at least that line to be a new sample at all."""
    matched = sheet is not None or (len(cand) > 2 and bool(cand[2]))
    prompt = (GRADE_PROMPT_MATCHED if matched else GRADE_PROMPT) + (
        f"\n\n(Independent grading pass {sample}.)" if sample > 1 else "")
    image = sheet if sheet is not None else candidate_sheet(*cand)
    turn = Turn("user", prompt, _photos(photos) + [LLMImage.from_pil(image, "reconstruction")])
    raw, err = [], ""
    for attempt in _attempts(turn):
        try:
            text = client.complete(GRADE_SYSTEM, [attempt], max_tokens=10000)
        except ContentRefusal as exc:
            return {"available": False, "raw": raw, "error": f"refused by the content filter: {str(exc)[:120]}"}
        raw.append(text)
        try:
            return {"available": True, **parse_reply(text, _check_grade), "raw": raw, "error": ""}
        except ValueError as exc:
            err = str(exc)
    return {"available": False, "raw": raw, "error": err}


def candidate_sheet(ps: PrimitiveSet, camera: dict | None, views: list[PhotoView] | None = None,
                    tile: int = 384) -> PILImage.Image:
    """The reconstruction in its materials: from ``views`` when given (see
    :func:`photo_views`), else photo viewpoint first, then VIEWS.

    Four 384 panels make a 1536-wide strip, under the long side past which the
    vision models downscale an image."""
    mesh = material_mesh(ps)
    if views:
        return contact_sheet([(v.label, render_materials(ps, _photo_camera(ps, mesh.verts, v, tile), mesh=mesh))
                              for v in views], tile=tile, cols=len(views))
    panels = []
    if camera:
        cam = Camera.from_spherical(float(camera.get("azimuth_deg", 35.0)), float(camera.get("elevation_deg", 15.0)),
                                    resolution=tile, orthographic=False, roll_deg=float(camera.get("roll_deg", 0.0)))
        panels.append(("photo viewpoint", render_materials(ps, cam, mesh=mesh)))
    for name, az, el in VIEWS:
        panels.append((name, render_materials(ps, fit_camera(ps, az, el, tile), mesh=mesh)))
    return contact_sheet(panels, tile=tile, cols=len(panels))


def mesh_sheet(verts: np.ndarray, faces: np.ndarray, views: list[PhotoView], tile: int = 384) -> PILImage.Image:
    """A triangle mesh (this renderer's frame, z up) through ``views``, in plain
    clay: what :func:`candidate_sheet` draws for a decomposition, for a method
    that delivers only a mesh."""
    mesh = plain_mesh(verts, faces)
    lo, hi = mesh.verts.min(0), mesh.verts.max(0)
    return contact_sheet([(v.label, render_materials(None, _framed_camera(lo, hi, mesh.verts, v, tile), mesh=mesh))
                          for v in views], tile=tile, cols=len(views))


def _photo_camera(ps: PrimitiveSet, verts: np.ndarray, v: PhotoView, tile: int, margin: float = 0.03) -> Camera:
    """The photo's camera around ``ps``, backed off only as far as it takes to keep
    every vertex in frame: a reconstruction that sticks out further than the real
    object would otherwise be cut off at the edge of a close-up photo's frame."""
    lo, hi = ps.bounds()
    return _framed_camera(lo, hi, verts, v, tile, margin)


def _framed_camera(lo: np.ndarray, hi: np.ndarray, verts: np.ndarray, v: PhotoView, tile: int,
                   margin: float = 0.03) -> Camera:
    diag, centre = float(np.linalg.norm(hi - lo)), tuple((lo + hi) / 2.0)
    dist = v.distance * diag
    for _ in range(20):
        cam = Camera.from_spherical(v.azimuth_deg, v.elevation_deg, distance=dist, fov_deg=v.fov_deg,
                                    resolution=tile, target=centre)
        xy, depth = cam.project(verts)
        if (depth > 0).all() and (xy >= margin * tile).all() and (xy <= (1 - margin) * tile).all():
            break
        dist *= 1.05
    return cam


def _photos(photos: list[PILImage.Image]) -> list[LLMImage]:
    return [LLMImage.from_pil(upscale_for_vision(p), f"photo {i + 1}") for i, p in enumerate(photos)]


def json_objects(text: str) -> list[Any]:
    """Every top-level JSON object in ``text``, in order. A judge sometimes sends
    a partial object, a note, and then the full one."""
    dec, out, i = json.JSONDecoder(), [], 0
    while (j := text.find("{", i)) >= 0:
        try:
            obj, i = dec.raw_decode(text, j)
            out.append(obj)
        except json.JSONDecodeError:
            i = j + 1
    return out


def parse_reply(text: str, check) -> dict:
    """The last JSON object in ``text`` that ``check`` accepts."""
    err: Exception = LLMError("no JSON object in the reply")
    candidates = json_objects(text)[::-1]
    try:
        candidates.append(extract_json(text))
    except LLMError as exc:
        err = exc
    for c in candidates:
        try:
            return check(c)
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            err = exc
    raise ValueError(str(err))


_RETRY_NOTE = "\n\n(Your previous reply could not be read. Reply with one valid JSON object only.)"


def _attempts(turn: Turn) -> list[Turn]:
    """The question, then its retry. The retry must not be byte-identical, or the
    a caching proxy answers it with the same unusable reply."""
    return [turn, replace(turn, text=turn.text + _RETRY_NOTE)]


def _ask(client: LLMClient, turn: Turn, check) -> tuple[dict | None, list[str], str]:
    """One question, retried once on an unusable reply. Transport errors propagate."""
    raw, err = [], ""
    for attempt in _attempts(turn):
        text = client.complete(SYSTEM, [attempt], max_tokens=4096)
        raw.append(text)
        try:
            return parse_reply(text, check), raw, ""
        except ValueError as exc:
            err = str(exc)
    return None, raw, err


def _check_compare(payload: Any) -> dict:
    w = str(payload["pairwise_winner"]).strip().strip('"').upper()
    if w not in ("A", "B", "TIE"):
        raise ValueError(f"winner {w!r}")
    margin = str(payload.get("margin", "slight")).lower()
    return {"winner": "tie" if w == "TIE" else w, "margin": "clear" if margin == "clear" else "slight",
            "reason": str(payload.get("reason", ""))}


def _check_rate(payload: Any) -> dict:
    out = {"overall_score": int(round(float(payload["overall_score"])))}
    if not 1 <= out["overall_score"] <= 10:
        raise ValueError("overall_score out of range")
    for k in SUBSCORES:
        out[k] = int(round(float(payload[k])))
        if not 1 <= out[k] <= 5:
            raise ValueError(f"{k} out of range")
    out["main_problem"] = str(payload.get("main_problem", ""))
    return out


@dataclass
class Comparison:
    verdict: str  # "A", "B" or "tie" after both orders
    consistent: bool  # both orders named the same winner (ties included)
    orders: list[dict] = field(default_factory=list)  # [A-first, B-first], each in A/B terms
    raw: list[str] = field(default_factory=list)
    error: str = ""

    def to_dict(self) -> dict:
        return {"verdict": self.verdict, "consistent": self.consistent, "orders": self.orders,
                "raw": self.raw, "error": self.error}


def combine(first: dict | None, second: dict | None) -> tuple[str, bool]:
    """Both orders' answers, each already in A/B terms, into one verdict."""
    if first is None or second is None:
        return "tie", False
    a, b = first["winner"], second["winner"]
    if a == b:
        return a, True
    if "tie" in (a, b):  # one order saw no difference; the other's call stands, weakly
        return (b if a == "tie" else a), False
    return "tie", False


def compare(photos: list[PILImage.Image], a: tuple[PrimitiveSet, dict | None],
            b: tuple[PrimitiveSet, dict | None], client: LLMClient) -> Comparison:
    sheets = {"A": candidate_sheet(*a), "B": candidate_sheet(*b)}
    answers, raw, errors = [], [], []
    for first, second in (("A", "B"), ("B", "A")):
        # Shown as A then B either way; on the swapped pass "A" is really B.
        turn = Turn("user", COMPARE_PROMPT, _photos(photos) + [
            LLMImage.from_pil(sheets[first], "reconstruction A"),
            LLMImage.from_pil(sheets[second], "reconstruction B")])
        ans, r, err = _ask(client, turn, _check_compare)
        raw += r
        if err:
            errors.append(err)
        if ans is not None and first == "B" and ans["winner"] != "tie":
            ans = {**ans, "winner": "A" if ans["winner"] == "B" else "B"}
        answers.append(ans)
    verdict, consistent = combine(*answers)
    return Comparison(verdict, consistent, answers, raw, "; ".join(errors))


def rate(photos: list[PILImage.Image], cand: tuple[PrimitiveSet, dict | None], client: LLMClient) -> dict:
    turn = Turn("user", RATE_PROMPT, _photos(photos) + [LLMImage.from_pil(candidate_sheet(*cand), "reconstruction")])
    ans, raw, err = _ask(client, turn, _check_rate)
    return {"available": ans is not None, **(ans or {}), "raw": raw, "error": err}


class PhotoView(NamedTuple):
    label: str
    azimuth_deg: float
    elevation_deg: float
    distance: float  # multiples of the bounding-box diagonal
    fov_deg: float


def _angle_gap(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def settle_yaw(ps: PrimitiveSet, photos: list[str | Path], pose: dict, guess: float | None) -> float:
    """The yaw to show the reconstruction at: ``best_pose``'s, unless a quarter or
    half turn of it explains the photos' outlines as well and lies nearer the
    reconstruction model's own camera guess.

    Outlines cannot tell front from back: a box, a car or a symmetric lamp
    matches as well turned half way round, and the pose search keeps whichever
    it tried first. The camera guess is coarse but was made looking at the photo
    itself, so it settles a tie; it never overrides a clear outline win (on the
    training runs a turn either ties within 0.016 IoU or loses by 0.045+)."""
    az, el = float(pose["azimuth_deg"]), float(pose["elevation_deg"])
    if guess is None or _angle_gap(az, guess) <= 45.0:
        return az
    views = [(estimate_silhouette(load_image(photos[0])), 0.0, 0.0)] + [
        (estimate_silhouette(load_image(p)), da, de) for p, da, de in choy_companion_views(photos[0], len(photos) - 1)]
    poses = {f"{k}|{i}": (az + k + da, el + de) for k in (0, 90, 180, 270) for i, (_, da, de) in enumerate(views)}
    rendered = render_views(ps, poses, resolution=200)
    iou = {k: float(np.mean([aligned_iou(m, rendered[f"{k}|{i}"].mask) for i, (m, _, _) in enumerate(views)]))
           for k in (0, 90, 180, 270)}
    ties = [k for k in iou if iou[k] >= iou[0] - YAW_TIE_IOU]
    return az + min(ties, key=lambda k: _angle_gap(az + k, guess))


def views_for(ps: PrimitiveSet, photos: list[str | Path], pose: dict | None, guess: float | None) -> list[PhotoView]:
    """A perspective camera per photo, placing ``ps`` as that photo shows the object.

    Elevation, distance and field of view are the photo's own camera. Azimuth
    is the one unknown, since the reconstruction's frame is its own: photo 1
    gets the yaw at which the reconstruction's outline best matched all the
    photos at once (``pose``, settled by :func:`settle_yaw`), and every other
    photo adds its camera's known azimuth offset from photo 1. Empty unless the
    photos are ShapeNet renders shipped with their cameras."""
    cams = [choy_camera(p) for p in photos]
    if not pose or not cams or any(c is None for c in cams):
        return []
    yaw = settle_yaw(ps, photos, pose, None if guess is None else float(guess))
    az0 = yaw - cams[0][0]
    return [PhotoView(f"as photo {i + 1}", (az0 + az + 180.0) % 360.0 - 180.0, el, dist, fov)
            for i, (az, el, dist, fov) in enumerate(cams)]


def known_views(photos: list[str | Path]) -> list[PhotoView]:
    """:func:`views_for` a reconstruction already in the photos' own frame (a method
    fed the ground-truth points), turned into this renderer's by
    :data:`~physdec.imaging.SHAPENET_TO_RENDER`: every camera exactly, no yaw to fit."""
    cams = [choy_camera(p) for p in photos]
    if not cams or any(c is None for c in cams):
        return []
    return [PhotoView(f"as photo {i + 1}", az, el, dist, fov) for i, (az, el, dist, fov) in enumerate(cams)]


def _guess(report: dict) -> float | None:
    g = ((report.get("analysis") or {}).get("camera") or {}).get("azimuth_deg")
    return None if g is None else float(g)


def photo_views(report: dict, photos: list[str | Path]) -> list[PhotoView]:
    """:func:`views_for` the delivered reconstruction of a finished run."""
    best = next((rd for rd in report["rounds"] if rd["index"] == report["best_round"]), None)
    return views_for(PrimitiveSet.from_dict(report["final"]), photos,
                     (best or {}).get("metrics", {}).get("best_pose"), _guess(report))


def run_candidate(report: dict, photos: list[str | Path] | None = None) -> tuple:
    """A finished run's delivered decomposition, its photo-camera estimate, and,
    given the photo paths, the views matching them (:func:`photo_views`)."""
    return (PrimitiveSet.from_dict(report["final"]), (report.get("analysis") or {}).get("camera"),
            photo_views(report, photos) if photos else [])


def round_candidate(run_dir: str | Path, report: dict, index: int, photos: list[str | Path]) -> tuple:
    """:func:`run_candidate` for round ``index`` of a finished run, delivered or not."""
    rd = next(r for r in report["rounds"] if r["index"] == index)
    ps = PrimitiveSet.from_dict(json.loads((Path(run_dir) / "rounds" / f"round_{index}.json").read_text()))
    return (ps, (report.get("analysis") or {}).get("camera"),
            views_for(ps, photos, (rd.get("metrics") or {}).get("best_pose"), _guess(report)))
