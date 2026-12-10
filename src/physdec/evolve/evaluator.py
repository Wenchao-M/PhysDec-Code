"""Offline evaluator: evaluate_serving -> EvalResult.

Serves one object (two calls), then scores what came back with everything the
serving path is not allowed to see: the true surface, the drop test, the
reference labels, and optionally the image-only judge.

GT tier::

    score = -CD/4 - 0.15 max(0, overlap - 0.05) - 0.004 n - 0.05 max(0, pieces - pieces_ref)
            - w_fall fallen - w_gap short - w_j judge  [+ w_r (rubric - 75)/100, round 2]

``pieces_ref`` is how many separate things the real object is (a monitor and
two loose speakers is 3; almost everything is 1), so only pieces beyond it
count as floating -- the spec's ``pieces - 1``, generalised.

``fallen`` and ``short`` count only when the *reference* support is
free_standing -- never the model's own support, which a candidate could game.
Silhouette IoU is reported (objective "image", feedback) but not scored: with
Chamfer in the score, scoring IoU too would let the optimiser trade one for the
other. A reply that will not parse scores -2.0; an API that will not answer
raises, so a 502 is never mistaken for a worse candidate.
"""

from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import KDTree

from ..agent import _clean_camera
from ..benchmark_metrics import physical_metrics
from ..chamfer import _bidirectional, _canonical, load_gt, sample_primitives_labelled
from ..chamfer import feedback as chamfer_feedback
from ..imaging import best_pose_iou_multi, choy_companion_views, estimate_silhouette, load_image
from ..llm import LLMClient, LLMError, TransportError
from ..materials import canonical, canonical_form
from ..physics import CONTACT_TOL, GROUND_TOL, contact_components, ground_clearance, simulate
from ..superquadric import PrimitiveSet, overlap_ratio
from . import config as C
from . import guard
from .judge import JudgeResult, judge, load_config
from .library.priors import role_of
from .serve import Library, ServeConfig, serve
from .splits import LABELS_PATH, ROOT

# Judge questions that may count in each tier, once calibration marks them scored.
GT_TIER_JUDGE = ("missing_parts", "extra_part_colors", "material_mismatch_colors")
IMAGE_TIER_JUDGE = ("orientation_consistent", "missing_parts", "extra_part_colors",
                    "material_mismatch_colors", "on_ground")
# Categories whose canonical front is ShapeNet's +X: chairs and sofas checked on
# backrests, benches, displays and cars on the teacher results that
# could be judged (the reference labels of the teacher runs).
VERIFIED_FRONT = ("chair", "sofa", "bench", "display", "car")
# ONet ground truth is Y-up. An alignment that tips our +Z further than this from
# it has traded axes (a bench's seat for its back), so its +X says nothing.
FRONT_MAX_TILT_DEG = 30.0
# The turned-around pose, refitted, must cost this much more than the aligned one
# before facing is judged; below it the shape fits about as well either way.
FRONT_MIN_MARGIN = 1.15
STRUCTURE_SECTIONS = ("Structure", "Grounding", "Drop test", "Review structure")
CONSTRUCTION_SECTIONS = ("Geometry", "Silhouette", "Judge")
# The rubric criterion that belongs with the structure component; the rest go with construction.
REVIEW_STRUCTURE = ("structure",)


@dataclass
class EvalResult:
    score: float  # GEPA sums it over a minibatch and averages it over val
    objectives: dict[str, float]  # geometry / image / structure / semantics
    feedback: dict[str, str]  # {"analyse": ..., "propose": ...}
    trace: dict = field(default_factory=dict)


@dataclass
class JudgeConfig:
    """``kind="questions"``: the five fixed questions (M5), scored per ``status``.
    ``kind="rubric"``: the VLM rubric (``physdec.vlm_eval.grade``): feedback, the
    "semantics" objective, and ``weight * (total - RUBRIC_CENTER) / 100`` in the
    score (round 2: ``W_RUBRIC``; 0 keeps it out)."""

    client: LLMClient
    status: dict[str, str] = field(default_factory=load_config)
    kind: str = "questions"
    samples: int = 1  # rubric only: graded this many times, the total averaged
    weight: float = 0.0  # rubric only


# -- references -----------------------------------------------------------------


def load_references(path: Path = LABELS_PATH) -> dict[str, dict]:
    """labels.csv by obj_id, with parts_ref / materials_ref parsed from JSON."""
    out = {}
    with Path(path).open() as fh:
        for r in csv.DictReader(fh):
            row = dict(r)
            for k in ("parts_ref", "materials_ref"):
                row[k] = json.loads(r[k]) if r.get(k) else {}
            row["pieces_ref"] = int(r.get("pieces_ref") or 1)
            out[r["obj_id"]] = row
    return out


# -- scoring pieces -------------------------------------------------------------


def material_audit(ps: PrimitiveSet, materials_ref: dict[str, str]) -> tuple[PrimitiveSet, list[dict], float | None]:
    """Parts whose role has a reference material, with the candidate's material
    swapped for the reference one where they differ.

    Returns the audited set, the swaps made, and the agreement rate over the
    parts that could be compared (None when nothing could be).
    """
    swaps, compared, agree = [], 0, 0
    prims = []
    for p in ps.primitives:
        ref = materials_ref.get(role_of(p.name))
        if not ref:
            prims.append(p)
            continue
        mat, _, form = str(ref).partition("/")
        mat, form = canonical(mat), canonical_form(form) if form else None
        compared += 1
        if p.material == mat and (form is None or p.form == form):
            agree += 1
            prims.append(p)
        else:
            swaps.append({"part": p.name, "role": role_of(p.name),
                          "was": f"{p.material}/{p.form}", "reference": f"{mat}/{form}"})
            prims.append(replace(p, material=mat, form=form))
    return replace(ps, primitives=prims), swaps, (agree / compared if compared else None)


def _closest_contacts(ps: PrimitiveSet, labels: np.ndarray, diag: float) -> list[tuple[str, str, float]]:
    """For each piece apart from the largest: its nearest part to the largest piece."""
    if len(labels) == 0:
        return []
    meshes = [p.mesh(20, 40)[0] for p in ps.primitives]
    main = int(np.argmax(np.bincount(labels)))
    main_idx = [j for j in range(len(labels)) if labels[j] == main]
    trees = {j: KDTree(meshes[j]) for j in main_idx}
    out = []
    for c in sorted(set(labels.tolist()) - {main}):
        best = min(((float(trees[j].query(meshes[i])[0].min()) / diag, i, j)
                    for i in range(len(labels)) if labels[i] == c for j in main_idx))
        out.append((ps.primitives[best[1]].name, ps.primitives[best[2]].name, best[0]))
    return out


def _siblings_on_floor(ps: PrimitiveSet, name: str, clearances: dict[str, float]) -> int:
    """Parts of the same cross-section as ``name`` that reach the floor."""
    def key(p):
        return np.sort(np.abs(np.asarray(p.size, dtype=float)))[:2]

    target = next((p for p in ps.primitives if p.name == name), None)
    if target is None:
        return 0
    k = key(target)
    n = 0
    for q in ps.primitives:
        if q is target or clearances.get(q.name, 1.0) > GROUND_TOL:
            continue
        kq = key(q)
        if float(np.abs(k - kq).max() / max(np.maximum(k, kq).max(), 1e-9)) <= 0.25:
            n += 1
    return n


def _refit_cost(pn: np.ndarray, gn: np.ndarray, gt_tree: KDTree, R: np.ndarray, s: float) -> float:
    """The ICP and scale search of ``chamfer.align_similarity``, from a given start."""
    def cost(R: np.ndarray, s: float) -> float:
        q = (pn @ R.T) * s
        return _bidirectional(q, KDTree(q), gn, gt_tree)

    c = cost(R, s)
    for _ in range(30):
        target = gn[gt_tree.query((pn @ R.T) * s)[1]] / s
        u, _, vt = np.linalg.svd((pn - pn.mean(0)).T @ (target - target.mean(0)))
        d = np.sign(np.linalg.det(vt.T @ u.T))
        R_new = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
        c_new = cost(R_new, s)
        if c_new >= c - 1e-9:
            break
        R, c = R_new, c_new
    span = 0.35
    for _ in range(6):
        cand = s * np.exp(np.linspace(-span, span, 9))
        s = float(cand[int(np.argmin([cost(R, float(x)) for x in cand]))])
        span /= 3.0
    return cost(R, s)


def facing(pred: np.ndarray, gt: np.ndarray, xform: np.ndarray) -> dict[str, Any]:
    """Which way the aligned candidate faces, and how far that can be trusted.

    ``xform`` maps ``pred`` (our frame) onto ``gt`` (ONet, Y-up). ``flipped``: our
    +X landed on the back half of ShapeNet's +X. ``tilt_deg``: how far our +Z
    ended up from the ground truth's up. ``margin``: cost of the best fit with the
    candidate turned 180 degrees about its own Z, over the cost as aligned.
    """
    xform = np.asarray(xform)
    scale = float(np.linalg.norm(xform[:3, 0]))
    R = xform[:3, :3] / scale
    pn, p_s, _ = _canonical(pred)
    gn, g_s, _ = _canonical(gt)
    tree = KDTree(gn)
    s = scale * p_s / g_s
    here = _refit_cost(pn, gn, tree, R, s)
    turned = _refit_cost(pn, gn, tree, R @ np.diag([-1.0, -1.0, 1.0]), s)
    return {"flipped": bool(R[0, 0] < 0),
            "tilt_deg": round(float(np.degrees(np.arccos(np.clip(R[1, 2], -1.0, 1.0)))), 1),
            "margin": round(turned / here, 3) if here > 0 else float("inf")}


def facing_verdict(face: dict[str, Any], category: str | None = None) -> tuple[bool | None, str]:
    """(flipped, why) -- flipped is None wherever facing cannot be judged.

    ``category=None`` skips the verified-front check (for measuring categories)."""
    if category is not None and category not in VERIFIED_FRONT:
        return None, "front not verified for this category"
    if face["tilt_deg"] > FRONT_MAX_TILT_DEG:
        return None, "alignment tipped the object over"
    if face["margin"] < FRONT_MIN_MARGIN:
        return None, "fits about as well turned around"
    return face["flipped"], ""


def silhouette_views(images: list[Path]) -> list[tuple[np.ndarray, float, float]]:
    offsets = {Path(p).resolve(): (d_az, d_el)
               for p, d_az, d_el in choy_companion_views(images[0], limit=10**6)}
    views = []
    for i, p in enumerate(images):
        mask = estimate_silhouette(load_image(p))
        if i == 0:
            views.append((mask, 0.0, 0.0))
        elif Path(p).resolve() in offsets:
            views.append((mask, *offsets[Path(p).resolve()]))
    return views


# -- the score ------------------------------------------------------------------


def score_decomposition(
    ps: PrimitiveSet,
    obj: dict,
    ref: dict,
    analysis: dict | None = None,
    tier: str = "gt",
    judge_cfg: JudgeConfig | None = None,
) -> tuple[float, dict[str, float], dict[str, str], dict[str, Any]]:
    """Score one decomposition. Returns (score, objectives, feedback, metrics)."""
    analysis = analysis or {}
    images = [ROOT / v for v in obj["views"]]
    support_ref = ref.get("support", "")
    free = support_ref == "free_standing"
    m: dict[str, Any] = {"support_ref": support_ref, "support_model": analysis.get("support", "")}

    # geometry: the benchmark protocol (4096 points, 600 rotations, x100)
    gt = load_gt(ROOT / obj["npz"])
    geo, xform = chamfer_feedback(ps, gt, coarse=600, return_xform=True)
    m.update(chamfer=geo["chamfer_l1"], completeness=geo["completeness"], accuracy=geo["accuracy"],
             worst_parts=[w["name"] for w in geo["worst_placed_parts"]],
             uncovered=geo["uncovered_surface"])
    if obj.get("category", "") in VERIFIED_FRONT:
        m["facing"] = facing(sample_primitives_labelled(ps)[0], gt, xform)
        m["flipped"], m["facing_note"] = facing_verdict(m["facing"], obj["category"])
    else:
        m["flipped"], m["facing_note"] = None, "front not verified for this category"

    # structure
    m["overlap"], m["n"] = overlap_ratio(ps), ps.n_written
    labels, widest, diag = contact_components(ps)
    m["pieces"] = int(labels.max()) + 1 if len(labels) else 1
    m["pieces_ref"] = int(ref.get("pieces_ref") or 1)
    m["excess_pieces"] = max(0, m["pieces"] - m["pieces_ref"])
    m["widest_gap"] = widest
    m["contacts"] = _closest_contacts(ps, labels, diag) if m["excess_pieces"] else []
    clearances, uneven = ground_clearance(ps)
    m["short_parts"] = [(n, c, _siblings_on_floor(ps, n, clearances)) for n, c in uneven] if free else []
    m["short"] = len(m["short_parts"])

    # the drop test, with reference materials where the candidate's disagree
    audited, swaps, agreement = material_audit(ps, ref.get("materials_ref") or {})
    tested = audited if swaps else ps
    result = simulate(tested, expect_standing=True)
    pm = physical_metrics(tested, result)
    m.update(material_swaps=swaps, material_agreement=agreement,
             tilt=pm["max_tilt_deg"], movement=pm["movement_fraction"],
             fallen_raw=bool(pm["major_topple"]))
    m["fallen"] = int(free and m["fallen_raw"])
    movers = sorted((p for p in result.parts if p.moved), key=lambda p: -p.drop)
    m["most_moved"] = movers[0].name if movers else ""

    # silhouette, reported only
    views = silhouette_views(images)
    iou, az, el, per_view = best_pose_iou_multi(views, ps)
    m["iou"], m["iou_per_view"] = float(iou), [float(v) for v in per_view]
    m["best_pose"] = {"azimuth_deg": float(az), "elevation_deg": float(el)}

    # judge
    jr: JudgeResult | None = None
    m["judge"] = 0
    review = None
    if judge_cfg is not None and judge_cfg.kind == "rubric":
        review = rubric_review(ps, images, {"azimuth_deg": az, "elevation_deg": el},
                               _clean_camera(analysis.get("camera")), judge_cfg.client, judge_cfg.samples)
        m["review"] = review
    elif judge_cfg is not None:
        photos = [load_image(p) for p in images]
        jr = judge(ps, photos, judge_cfg.client, _clean_camera(analysis.get("camera")))
        allowed = GT_TIER_JUDGE if tier == "gt" else IMAGE_TIER_JUDGE
        scored = [q for q in allowed if tier != "gt" or judge_cfg.status.get(q) == "scored"]
        m["judge_scored_questions"] = scored
        m["judge"] = sum(jr.problems.get(q, False) for q in scored) if jr.available else 0
        m["judge_result"] = jr.to_dict()

    quality = -m["chamfer"] / C.CHAMFER_SCALE if tier == "gt" else m["iou"]
    score = (quality
             - C.W_OVERLAP * max(0.0, m["overlap"] - C.OVERLAP_FREE)
             - C.W_COUNT * m["n"]
             - C.W_SPLIT * m["excess_pieces"]
             - C.W_FALL * m["fallen"]
             - C.W_GAP * m["short"]
             - C.W_JUDGE * m["judge"])
    semantics = float(-m["judge"])
    if review is not None:
        semantics = review["overall"] / 100.0 if review.get("available") else 0.0
        m["rubric_term"] = (judge_cfg.weight * (review["overall"] - C.RUBRIC_CENTER) / 100.0
                            if review.get("available") else 0.0)
        score += m["rubric_term"]
    objectives = {"geometry": -m["chamfer"] / C.CHAMFER_SCALE, "image": m["iou"],
                  "structure": float(-m["excess_pieces"] - m["fallen"] - m["short"]),
                  "semantics": semantics}
    sections = feedback_sections(m, jr, judge_cfg)
    sections.update(review_sections(review, scored=bool(judge_cfg and judge_cfg.weight)))
    feedback = {"analyse": analyse_feedback(m, analysis, ref),
                "propose": "\n".join(sections[s] for s in (*STRUCTURE_SECTIONS, *CONSTRUCTION_SECTIONS)
                                     if sections.get(s))}
    m["feedback_sections"] = sections
    return float(score), objectives, feedback, m


def rubric_review(ps: PrimitiveSet, images: list[Path], pose: dict, camera: dict | None,
                  client: LLMClient, samples: int = 1) -> dict:
    """The rubric grade of ``ps``, drawn through each photo's camera at the
    silhouette-fitted ``pose``: the first usable sample's criteria and evidence,
    and the mean total over ``samples``. API failures propagate."""
    from .. import vlm_eval

    views = vlm_eval.views_for(ps, images, pose, (camera or {}).get("azimuth_deg"))
    photos = [load_image(p) for p in images]
    grades = [vlm_eval.grade(photos, (ps, camera, views), client, sample=k) for k in range(1, samples + 1)]
    good = [g for g in grades if g.get("available")]
    out = {"available": bool(good), "error": "" if good else grades[-1].get("error", "")}
    if good:
        out.update({k: good[0][k] for k in ("major_parts", *vlm_eval.RUBRIC_WEIGHTS)})
        out["samples"] = [g["overall"] for g in good]
        out["overall"] = float(np.mean(out["samples"]))
    return out


def review_sections(review: dict | None, scored: bool = False) -> dict[str, str]:
    """The rubric as feedback: every criterion below full marks, with the judge's evidence."""
    from ..vlm_eval import RUBRIC_WEIGHTS

    if review is None:
        return {}
    if not review.get("available"):
        return {"Judge": "[VLM review] Unavailable this time."}

    def lines(keys):
        return [f"{k} {review[k]['score']}/4: {review[k]['evidence']}" for k in keys if review[k]["score"] < 4]

    tag = "[VLM review, counts toward the score]" if scored else "[VLM review, not scored]"
    rest = lines([k for k in RUBRIC_WEIGHTS if k not in REVIEW_STRUCTURE])
    out = {"Judge": f"{tag} {review['overall']:.0f}/100 from a model comparing the photos "
                    "with renders of this result from the same cameras. " + (" ".join(rest) or "No problems seen.")}
    structure = lines(REVIEW_STRUCTURE)
    if structure:
        out["Review structure"] = f"{tag} " + " ".join(structure)
    return out


# -- feedback text --------------------------------------------------------------


def feedback_sections(m: dict, jr: JudgeResult | None, judge_cfg: JudgeConfig | None) -> dict[str, str]:
    s = {}
    ref_n = m.get("pieces_ref", 1)
    if not m["excess_pieces"]:
        s["Structure"] = ("[Structure] One piece." if m["pieces"] == 1 else
                          f"[Structure] {m['pieces']} pieces; the real object is {ref_n} separate "
                          "things, so none is floating.")
    else:
        joins = "; ".join(f"{a} is {g:.3f} from {b} (joined below {CONTACT_TOL:.3f})"
                          for a, b, g in m["contacts"])
        should = "should be 1" if ref_n == 1 else f"the real object is {ref_n} separate things"
        s["Structure"] = f"[Structure] {m['pieces']} pieces ({should}). {joins}."

    if m["support_ref"] != "free_standing":
        s["Grounding"] = f"[Grounding] Not checked: reference support is {m['support_ref'] or 'unknown'}."
        s["Drop test"] = (f"[Drop test] Reference support = {m['support_ref'] or 'unknown'}; "
                          "not drop-tested.")
    else:
        if m["short_parts"]:
            s["Grounding"] = "[Grounding] " + " ".join(
                f"{n} is {c:.3f} off the floor while {k} part{'s' if k != 1 else ''} of the same "
                "cross-section reach it." for n, c, k in m["short_parts"])
        else:
            s["Grounding"] = "[Grounding] Every part meant to reach the floor does."
        verdict = (f"falls: tilted {m['tilt']:.0f} deg, moved {m['movement']:.2f} of the diagonal; "
                   f"the part that moved most: {m['most_moved'] or '-'}." if m["fallen"]
                   else f"stands (tilt {m['tilt']:.1f} deg).")
        s["Drop test"] = f"[Drop test] Reference support = free_standing; {verdict}"
        if m["material_swaps"]:
            s["Drop test"] += " Tested with the reference materials for: " + ", ".join(
                f"{w['part']} ({w['reference']} instead of {w['was']})" for w in m["material_swaps"]) + "."

    dominant = ("mostly surface placed where the object has none" if m["accuracy"] > m["completeness"]
                else "mostly true surface left uncovered")
    geo = (f"[Geometry] Chamfer {m['chamfer']:.2f} (completeness {m['completeness']:.2f} / "
           f"accuracy {m['accuracy']:.2f}), {dominant}.")
    if m["worst_parts"]:
        geo += f" Worst parts: {', '.join(m['worst_parts'][:2])}."
    unc = m.get("uncovered") or {}
    if unc.get("toward"):
        geo += f" Missing surface lies toward {unc['toward']}, nearest part {unc.get('nearest_part') or '-'}."
    s["Geometry"] = geo

    if m["iou_per_view"]:
        worst = int(np.argmin(m["iou_per_view"]))
        s["Silhouette"] = (f"[Silhouette] Best-pose IoU {m['iou']:.2f}; view {worst + 1} is the lowest "
                           f"({m['iou_per_view'][worst]:.2f}).")

    if jr is not None:
        if not jr.available:
            s["Judge"] = "[Judge] Unavailable this time."
        else:
            a, parts = jr.answers, jr.problem_parts()
            status = judge_cfg.status if judge_cfg else {}

            def tag(q):
                return "" if status.get(q) == "scored" else " (not scored)"

            bits = ["orientation consistent." if a["orientation_consistent"]
                    else f"orientation looks swapped{tag('orientation_consistent')}."]
            if a["missing_parts"]:
                bits.append(f"missing{tag('missing_parts')}: {', '.join(a['missing_parts'])}.")
            if parts["extra_part_colors"]:
                bits.append(f"extra{tag('extra_part_colors')}: " + ", ".join(
                    f"{n} ({c})" for n, c in zip(parts["extra_part_colors"], a["extra_part_colors"])) + ".")
            if parts["material_mismatch_colors"]:
                bits.append(f"material mismatch{tag('material_mismatch_colors')}: " + ", ".join(
                    f"{n} ({c})" for n, c in zip(parts["material_mismatch_colors"],
                                                 a["material_mismatch_colors"])) + ".")
            if not a["on_ground"]:
                bits.append(f"does not rest on the floor like the real object{tag('on_ground')}.")
            s["Judge"] = "[Judge] " + " ".join(bits)
    return s


def analyse_feedback(m: dict, analysis: dict, ref: dict) -> str:
    """Only what the analyse step owns: support, facing, the part inventory."""
    lines = []
    said, truth = m["support_model"], m["support_ref"]
    if truth:
        lines.append(f"[Support] Matches the reference ({truth})." if said == truth
                     else f"[Support] You said {said or 'nothing'}; the reference is {truth}.")
    if m["flipped"] is not None:
        lines.append("[Facing] Front and back are swapped relative to the real object."
                     if m["flipped"] else "[Facing] Faces the right way.")
    parts_ref = ref.get("parts_ref") or {}
    if parts_ref:
        listed: dict[str, int] = {}
        for p in analysis.get("parts", []) or []:
            if isinstance(p, dict):
                r = role_of(p.get("name", ""))
                listed[r] = listed.get(r, 0) + int(p.get("count", 1) or 1)
        short = [f"{n} {role}" for role, n in parts_ref.items() if listed.get(role, 0) < int(n)]
        lines.append("[Parts] The reference has " + ", ".join(short) + "; you listed fewer."
                     if short else "[Parts] Nothing missing from the inventory.")
    return "\n".join(lines)


# -- the entry point ------------------------------------------------------------


def _serve_with_retries(images, components, library, cfg, client, sleep=time.sleep):
    for attempt in range(C.INFRA_RETRIES + 1):
        try:
            return serve(images, components, library, cfg, client=client)
        except TransportError:
            if attempt == C.INFRA_RETRIES:
                raise
            sleep(5.0 * 2 ** attempt)


def evaluate_serving(
    obj: dict,
    components: dict[str, str],
    library: Library | None,
    tier: str = "gt",
    judge_cfg: JudgeConfig | None = None,
    *,
    variant: str = "serving",
    serve_cfg: ServeConfig | None = None,
    client: LLMClient | None = None,
    references: dict[str, dict] | None = None,
    sleep=time.sleep,
) -> EvalResult:
    """Serve ``obj`` with ``components`` (and ``library``), then score it."""
    guard.assert_not_test([obj["obj_id"], obj["npz"], *obj["views"]])
    started = time.time()
    refs = references if references is not None else load_references()
    ref = refs.get(obj["obj_id"], {})
    cfg = serve_cfg or ServeConfig(variant=variant)
    images = [ROOT / v for v in obj["views"]]
    try:
        res = _serve_with_retries(images, components, library, cfg, client, sleep)
    except TransportError:
        raise
    except LLMError as exc:
        worst = float(C.PARSE_FAILURE_SCORE)
        return EvalResult(worst, {k: worst for k in ("geometry", "image", "structure", "semantics")},
                          {"analyse": "", "propose": f"[Output] The reply could not be used: {exc}"},
                          {"error": str(exc), "obj_id": obj["obj_id"]})
    ps = PrimitiveSet.from_dict({"category": res.category, "primitives": res.primitives})
    score, objectives, feedback, metrics = score_decomposition(
        ps, obj, ref, res.analysis, tier, judge_cfg)
    trace = {"obj_id": obj["obj_id"], "category": obj.get("category"), "analysis": res.analysis,
             "primitives": res.primitives, "retrieved": res.retrieved,
             "metrics": {k: v for k, v in metrics.items() if k != "judge_result"},
             "judge": metrics.get("judge_result"), "errors": res.errors, "calls": res.calls,
             "serve_seconds": round(res.seconds, 2), "eval_seconds": round(time.time() - started, 2),
             "prompt": res.prompt}
    if library is not None and hasattr(library, "record"):
        library.record(res.retrieved, score)
    return EvalResult(score, objectives, feedback, trace)
