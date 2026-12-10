"""The agent loop: one image in, a superquadric decomposition out.

SuperDec predicts primitives from a *point cloud* with a trained transformer,
then polishes them with Levenberg-Marquardt. Neither half is available from a
single image, so this pipeline substitutes a vision model for the feed-forward
predictor and a render-and-critique loop for the optimiser:

    analyse  -- read the photo: category, orientation, part inventory
    propose  -- emit 11-parameter superquadrics in the canonical frame
    render   -- rasterise the hypothesis from canonical and photo-matched views
    score    -- silhouette IoU against the photo, overlap, primitive count
    refine   -- show the model its own render next to the photo, take a revision

The refine step repeats. Every round is scored, and the best-scoring round wins
rather than the last one, since a revision can make things worse.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from collections.abc import Sequence
from typing import Any, Callable

import numpy as np
from PIL import Image

from .chamfer import feedback as chamfer_feedback
from .chamfer import load_gt
from .evolve.config import RUBRIC_CENTER, TEACHER_REVIEW_SAMPLES, W_RUBRIC
from .imaging import (
    aligned_iou,
    best_pose_iou,
    best_pose_iou_multi,
    contact_sheet,
    estimate_silhouette,
    load_image,
    upscale_for_vision,
)
from .llm import Image as LLMImage
from .llm import LLMClient, LLMError, Turn
from .physics import (
    CONTACT_TOL,
    QUIET,
    PhysicsUnavailable,
    contact_components,
    ground_clearance,
    simulate,
)
from .prompts import analyze_prompt, critique_prompt, known_camera, propose_prompt, system_prompt
from .proposal import ask_json, to_primitive_set
from .render import CANONICAL_VIEWS, Camera, render, render_views
from .support_checks import check_for, support_check
from .superquadric import (
    PrimitiveSet,
    overlap_ratio,
    summarize,
    symmetry_error,
)
from .viz import (
    chamfer_error_sheet,
    material_sheet,
    physics_sheet,
    shape_reference_sheet,
    summary_figure,
)

# Weights for the scalar used to pick the winning round. Silhouette agreement
# dominates; the other two express SuperDec's parsimony objective.
W_OVERLAP = 0.15
W_COUNT = 0.004

# Charged per connected piece beyond the first. A decomposition of one object
# should be one object, so this encodes a prior rather than a preference.
#
# It exists because report-only feedback loses every conflict. On the round
# table the model diagnosed the split correctly, closed it from three pieces to
# two, then reverted the fix in as many words -- "lowered IoU from 0.493 to
# 0.479, so I revert" -- because IoU was the only thing scored. 0.05 is about
# one round's worth of typical IoU progress, so reattaching a part is worth
# roughly as much as a good round, and fragmenting has to earn that back.
W_SPLIT = 0.05

# Chamfer L1 runs about 1 to 10 in SuperDec's units where IoU runs 0 to 1, so
# scoring against ground truth divides by this to land on a comparable range.
# Measured on 26 objects: IoU spanned 0.51-0.89, Chamfer L1 spanned 0.97-6.67.
CHAMFER_SCALE = 4.0

# The prompt tells the model that interpenetration at joints is expected -- a
# wing root belongs inside the fuselage -- so the score has to agree. Charging
# for overlap from zero quietly rewarded decompositions whose parts floated
# apart. Real joints on the objects tried so far cost 0.00 to 0.04 of doubly
# covered volume, while a genuinely redundant primitive costs far more, so the
# first 5% is free and only the excess is charged.
OVERLAP_FREE = 0.05

DEFAULT_CAMERA = {"azimuth_deg": 35.0, "elevation_deg": 15.0, "roll_deg": 0.0}

# Left out of the critique when scoring against ground truth: the score's shape
# term is Chamfer then, and the critique once told the teacher "IoU WORSE,
# reconsider those edits" about rounds its score never judged by IoU. They are
# still recorded.
IOU_FIELDS = frozenset({"iou", "iou_per_view", "iou_at_your_camera"})


def _metrics_note(iou: bool = True, connectivity: bool = True, chamfer: bool = True) -> str:
    """The key to the metrics the critique shows, for those it shows. Without IoU or
    Chamfer (the teacher with its point-cloud feedback ablated) nothing measures
    the shape, and the score's largest term is the VLM review."""
    if iou:
        note = ("iou: silhouette agreement with the photo, maximised over "
                "viewing angle and invariant to scale and translation, 1.0 is "
                "perfect. It is measured from best_pose, NOT from your camera "
                "estimate, so a misread viewpoint costs you nothing here -- judge "
                "your shape by it, not your camera. ")
    else:
        note = "best_pose: the viewing angle at which your outline fits the photos best. "
    note += ("overlap: fraction of solid "
             f"volume covered twice; the first {OVERLAP_FREE:.2f} is free so "
             "that joints cost nothing, and only the excess is charged. "
             "symmetry_error: 0 means every off-centre part has a proper mirror "
             "twin.")
    if iou:
        note += (" iou_per_view, when present, scores each photograph "
                 "separately under ONE shared orientation, so a shape that only "
                 "works from the first camera cannot hide: the lowest entry is the "
                 "view your decomposition fails to explain, and depth you cannot "
                 "see in one photograph is visible in the other.")
    if connectivity:
        if iou:
            worth = ("about a good round's worth of iou, so reattaching a floating part "
                     "is worth more than any silhouette gain you would give up for it")
        elif chamfer:
            worth = (f"as much as {W_SPLIT * CHAMFER_SCALE:.2f} of chamfer_l1, so reattaching a floating "
                     "part is worth more than any closer fit you would give up for it")
        else:
            worth = (f"as much as {W_SPLIT / W_RUBRIC * 100:.1f} points of the review's overall, so "
                     "reattaching a floating part is worth more than a better grade you would give up for it")
        note += (" connected_pieces: how many separate lumps the parts form "
                 f"once anything within {CONTACT_TOL:.0%} of the bounding diagonal "
                 "is treated as touching; anything above 1 means a part is attached "
                 f"to nothing, and each extra piece costs {W_SPLIT:.2f} of score -- "
                 f"{worth}. widest_gap tells you how far you have to move it.")
    return note



def _clean_camera(raw: Any) -> dict[str, float]:
    """Coerce the model's camera estimate, tolerating strings and missing keys."""
    out = dict(DEFAULT_CAMERA)
    if isinstance(raw, dict):
        for key in out:
            try:
                out[key] = float(raw[key])
            except (KeyError, TypeError, ValueError):
                continue
    out["elevation_deg"] = float(np.clip(out["elevation_deg"], -89.0, 89.0))
    return out


@dataclass
class Round:
    index: int
    primitives: PrimitiveSet
    metrics: dict[str, Any]
    score: float
    critique: str = ""
    sheet: Image.Image | None = None

    def summary(self) -> str:
        review = (self.metrics.get("vlm_review") or {}).get("overall")
        return (
            f"round {self.index}: score={self.score:.3f} iou={self.metrics['iou']:.3f} "
            f"overlap={self.metrics['overlap']:.3f} n={self.metrics['n_primitives']}"
            + (f" review={review:.0f}" if review is not None else "")
        )

    @property
    def stands_up(self) -> bool:
        """One piece, and it passes the test its support calls for: when it is meant
        to stand, it stayed put (the strict QUIET, not evaluation's lenient topple);
        otherwise the ``support_check`` evaluation runs too (lying still, a face
        for the wall, hanging level).

        The settling fields are absent for an airplane or a wall lamp, which is
        the same absence as a run without MuJoCo, and both mean the same thing
        here: nothing contradicts the round, so it is not vetoed. A support check
        with nothing to judge (``ok`` None) is the same.
        """
        if self.metrics.get("connected_pieces", 1) > 1:
            return False
        if (self.metrics.get("support_check") or {}).get("ok") is False:
            return False
        drop = (self.metrics.get("physics") or {}).get("max_part_movement")
        return drop is None or drop <= QUIET


def select_best(rounds: list[Round]) -> tuple[int, int | None]:
    """Pick the round to keep. Returns the index, and the one it overruled.

    Falling apart and falling over are vetoes here, not penalties. `W_SPLIT`
    exists to make the *model* repair a split, and for that a price works; for
    choosing which round to ship it does not, because a price can be outbid. On
    display_2 the 0.05 split penalty lost to a 0.051 Chamfer gain by 0.0007, and
    the run shipped a monitor whose screen falls off its stand. A decomposition
    that survives its own drop test beats every one that does not, however much
    closer to the surface the broken one is.
    """
    by_score = lambda i: rounds[i].score  # noqa: E731
    top = max(range(len(rounds)), key=by_score)
    sound = [i for i, r in enumerate(rounds) if r.stands_up]
    if not sound or top in sound:
        return top, None
    return max(sound, key=by_score), top


@dataclass
class AgentResult:
    best: PrimitiveSet
    best_round: int
    rounds: list[Round]
    analysis: dict[str, Any]
    camera: dict[str, float]
    photo: Image.Image
    target_mask: np.ndarray
    elapsed_s: float
    camera_known: bool = False
    out_dir: Path | None = None
    artifacts: dict[str, Path] = field(default_factory=dict)

    @property
    def metrics(self) -> dict[str, Any]:
        return self.rounds[self.best_round].metrics if self.rounds else {}


class PrimitiveAgent:
    """Drives the analyse/propose/critique loop against a vision LLM."""

    def __init__(
        self,
        client: LLMClient,
        max_primitives: int = 14,
        refine_rounds: int = 3,
        resolution: int = 240,
        repair_attempts: int = 2,
        logger: Callable[[str], None] | None = print,
        assets_dir: Path | None = None,
        allow_families: bool = True,
        physics_image: bool = False,
        gt_error_image: bool = False,
        physics_feedback: bool = True,
        materials: bool = True,
        extended_primitives: bool = False,
        known_camera: bool = True,
        review_client: LLMClient | None = None,
        review_samples: int = TEACHER_REVIEW_SAMPLES,
        iou_feedback: bool = True,
    ):
        """``known_camera``: tell the model the photo's camera from the ShapeNet
        ``cameras.npz`` beside it, when there is one, instead of asking.
        ``review_client``: a second model that grades every round on the VLM
        rubric from pictures alone; the grade is fed back and counts in the score.
        ``review_samples``: independent grades per round; the score counts their
        mean, the feedback shows the first one's criteria.
        ``iou_feedback``: without ground truth, score the shape by silhouette IoU
        and show it; off, nothing scores the shape and IoU is hidden as it is
        with ground truth."""
        self.client = client
        self.known_camera = known_camera
        self.review_client = review_client
        self.review_samples = review_samples
        self.iou_feedback = iou_feedback
        self.allow_families = allow_families
        self.physics_image = physics_image
        self.gt_error_image = gt_error_image
        self.physics_feedback = physics_feedback
        self.materials = materials
        self.extended = extended_primitives
        self.system = system_prompt(allow_families, materials, physics_feedback, extended_primitives)
        self.max_primitives = max_primitives
        self.refine_rounds = refine_rounds
        self.resolution = resolution
        self.repair_attempts = repair_attempts
        self.log = logger or (lambda _msg: None)
        self.assets_dir = assets_dir or Path(".physdec_assets")
        self._gt_xform = None
        self._photo_paths: list[Path] = []

    # -- model plumbing ----------------------------------------------------

    def _ask(self, turns: list[Turn], expect: str) -> dict[str, Any]:
        """Call the model and parse JSON, giving it a chance to fix bad output."""
        return ask_json(self.client, self.system, turns, expect, self.repair_attempts)

    @staticmethod
    def _strip_old_images(turns: list[Turn], keep_last: int = 1) -> list[Turn]:
        """Drop image payloads from older turns to bound context growth.

        Called before the next user turn is appended, so this keeps the photo in
        turn 0 and discards superseded render sheets. Without it every round
        would re-send every previous render, and a 4-round run would carry a
        dozen images.
        """
        out: list[Turn] = []
        for i, turn in enumerate(turns):
            if i == 0 or i >= len(turns) - keep_last or not turn.images:
                out.append(turn)
            else:
                out.append(Turn(turn.role, turn.text, []))
        return out

    # -- geometry / scoring ------------------------------------------------

    def _views_for(self, ps: PrimitiveSet, camera: dict[str, float]) -> dict:
        views = render_views(ps, CANONICAL_VIEWS, resolution=self.resolution)
        match_cam = Camera.from_spherical(
            camera.get("azimuth_deg", 35.0),
            camera.get("elevation_deg", 15.0),
            resolution=self.resolution,
            orthographic=False,
            roll_deg=camera.get("roll_deg", 0.0),
        )
        views = {"match (photo pose)": render(ps, match_cam), **views}
        return views

    def _score(
        self,
        ps: PrimitiveSet,
        views: dict,
        target_mask: np.ndarray,
        camera: dict[str, float] | None = None,
        extra_views: Sequence[tuple[np.ndarray, float, float]] = (),
        expect_standing: bool = True,
        gt_points: np.ndarray | None = None,
        support: str | None = None,
    ) -> tuple[float, dict]:
        if extra_views:
            iou, az, el, per_view = best_pose_iou_multi(
                [(target_mask, 0.0, 0.0), *extra_views], ps
            )
        else:
            iou, az, el = best_pose_iou(target_mask, ps)
            per_view = [iou]
        overlap = overlap_ratio(ps)
        charged = max(0.0, overlap - OVERLAP_FREE)
        metrics = {
            "iou": round(iou, 4),
            "overlap": round(overlap, 4),
            "symmetry_error": round(symmetry_error(ps), 4),
            "n_primitives": ps.n_written,
            "best_pose": {"azimuth_deg": round(az, 1), "elevation_deg": round(el, 1)},
            "note": _metrics_note(),
        }
        if len(per_view) > 1:
            metrics["iou_per_view"] = [round(p, 4) for p in per_view]

        # Connectivity is pure geometry, so it is available whether or not the
        # simulator is installed, and it is the one physical property that is
        # unambiguous: a single object is a single piece.
        labels, widest_gap, _ = contact_components(ps)
        pieces = int(labels.max()) + 1 if len(labels) else 1
        metrics["connected_pieces"] = pieces
        metrics["widest_gap"] = round(widest_gap, 4)

        # Everything else the simulator reports -- toppling, tilt, which part
        # fell -- stays report-only. Whether an object stands up is a question
        # about the object as much as the decomposition: a rifle and an
        # airplane legitimately fall over, and the earlier survey found those
        # checks were mostly false positives. The model sees them and decides.
        try:
            physics = simulate(ps, expect_standing=expect_standing)
            metrics["physics"] = physics.to_dict()
            if not physics.plausible:
                self.log("  " + physics.summary())
        except PhysicsUnavailable:
            # Ground clearance is geometry too -- it reads the resting pose, not
            # the simulation -- so it must not be lost with the optional engine.
            if expect_standing:
                _, uneven = ground_clearance(ps)
                if uneven:
                    metrics["parts_just_off_the_ground"] = [
                        {"name": n, "clearance": round(c, 4)} for n, c in uneven
                    ]
        except Exception as exc:  # a solver blow-up must not cost the run
            self.log(f"  ! physics check skipped: {type(exc).__name__}: {exc}")

        # An object that is not dropped gets the test its support calls for, the
        # one evaluation gives it (support_checks): laid on a table, against a
        # wall, or hung from a hinge. Report-only like the drop test, and a veto
        # in select_best like it.
        if not expect_standing and support and check_for(support) != "stand":
            try:
                metrics["support_check"] = support_check(ps, support).to_dict()
            except PhysicsUnavailable:
                pass
            except Exception as exc:
                self.log(f"  ! support check skipped: {type(exc).__name__}: {exc}")

        if camera is not None:
            metrics["iou_at_your_camera"] = round(
                aligned_iou(target_mask, views["match (photo pose)"].mask), 4
            )
            gap = abs((az - camera.get("azimuth_deg", 0.0) + 180.0) % 360.0 - 180.0)
            metrics["azimuth_off_by_deg"] = round(gap, 1)
        # With ground truth available, Chamfer replaces silhouette IoU as the
        # shape term. This is a diagnostic mode, not the product: the pipeline's
        # premise is a single photograph, and a run using the true point cloud
        # is answering a different question -- how good could this loop get if
        # the feedback were perfect? Dividing by CHAMFER_SCALE puts it on IoU's
        # range so the other three weights keep the balance they were tuned at.
        quality = iou if self.iou_feedback else 0.0
        if gt_points is not None:
            # Not IoU when Chamfer fails: on Chamfer's scale it would outscore
            # every measured round and be the one picked.
            quality = float("-inf")
            try:
                fb, self._gt_xform = chamfer_feedback(ps, gt_points, return_xform=True)
                metrics["chamfer"] = fb
                quality = -fb["chamfer_l1"] / CHAMFER_SCALE
            except Exception as exc:
                self.log(f"  ! chamfer feedback skipped, round unscored: {type(exc).__name__}: {exc}")

        split_penalty = W_SPLIT * max(0, pieces - 1) if self.physics_feedback else 0.0
        score = (
            quality
            - W_OVERLAP * charged
            - W_COUNT * ps.n_written
            - split_penalty
        )
        return score, metrics

    def _review(self, ps: PrimitiveSet, metrics: dict[str, Any], camera: dict[str, float]) -> float:
        """Grade ``ps`` on the VLM rubric into ``metrics["vlm_review"]``; return its
        score term. The reviewer sees the photographs and ``ps`` drawn in its
        materials through each photograph's camera -- never the JSON -- as the
        self-evolution evaluator's judge does (``evaluator.rubric_review``): the
        first usable grade's criteria and evidence, the mean overall of all of them."""
        if self.review_client is None or not self._photo_paths:
            return 0.0
        from . import vlm_eval

        views = vlm_eval.views_for(ps, self._photo_paths, metrics.get("best_pose"), camera.get("azimuth_deg"))
        photos = [load_image(p) for p in self._photo_paths]
        grades = []
        for k in range(1, self.review_samples + 1):
            try:
                grades.append(vlm_eval.grade(photos, (ps, camera, views), self.review_client, sample=k))
            except LLMError as exc:  # a reviewer outage must not cost the run
                grades.append({"available": False, "error": str(exc)})
        good = [g for g in grades if g.get("available")]
        if not good:
            self.log(f"  ! review unavailable: {grades[-1].get('error', '')[:150]}")
            metrics["vlm_review"] = {"available": False}
            return 0.0
        g = good[0]
        overall = float(np.mean([x["overall"] for x in good]))
        metrics["vlm_review"] = {"overall": overall, "orientation": g["orientation"],
                                 "major_parts": g["major_parts"],
                                 **{k: g[k] for k in vlm_eval.RUBRIC_WEIGHTS}}
        if len(good) > 1:
            metrics["vlm_review"]["samples"] = [x["overall"] for x in good]
        # as the self-evolution evaluator counts the rubric, so the teacher and the
        # evolved prompts are scored alike
        term = W_RUBRIC * (overall - RUBRIC_CENTER) / 100.0
        metrics["vlm_review_term"] = round(term, 4)
        return term

    @staticmethod
    def _model_facing_metrics(metrics: dict[str, Any], physics_feedback: bool, gt: bool = False,
                              iou: bool = True) -> dict[str, Any]:
        """What the critique is allowed to show. Physics is still scored.

        Connectivity, the drop test and uneven footing are measured on every
        round so the log and the round picker can use them. Showing them to the
        model is a separate choice: the 4-view + GT condition was labelled as
        having no physics, but the critique always dumped the `physics` block.

        With ground truth (``gt``) silhouette IoU is not shown at all, see
        IOU_FIELDS; nor when it is not fed back (``iou`` False).
        """
        no_iou = gt or not iou
        if physics_feedback and not no_iou:
            return metrics
        hidden = set(IOU_FIELDS) if no_iou else set()
        if not physics_feedback:
            hidden |= {"connected_pieces", "widest_gap", "physics", "parts_just_off_the_ground", "support_check"}
        shown = {k: v for k, v in metrics.items() if k not in hidden}
        if "note" in shown:
            shown["note"] = _metrics_note(iou=not no_iou, connectivity=physics_feedback, chamfer="chamfer" in metrics)
        return shown

    # -- main entry point --------------------------------------------------

    def run(
        self,
        image_path: str | Path,
        out_dir: str | Path | None = None,
        target_mask: np.ndarray | None = None,
        extra_views: Sequence[tuple[str | Path, float, float]] = (),
        gt_npz: str | Path | None = None,
    ) -> AgentResult:
        """Decompose one object.

        ``target_mask`` overrides the built-in silhouette estimate, which only
        works against a plain background. Callers that already know where the
        object is -- cropping it out of a cluttered scene, say -- should pass it.

        ``extra_views`` are further photographs of the same object as
        ``(path, d_azimuth_deg, d_elevation_deg)`` relative to the primary one.
        Their geometry has to be known, because the value is in forcing a single
        orientation to explain all of them at once -- that is what makes an
        unseen depth cost something. See :func:`choy_companion_views`.
        """
        started = time.time()
        out = Path(out_dir) if out_dir else None
        if out:
            out.mkdir(parents=True, exist_ok=True)

        photo = load_image(image_path)
        if target_mask is None:
            target_mask = estimate_silhouette(photo)
        elif target_mask.shape != (photo.height, photo.width):
            raise ValueError(
                f"target_mask is {target_mask.shape}, photo is {(photo.height, photo.width)}"
            )
        if target_mask.all():
            self.log("  ! background is not uniform; silhouette IoU will be uninformative")
        vision_photo = upscale_for_vision(photo)
        photo_img = LLMImage.from_pil(vision_photo, "input photo")

        extra_masks: list[tuple[np.ndarray, float, float]] = []
        extra_imgs: list[LLMImage] = []
        for path, d_az, d_el in extra_views:
            other = load_image(path)
            extra_masks.append((estimate_silhouette(other), d_az, d_el))
            extra_imgs.append(LLMImage.from_pil(
                upscale_for_vision(other),
                f"same object, camera {d_az:+.0f} deg in azimuth from the first",
            ))
        if extra_imgs:
            self.log(f"  {len(extra_imgs)} extra view(s): "
                     + ", ".join(f"{d:+.0f} deg" for _, d, _ in extra_masks))
        photo_imgs = [photo_img, *extra_imgs]
        self._photo_paths = [Path(image_path), *(Path(p) for p, _, _ in extra_views)]

        # Ground truth turns this into a different experiment -- see _score.
        gt_points = None
        if gt_npz is not None:
            gt_points = load_gt(gt_npz)
            self.log(f"  scoring against ground truth ({len(gt_points)} points); "
                     "this is the diagnostic mode, not single-image reconstruction")

        # 1. analyse
        self.log("analysing image ...")
        first = analyze_prompt(physics_feedback=self.physics_feedback, materials=self.materials)
        known = known_camera(image_path) if self.known_camera else None
        if known:
            first += known[1]
        turns = [Turn("user", first, photo_imgs)]
        analysis = self._ask(turns, "analysis")
        if known:  # the measured camera, whatever the reply rounded it to
            analysis["camera"] = dict(known[0])
        camera = _clean_camera(analysis.get("camera"))
        self.log(
            f"  category={analysis.get('category', '?')} "
            f"camera=(az {camera['azimuth_deg']:.0f}, el {camera['elevation_deg']:.0f}, "
            f"roll {camera['roll_deg']:.0f}) parts={len(analysis.get('parts', []))}"
        )
        # Only objects that rest on a floor by themselves are checked for
        # whether they stand. An airplane, a rifle and a wall lamp all fail that
        # check for reasons that say nothing about the decomposition -- it fired
        # on 100% of rounds for them -- so the settling numbers are withheld and
        # they get the test their support calls for instead (_score).
        support = str(analysis.get("support", "free_standing"))
        stands = support == "free_standing"
        if not stands:
            self.log(f"  support={analysis.get('support')}; "
                     "not checked for standing up; support test: "
                     + (check_for(support) if check_for(support) != "stand" else "none"))
        turns.append(Turn("assistant", json.dumps(analysis)))

        # 2. propose
        self.log("proposing primitives ...")
        ref_sheet = shape_reference_sheet(cache=self.assets_dir / "shape_reference.png")
        turns.append(
            Turn(
                "user",
                propose_prompt(analysis, self.max_primitives, self.materials, self.extended),
                [*photo_imgs, LLMImage.from_pil(ref_sheet, "superquadric exponent reference")],
            )
        )
        payload = self._ask(turns, "primitives")
        ps = self._to_primitive_set(payload, analysis)
        turns.append(Turn("assistant", json.dumps(payload)))

        rounds: list[Round] = []
        views = self._views_for(ps, camera)
        score, metrics = self._score(
                ps, views, target_mask, camera, extra_masks, stands, gt_points, support
            )
        score += self._review(ps, metrics, camera)
        sheet = self._round_sheet(views)
        rounds.append(Round(0, ps, metrics, score, "", sheet))
        self.log("  " + rounds[-1].summary())

        # 3. refine
        for i in range(1, self.refine_rounds + 1):
            self.log(f"refining ({i}/{self.refine_rounds}) ...")
            # A picture of the failure, attached only when there is one. On a
            # sound decomposition the two panels are identical and it would cost
            # tokens and attention to say nothing.
            phys_imgs = []
            if self.physics_image and self.physics_feedback and stands:
                try:
                    ph = physics_sheet(ps)
                except Exception:
                    ph = None
                if ph is not None:
                    phys_imgs = [LLMImage.from_pil(
                        ph, "physics check: red parts are the ones it flagged")]
            if self.gt_error_image and gt_points is not None and self._gt_xform is not None:
                try:
                    es = chamfer_error_sheet(ps, gt_points, self._gt_xform)
                except Exception:
                    es = None
                if es is not None:
                    phys_imgs.append(LLMImage.from_pil(
                        es, "3D error map: dots are the true surface, coloured by "
                            "how far it lies from the surface you built"))
            turns = self._strip_old_images(turns)
            turns.append(
                Turn(
                    "user",
                    critique_prompt(
                        i, self.refine_rounds, ps.to_dict(),
                        self._model_facing_metrics(
                            rounds[-1].metrics, self.physics_feedback, gt_points is not None, self.iou_feedback
                        ),
                        self.max_primitives,
                        previous=(
                            self._model_facing_metrics(
                                rounds[-2].metrics, self.physics_feedback, gt_points is not None,
                                self.iou_feedback,
                            )
                            if len(rounds) > 1 else None
                        ),
                        physics_image=bool(phys_imgs) and self.physics_feedback,
                        gt_error_image=self.gt_error_image,
                        physics_feedback=self.physics_feedback,
                        materials=self.materials,
                        extended=self.extended,
                        known_camera=bool(known),
                    ),
                    [*photo_imgs,
                     LLMImage.from_pil(sheet, "your current decomposition"),
                     *phys_imgs],
                )
            )
            try:
                payload = self._ask(turns, "primitives")
            except LLMError as exc:
                # Skip the round rather than abandoning the rest of them: a
                # transient API 502 should not cost every later round.
                self.log(f"  ! round {i} failed, skipping it: {exc}")
                turns.pop()
                continue
            turns.append(Turn("assistant", json.dumps(payload)))

            ps = self._to_primitive_set(payload, analysis)
            views = self._views_for(ps, camera)
            score, metrics = self._score(
                ps, views, target_mask, camera, extra_masks, stands, gt_points, support
            )
            score += self._review(ps, metrics, camera)
            sheet = self._round_sheet(views)
            critique = str(payload.get("critique", ""))[:600]
            rounds.append(Round(i, ps, metrics, score, critique, sheet))
            self.log("  " + rounds[-1].summary())
            if critique:
                self.log(f"    critique: {critique.splitlines()[0][:150]}")
            if payload.get("done") is True:
                self.log("  model reports convergence")
                break

        if self.physics_feedback:
            best_idx, vetoed = select_best(rounds)
        else:
            best_idx = max(range(len(rounds)), key=lambda i: rounds[i].score)
            vetoed = None
        if vetoed is not None:
            self.log(f"  round {vetoed} scored highest but does not hold together; "
                     f"keeping round {best_idx} instead")
        best = rounds[best_idx].primitives
        self.log(f"best: round {best_idx} (score {rounds[best_idx].score:.3f})")

        result = AgentResult(
            best=best,
            best_round=best_idx,
            rounds=rounds,
            analysis=analysis,
            camera=camera,
            photo=photo,
            target_mask=target_mask,
            elapsed_s=time.time() - started,
            camera_known=bool(known),
        )
        if out:
            result.out_dir = out
            result.artifacts = self._write_artifacts(result, out)
        return result

    # -- helpers -----------------------------------------------------------

    def _to_primitive_set(self, payload: dict[str, Any], analysis: dict[str, Any]) -> PrimitiveSet:
        return to_primitive_set(payload, analysis, self.max_primitives,
                                self.allow_families, self.materials, self.extended)

    def _round_sheet(self, views: dict) -> Image.Image:
        return contact_sheet([(name, r.to_pil()) for name, r in views.items()], tile=self.resolution)

    def _write_artifacts(self, result: AgentResult, out: Path) -> dict[str, Path]:
        arts: dict[str, Path] = {}
        best = result.best

        arts["primitives_json"] = out / "primitives.json"
        best.save(arts["primitives_json"])

        arts["mesh_obj"] = out / "primitives.obj"
        best.export_obj(arts["mesh_obj"])

        views = self._views_for(best, result.camera)
        arts["summary_png"] = out / "summary.png"
        summary_figure(
            result.photo,
            result.target_mask,
            views,
            views["match (photo pose)"].mask,
            {k: v for k, v in result.metrics.items() if k != "note"},
        ).save(arts["summary_png"])

        if any(p.material for p in best.primitives):
            try:
                arts["materials_png"] = out / "materials.png"
                material_sheet(best, result.photo, result.camera).save(arts["materials_png"])
            except Exception as exc:  # a pretty picture must not cost the run
                arts.pop("materials_png", None)
                self.log(f"  ! material render skipped: {type(exc).__name__}: {exc}")

        rounds_dir = out / "rounds"
        rounds_dir.mkdir(exist_ok=True)
        for r in result.rounds:
            if r.sheet is not None:
                r.sheet.save(rounds_dir / f"round_{r.index}.png")
            (rounds_dir / f"round_{r.index}.json").write_text(
                json.dumps(
                    {"metrics": r.metrics, "score": r.score, "critique": r.critique,
                     **r.primitives.to_dict()},
                    indent=2,
                )
            )
        arts["rounds_dir"] = rounds_dir

        strip = contact_sheet(
            [("input photo", result.photo)]
            + [
                (f"round {r.index}  iou {r.metrics['iou']:.2f}"
                 + ("  <-- best" if r.index == result.best_round else ""),
                 r.sheet.crop((0, 0, self.resolution, r.sheet.height)) if r.sheet else result.photo)
                for r in result.rounds
            ],
            tile=200,
        )
        arts["progress_png"] = out / "progress.png"
        strip.save(arts["progress_png"])

        arts["report_json"] = out / "report.json"
        arts["report_json"].write_text(
            json.dumps(
                {
                    "analysis": result.analysis,
                    "camera": result.camera,
                    "camera_source": "cameras.npz" if result.camera_known else "estimated",
                    "best_round": result.best_round,
                    "elapsed_s": round(result.elapsed_s, 1),
                    "rounds": [
                        {"index": r.index, "score": round(r.score, 4), "metrics": r.metrics,
                         "critique": r.critique, "n_primitives": r.primitives.n_written}
                        for r in result.rounds
                    ],
                    "final": best.to_dict(),
                    "summary": summarize(best),
                },
                indent=2,
            )
        )
        return arts
