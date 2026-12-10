"""Every constant of the self-evolution round, in one place.

The existing pipeline's scoring weights are read from ``agent.py`` rather than
copied, so they cannot drift apart -- but only on first use (PEP 562), because
``agent.py`` imports the Chamfer evaluator and serving must not.
"""

from __future__ import annotations

_FROM_AGENT = ("OVERLAP_FREE", "W_OVERLAP", "W_COUNT", "W_SPLIT")


def __getattr__(name: str):
    if name in _FROM_AGENT:
        from .. import agent

        return getattr(agent, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "OVERLAP_FREE", "W_OVERLAP", "W_COUNT", "W_SPLIT",
    "W_FALL", "W_GAP", "W_JUDGE", "PARSE_FAILURE_SCORE", "CHAMFER_SCALE",
    "MAJOR_FALL_MOVEMENT", "MAJOR_FALL_TILT_DEG",
    "JUDGE_SCORING_ACCURACY", "JUDGE_MIN_NATURAL_ERRORS", "JUDGE_MAX_FALSE_ALARM", "EXEMPLAR_K", "EXEMPLAR_EXCLUDE", "MAX_INSIGHTS", "INSIGHTS_IN_SEED", "PRIOR_TOP_N",
    "IMAGE_DEDUP_COSINE", "DEDUP_CHAMFER", "INFRA_RETRIES",
    "TASK_MODEL", "REFLECTION_MODEL", "JUDGE_MODEL", "TEACHER_REVIEW_MODEL", "TEACHER_REVIEW_SAMPLES",
    "CATEGORIES", "LEGACY_CATEGORIES", "N_TRAIN_PER_CATEGORY", "N_VAL_PER_CATEGORY", "SPLIT_SEED",
    "GEPA_MINIBATCH", "GEPA_MAX_METRIC_CALLS", "GEPA_FRONTIER", "GEPA_USE_MERGE",
    "GEPA_SEED", "JUMP_MIN", "FINAL_TOP_K", "FINAL_REPEATS",
    "TEACHER_ROUND2", "TEACHER_ROUND2_OVERRIDES", "GRADES_DELIVERED", "GRADES_ROUNDS",
    "JUDGE_MODEL_ROUND2", "HOLDOUT_JUDGE_MODEL", "W_RUBRIC", "RUBRIC_CENTER",
    "RUBRIC_PAIR_DELTA", "SEMANTIC_PAIR_MAX_SCORE_LOSS", "AB_RUBRIC_SAMPLES",
]

# W_FALL sits above the 95th percentile of the teacher runs' round-to-round
# Chamfer/4 gains (0.19, M6): fixing a fall outweighs almost any geometry round.
# W_GAP and W_JUDGE are still the starting values.
W_FALL = 0.20
W_GAP = 0.02
W_JUDGE = 0.02
PARSE_FAILURE_SCORE = -2.0
CHAMFER_SCALE = 4.0

# "Major fall", the benchmark's definition: both must hold.
MAJOR_FALL_MOVEMENT = 0.03
MAJOR_FALL_TILT_DEG = 10.0

JUDGE_SCORING_ACCURACY = 0.90
# Calibration (M7) also needs this many real teacher mistakes before a recall can
# mean anything, and a correct result must seldom be flagged, or scoring the
# question would charge good candidates.
JUDGE_MIN_NATURAL_ERRORS = 5
JUDGE_MAX_FALSE_ALARM = 0.10
EXEMPLAR_K = 1
# Train objects kept out of the exemplar library whatever their scores (M6).
EXEMPLAR_EXCLUDE = {
    "7ba457477629beb8888d5ca4abf8aff": "filed under watercraft but is a circuit-board-like plate",
}
MAX_INSIGHTS = 8
# Global insights merged into STRUCTURE_SEED (M7 decision); not retrieved again.
INSIGHTS_IN_SEED = ("ins_0003", "ins_0017", "ins_0021", "ins_0035", "ins_0044")
PRIOR_TOP_N = 2
IMAGE_DEDUP_COSINE = 0.95
# Point-cloud de-duplication drops near-duplicates only (decision 2026-10-01):
# Chamfer L1 x100 at 32768 points below this. Twice the sampling-noise maximum
# (0.58); the spec's "half the median test nearest neighbour" rule dropped
# similar-looking but different objects instead -- half the watercraft.
DEDUP_CHAMFER = 1.0
INFRA_RETRIES = 3

# Model names (API ids) used in every experiment.
TASK_MODEL = "claude-opus-5-5"
REFLECTION_MODEL = "claude-opus-5-5"
JUDGE_MODEL = "claude-sonnet-5-5"
# The teacher loop's VLM reviewer (``physdec run --review-model``, decision 2026-10-21):
# every round graded on the rubric, the grade fed back and counted as the evaluator
# counts it (W_RUBRIC, RUBRIC_CENTER).
TEACHER_REVIEW_MODEL = "claude-sonnet-5-5"
# Grades per round, the score counting their mean (as AB_RUBRIC_SAMPLES in selection):
# re-graded five times, the trial's 12 rounds spread 3.8 points on average, but one
# grade in a few lands ~17 points off its round's others, enough to pick the wrong round.
TEACHER_REVIEW_SAMPLES = 2

# The 13 ShapeNet classes SuperFlex / SuperDec use (splits_sf, decision 2026-10-15);
# round 1 used the nine in LEGACY_CATEGORIES.
LEGACY_CATEGORIES = ("bench", "cabinet", "car", "chair", "display", "lamp", "sofa",
                     "table", "watercraft")
CATEGORIES = ("airplane", "bench", "cabinet", "car", "chair", "display", "lamp", "loudspeaker",
              "rifle", "sofa", "table", "telephone", "watercraft")
N_TRAIN_PER_CATEGORY = 10
N_VAL_PER_CATEGORY = 2
SPLIT_SEED = 0

GEPA_MINIBATCH = 6
GEPA_MAX_METRIC_CALLS = 500
GEPA_FRONTIER = "hybrid"
GEPA_USE_MERGE = True
GEPA_SEED = 0
# Jump alarm floor: about the pass-to-pass noise of a val mean (M7 A/B, 0.021).
JUMP_MIN = 0.02
FINAL_TOP_K = 3
FINAL_REPEATS = 3

# -- round 2: extended primitives, and the VLM rubric in L1 and L2 ----------------------
# The teacher runs round 2 learns from: the --extended-primitives runs, with the
# chandelier's rerun that has radial arrays (the only train object with one).
TEACHER_ROUND2 = "runs/evolve/teacher_extended"
TEACHER_ROUND2_OVERRIDES = {"8b7ee8229a579ee135836c728d324152": "runs/evolve/teacher_ring"}
# Round 2's judge (decision 2026-10-15, GPT-6.1 sol): another vendor's model than the one that
# generates and reflects, since its grade now counts; Sonnet re-grades the final
# candidate as a check that the gain does not belong to one judge.
JUDGE_MODEL_ROUND2 = "gpt-6.1-sol"
HOLDOUT_JUDGE_MODEL = "claude-sonnet-5-5"
# The rubric in the score: + W_RUBRIC * (rubric - RUBRIC_CENTER) / 100. Across the
# extended teacher results Chamfer/4 spreads 0.20 (SD) and rubric/100 0.10, so 2.0
# gives the two about equal pull; an unusable grade adds nothing.
W_RUBRIC = 2.0
RUBRIC_CENTER = 75.0
# Where the delivered results' rubric grades are, per source directory (scripts/vlm_grade.py);
# "_r2": rubric version 2.
GRADES_DELIVERED = {"runs/evolve/teacher_extended": ("runs/evolve/vlm_grade/gpt-6.1-sol_photo_views_r2", "extended"),
                    "runs/evolve/teacher_ring": ("runs/evolve/vlm_grade/gpt-6.1-sol_photo_views_ring_r2", "ring")}
GRADES_ROUNDS = "runs/evolve/vlm_grade/gpt-6.1-sol_rounds_r2"
# A step counts as a real rubric change at twice the judge's mean sample-to-sample
# spread on the delivered results (measured when the library is built); this is
# the fallback. Sonnet's spread was 2.8 points.
RUBRIC_PAIR_DELTA = 6.0
# A step that only the rubric saw improve may cost at most this much score
# (Chamfer +0.1) to count as a "semantic" correction.
SEMANTIC_PAIR_MAX_SCORE_LOSS = 0.025
# Rubric samples per evaluation in the round-2 A/B and final selection; GEPA takes one.
AB_RUBRIC_SAMPLES = 2
