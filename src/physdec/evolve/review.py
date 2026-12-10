"""The VLM rubric's grades of the teacher runs, as L2 reads them (round 2).

The delivered results were graded twice each by ``scripts/vlm_grade.py``; every
other round is graded once here (``grade_rounds``), so a correction pair can be
read by what the rubric saw change as well as by Chamfer. A round that is the
delivered one reuses that result's first sample: same decomposition, same views.

Train objects only.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import config as C
from . import guard
from .splits import ROOT


def run_dir(oid: str) -> Path:
    """The round-2 teacher run of ``oid``."""
    guard.assert_not_test(oid)
    return ROOT / C.TEACHER_ROUND2_OVERRIDES.get(oid, C.TEACHER_ROUND2) / oid


def teacher_report(oid: str) -> dict | None:
    p = run_dir(oid) / "report.json"
    return json.loads(p.read_text()) if p.exists() else None


def _delivered_dir(oid: str) -> tuple[Path, str]:
    grades, name = C.GRADES_DELIVERED[C.TEACHER_ROUND2_OVERRIDES.get(oid, C.TEACHER_ROUND2)]
    return ROOT / grades, name


def delivered_grades(oid: str) -> list[dict]:
    """The usable rubric samples of the delivered result, first sample first."""
    d, name = _delivered_dir(oid)
    out = []
    for k in (1, 2, 3):
        f = d / f"grade_{name}_{oid}_s{k}.json"
        if f.exists():
            g = json.loads(f.read_text())
            if g.get("available"):
                out.append(g)
    return out


def delivered_rubric(oid: str) -> float | None:
    gs = delivered_grades(oid)
    return float(np.mean([g["overall"] for g in gs])) if gs else None


def sample_spread(objects: dict) -> float | None:
    """Mean |first - second sample| of the judge's delivered grades: its own noise."""
    gaps = [abs(gs[0]["overall"] - gs[1]["overall"]) for oid in objects
            if len(gs := delivered_grades(oid)) >= 2]
    return float(np.mean(gaps)) if gaps else None


def round_grade_path(oid: str, index: int) -> Path:
    src = Path(C.TEACHER_ROUND2_OVERRIDES.get(oid, C.TEACHER_ROUND2)).name
    return ROOT / C.GRADES_ROUNDS / src / oid / f"round_{index}.json"


def round_grade(oid: str, index: int, report: dict | None = None) -> dict | None:
    """One rubric sample of round ``index``: the delivered result's first sample
    when that round was delivered, else the cached per-round grade."""
    report = report or teacher_report(oid)
    if report is not None and index == report.get("best_round"):
        gs = delivered_grades(oid)
        return gs[0] if gs else None
    f = round_grade_path(oid, index)
    if not f.exists():
        return None
    g = json.loads(f.read_text())
    return g if g.get("available") else None


def missing_round_grades(objects: dict) -> list[tuple[str, int]]:
    out = []
    for oid in sorted(objects):
        report = teacher_report(oid)
        if report is None:
            continue
        for rd in report["rounds"]:
            if rd["index"] != report["best_round"] and round_grade(oid, rd["index"], report) is None:
                out.append((oid, rd["index"]))
    return out


def grade_round(oid: str, index: int, obj: dict, client) -> dict:
    """Grade one non-delivered round once and cache it."""
    from .. import vlm_eval
    from ..imaging import load_image

    report = teacher_report(oid)
    photos = [ROOT / v for v in obj["views"]]
    cand = vlm_eval.round_candidate(run_dir(oid), report, index, photos)
    g = vlm_eval.grade([load_image(p) for p in photos], cand, client)
    dest = round_grade_path(oid, index)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps({"obj_id": oid, "round": index, "views": [list(v) for v in cand[2]], **g}, indent=1))
    return g


def changed_criteria(before: dict, after: dict) -> list[str]:
    """One line per criterion whose score moved, with both pieces of evidence."""
    from ..vlm_eval import RUBRIC_WEIGHTS

    out = []
    for k in RUBRIC_WEIGHTS:
        a, b = before[k], after[k]
        if a["score"] != b["score"]:
            out.append(f"{k} {a['score']} -> {b['score']}/4 (before: {a['evidence']} After: {b['evidence']})")
    return out
