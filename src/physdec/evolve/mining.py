"""Correction pairs from finished runs (M1 types, M7 insight mining).

A run's rounds are a sequence of attempts at one object; each step k -> k+1 is
the teacher reading its feedback and changing the decomposition. The steps that
made things better without breaking anything are what the insight library is
distilled from. The per-round quantities and the type of each improvement are
the definitions of the loop's round-to-round gains.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import guard
from .config import MAJOR_FALL_MOVEMENT, MAJOR_FALL_TILT_DEG

TYPES = ("connectivity", "grounding", "orientation", "proportion", "other")
STRUCTURAL = ("connectivity", "grounding", "orientation")


def round_metrics(run_dir: Path, rd: dict) -> dict:
    """The quantities M1 compares, for one round, with where each came from."""
    from ..benchmark_metrics import physical_metrics
    from ..physics import contact_components, ground_clearance
    from ..superquadric import PrimitiveSet

    m = rd.get("metrics") or {}
    ph = m.get("physics") or {}
    ps = PrimitiveSet.from_dict(
        json.loads((Path(run_dir) / "rounds" / f"round_{rd['index']}.json").read_text()))
    out = {"index": rd["index"], "score": rd.get("score"),
           "chamfer": (m.get("chamfer") or {}).get("chamfer_l1"),
           "az_off": m.get("azimuth_off_by_deg"), "n": ps.n_written}

    if "connected_pieces" in m:
        out["pieces"], out["pieces_src"] = int(m["connected_pieces"]), "stored"
    else:
        labels = contact_components(ps)[0]
        out["pieces"], out["pieces_src"] = int(labels.max()) + 1 if len(labels) else 1, "recomputed"

    if "parts_just_off_the_ground" in ph:
        off, out["offground_src"] = [p["name"] for p in ph["parts_just_off_the_ground"]], "stored"
    elif "parts_just_off_the_ground" in m:
        off, out["offground_src"] = [p["name"] for p in m["parts_just_off_the_ground"]], "stored"
    else:
        off, out["offground_src"] = [n for n, _ in ground_clearance(ps)[1]], "recomputed"
    out["offground"] = off

    if "max_part_movement" in ph and len(ps):
        verts, _, _ = ps.mesh(12, 24)
        diagonal = float(np.linalg.norm(np.ptp(verts, axis=0)))
        frac = float(ph["max_part_movement"]) / max(diagonal, 1e-9)
        tilt = float(ph["max_tilt_deg"])
        out["fall_src"] = "stored"
    else:
        pm = physical_metrics(ps)
        frac, tilt = pm["movement_fraction"], pm["max_tilt_deg"]
        out["fall_src"] = "resimulated"
    out["fall"] = bool(frac > MAJOR_FALL_MOVEMENT and tilt > MAJOR_FALL_TILT_DEG)
    out["one_piece"] = out["pieces"] == 1
    out["clean"] = out["one_piece"] and not out["fall"]
    return out


def classify(a: dict, b: dict) -> str:
    """Correction type of a score-increasing a -> b, first matching rule wins."""
    if b["pieces"] < a["pieces"]:
        return "connectivity"
    if a["offground"] and not b["offground"]:
        return "grounding"
    if a["az_off"] is not None and b["az_off"] is not None and a["az_off"] - b["az_off"] > 45:
        return "orientation"
    if (a["chamfer"] is not None and b["chamfer"] is not None and b["chamfer"] < a["chamfer"]
            and a["pieces"] == b["pieces"] and bool(a["offground"]) == bool(b["offground"])
            and a["fall"] == b["fall"]):
        return "proportion"
    return "other"


def worsened(a: dict, b: dict) -> list[str]:
    out = []
    if b["pieces"] > a["pieces"]:
        out.append("connectivity")
    if not a["offground"] and b["offground"]:
        out.append("grounding")
    if not a["fall"] and b["fall"]:
        out.append("fall")
    return out


def improved(a: dict, b: dict) -> list[str]:
    return worsened(b, a)


# -- correction pairs for the insight library -----------------------------------


def _part_changes(before: list[dict], after: list[dict], tol: float = 0.15) -> list[str]:
    """What the step did to the parts, by name: added, removed, resized, moved,
    re-materialled. Sizes and offsets are relative to the object's extent."""
    def by_name(prims):
        return {p.get("name", f"part{i}"): p for i, p in enumerate(prims)}

    a, b = by_name(before), by_name(after)
    pos = np.array([p.get("position", (0, 0, 0)) for p in [*before, *after]] or [[0, 0, 0]], dtype=float)
    extent = float(np.ptp(pos, axis=0).max()) or 1.0
    out = [f"added {n}" for n in b if n not in a] + [f"removed {n}" for n in a if n not in b]
    for n in a.keys() & b.keys():
        pa, pb = a[n], b[n]
        sa = np.abs(np.asarray(pa.get("size", (0, 0, 0)), dtype=float))
        sb = np.abs(np.asarray(pb.get("size", (0, 0, 0)), dtype=float))
        rel = np.abs(sb - sa) / np.maximum(sa, 1e-6)
        if rel.max() > tol:
            ax = int(np.argmax(rel))
            out.append(f"{n} {'XYZ'[ax]} half-size {sa[ax]:.3f} -> {sb[ax]:.3f}")
        d = np.asarray(pb.get("position", (0, 0, 0)), dtype=float) - np.asarray(pa.get("position", (0, 0, 0)), dtype=float)
        if np.abs(d).max() / extent > 0.05:
            ax = int(np.argmax(np.abs(d)))
            out.append(f"{n} moved {d[ax]:+.3f} along {'XYZ'[ax]}")
        if (pa.get("material"), pa.get("form")) != (pb.get("material"), pb.get("form")):
            out.append(f"{n} material {pa.get('material')}/{pa.get('form')} -> {pb.get('material')}/{pb.get('form')}")
    return sorted(out)


def correction_pairs(teacher_dir, objects: dict[str, dict], rubric=None,
                     dropped: list | None = None, rubric_delta: float | None = None) -> list[dict]:
    """Every k -> k+1 step of every teacher run that raised the score without
    adding a piece or a fall -- the steps worth learning from.

    ``teacher_dir`` is a directory or a function from object id to its run.
    ``rubric(oid, index, report)``, when given, returns one rubric grade of that
    round (or None). A step the rubric saw get clearly worse is then dropped
    (and listed in ``dropped``), and a step only the rubric saw get clearly
    better -- no extra piece, no new fall, score at most slightly lower -- is
    kept as type "semantic". Pairs carry both grades either way. "Clearly" is
    ``rubric_delta`` points (default ``RUBRIC_PAIR_DELTA``).
    """
    from .config import RUBRIC_PAIR_DELTA, SEMANTIC_PAIR_MAX_SCORE_LOSS

    delta = RUBRIC_PAIR_DELTA if rubric_delta is None else rubric_delta
    pairs = []
    for oid in sorted(objects):
        guard.assert_not_test(oid)
        run_dir = Path(teacher_dir(oid) if callable(teacher_dir) else Path(teacher_dir) / oid)
        if not (run_dir / "report.json").exists():
            continue
        report = json.loads((run_dir / "report.json").read_text())
        rounds = [round_metrics(run_dir, rd) for rd in report["rounds"]]
        for i in range(len(rounds) - 1):
            a, b = rounds[i], rounds[i + 1]
            ds = (b["score"] or 0.0) - (a["score"] or 0.0)
            if b["pieces"] > a["pieces"] or (b["fall"] and not a["fall"]):
                continue
            ga = rubric(oid, a["index"], report) if rubric else None
            gb = rubric(oid, b["index"], report) if rubric else None
            dr = gb["overall"] - ga["overall"] if ga and gb else None
            kind = classify(a, b) if ds > 0 else None
            if kind and dr is not None and dr <= -delta:
                if dropped is not None:
                    dropped.append({"pair": f"{oid}/r{a['index']}->r{b['index']}", "score_delta": round(ds, 4),
                                    "rubric_delta": round(dr, 1)})
                continue
            if not kind and dr is not None and dr >= delta and ds >= -SEMANTIC_PAIR_MAX_SCORE_LOSS:
                kind = "semantic"
            if not kind:
                continue
            before = json.loads((run_dir / "rounds" / f"round_{a['index']}.json").read_text())["primitives"]
            after = json.loads((run_dir / "rounds" / f"round_{b['index']}.json").read_text())["primitives"]
            pair = {
                "pair": f"{oid}/r{a['index']}->r{b['index']}", "obj_id": oid,
                "category": objects[oid]["category"], "type": kind,
                "score_delta": round(ds, 4),
                "before": {k: a[k] for k in ("chamfer", "pieces", "offground", "fall", "n")},
                "after": {k: b[k] for k in ("chamfer", "pieces", "offground", "fall", "n")},
                "rationale": report["rounds"][i + 1].get("critique") or "",
                "changes": _part_changes(before, after),
            }
            if ga and gb:
                from .review import changed_criteria

                pair["review"] = {"before": ga["overall"], "after": gb["overall"],
                                  "changed": changed_criteria(ga, gb)}
            pairs.append(pair)
    return pairs
