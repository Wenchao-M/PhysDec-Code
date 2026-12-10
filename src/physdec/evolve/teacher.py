"""Reference labels from the teacher runs.

The teacher is today's full loop on the train objects. Its delivered round
supplies the reference part inventory and materials (by part role), a random
fifth of which goes to a human for checking; its alignment to the ground truth
says which way each result faces against ShapeNet's canonical front, where that
can be judged at all; and its round-to-round Chamfer gains set the scale
``w_fall`` must beat.

Train objects only: nothing here reads a test or val object.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from ..materials import resolved_form
from ..superquadric import PrimitiveSet
from . import guard
from .config import CHAMFER_SCALE
from .library.priors import role_of
from .splits import EVOLVE_DATA, LABEL_COLUMNS, LABELS_PATH, ROOT, load_objects

TEACHER_DIR = ROOT / "runs" / "evolve" / "teacher"
MATERIAL_CHECK_PATH = EVOLVE_DATA / "material_check.csv"
MATERIAL_CHECK_COLUMNS = ("obj_id", "category", "role", "parts", "material_form", "ok", "correct_material_form")
FACING_PATH = EVOLVE_DATA / "teacher_facing.json"
CHECK_SHARE = 0.2


def teacher_report(obj_id: str) -> dict | None:
    guard.assert_not_test(obj_id)
    p = TEACHER_DIR / obj_id / "report.json"
    return json.loads(p.read_text()) if p.exists() else None


def references_from(ps: PrimitiveSet) -> tuple[dict[str, int], dict[str, str], dict[str, list[str]]]:
    """(parts_ref, materials_ref, names by role) from a delivered decomposition.

    Roles that map to nothing ("other") are left out: they are not comparable
    across objects. A role's material is the most common material/form among
    its parts.
    """
    parts: Counter = Counter()
    mats: dict[str, Counter] = {}
    names: dict[str, list[str]] = {}
    for p in ps.primitives:
        role = role_of(p.name)
        if role == "other":
            continue
        parts[role] += 1
        names.setdefault(role, []).append(p.name)
        if p.material:
            f = resolved_form(p.material, p.form)
            mats.setdefault(role, Counter())[f"{p.material}/{f.name if f else ''}"] += 1
    materials = {r: c.most_common(1)[0][0] for r, c in mats.items()}
    return dict(parts), materials, names


def fill_auto_labels(seed: int = 0, labels_path: Path = LABELS_PATH) -> dict:
    """Write parts_ref / materials_ref for every train object with a teacher run
    (empty cells only), and draw the material spot-check sample."""
    train = load_objects("train")
    with labels_path.open() as fh:
        rows = list(csv.DictReader(fh))
    filled, check_rows, sampled = 0, [], []
    for r in rows:
        if r["obj_id"] not in train:
            continue
        rep = teacher_report(r["obj_id"])
        if rep is None:
            continue
        parts, materials, names = references_from(PrimitiveSet.from_dict(rep["final"]))
        if not r.get("parts_ref"):
            r["parts_ref"] = json.dumps(parts, sort_keys=True)
            filled += 1
        if not r.get("materials_ref"):
            r["materials_ref"] = json.dumps(materials, sort_keys=True)
    with labels_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=LABEL_COLUMNS)
        w.writeheader()
        w.writerows(rows)

    with_refs = sorted(r["obj_id"] for r in rows if r["obj_id"] in train and r.get("materials_ref"))
    rng = np.random.default_rng(seed)
    k = int(round(CHECK_SHARE * len(with_refs)))
    sampled = sorted(rng.choice(with_refs, size=k, replace=False).tolist()) if k else []
    by_id = {r["obj_id"]: r for r in rows}
    for oid in sampled:
        rep = teacher_report(oid)
        _, materials, names = references_from(PrimitiveSet.from_dict(rep["final"]))
        for role, mf in sorted(materials.items()):
            check_rows.append({"obj_id": oid, "category": by_id[oid]["category"], "role": role,
                               "parts": " ".join(names.get(role, [])), "material_form": mf,
                               "ok": "", "correct_material_form": ""})
    if not MATERIAL_CHECK_PATH.exists():  # never overwrite a check a human may have started
        with MATERIAL_CHECK_PATH.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=MATERIAL_CHECK_COLUMNS)
            w.writeheader()
            w.writerows(check_rows)
    return {"filled": filled, "with_materials": len(with_refs), "sampled": sampled,
            "check_rows": len(check_rows)}


def teacher_facing(path: Path = FACING_PATH) -> list[dict]:
    """One record per teacher result: which way it faces against ShapeNet's +X
    front and whether that can be trusted (``evaluator.facing``), under the
    benchmark alignment. ``verdict`` ignores the category whitelist, so it is
    what decides which categories join ``VERIFIED_FRONT``. Cached in ``path``."""
    from ..chamfer import feedback, load_gt, sample_primitives_labelled
    from .evaluator import facing, facing_verdict

    cached = {r["obj_id"]: r for r in json.loads(path.read_text())} if path.exists() else {}
    out = []
    for oid, o in sorted(load_objects("train").items()):
        rep = teacher_report(oid)
        if rep is None:
            continue
        if oid not in cached:
            ps = PrimitiveSet.from_dict(rep["final"])
            gt = load_gt(ROOT / o["npz"])
            _, xform = feedback(ps, gt, coarse=600, return_xform=True)
            face = facing(sample_primitives_labelled(ps)[0], gt, xform)
            verdict, why = facing_verdict(face)
            cached[oid] = {"obj_id": oid, "category": o["category"], **face,
                           "verdict": verdict, "why": why}
        out.append(cached[oid])
    path.write_text(json.dumps(out, indent=1))
    return out


def adjacent_gains() -> list[float]:
    """Every positive Chamfer/4 gain between consecutive teacher rounds."""
    gains = []
    for oid in load_objects("train"):
        rep = teacher_report(oid)
        if rep is None:
            continue
        cds = [(rd.get("metrics") or {}).get("chamfer", {}).get("chamfer_l1") for rd in rep["rounds"]]
        for a, b in zip(cds, cds[1:]):
            if a is not None and b is not None and a > b:
                gains.append((a - b) / CHAMFER_SCALE)
    return gains
