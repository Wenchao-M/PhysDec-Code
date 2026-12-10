"""Category templates backing the ``offline`` test double.

These are hand-written decompositions used only when no model is reachable, so
that the loop, renderer, scoring and file I/O can be exercised end to end. They
are fixed shapes, not inferences from the image: an offline run tells you the
plumbing works, nothing more.
"""

from __future__ import annotations

import json
import re
from typing import Any, Sequence


def _p(name, size, shape, position, rotation=(0, 0, 0), **extra) -> dict[str, Any]:
    return {
        "name": name,
        "size": list(size),
        "shape": list(shape),
        "rotation_deg": list(rotation),
        "position": list(position),
        **extra,
    }


_WOOD = {"material": "wood", "form": "solid"}

CHAIR = [
    _p("seat", (0.22, 0.22, 0.03), (0.15, 0.15), (0.0, 0.0, 0.02), **_WOOD),
    _p("backrest", (0.03, 0.22, 0.22), (0.15, 0.15), (-0.19, 0.0, 0.23), **_WOOD),
    _p("leg_front_left", (0.02, 0.02, 0.24), (0.2, 0.2), (0.18, 0.18, -0.24), **_WOOD),
    _p("leg_front_right", (0.02, 0.02, 0.24), (0.2, 0.2), (0.18, -0.18, -0.24), **_WOOD),
    _p("leg_back_left", (0.02, 0.02, 0.24), (0.2, 0.2), (-0.18, 0.18, -0.24), **_WOOD),
    _p("leg_back_right", (0.02, 0.02, 0.24), (0.2, 0.2), (-0.18, -0.18, -0.24), **_WOOD),
]

TABLE = [
    _p("top", (0.34, 0.24, 0.02), (0.12, 0.12), (0.0, 0.0, 0.22)),
    _p("leg_front_left", (0.02, 0.02, 0.21), (0.2, 0.2), (0.30, 0.20, -0.01)),
    _p("leg_front_right", (0.02, 0.02, 0.21), (0.2, 0.2), (0.30, -0.20, -0.01)),
    _p("leg_back_left", (0.02, 0.02, 0.21), (0.2, 0.2), (-0.30, 0.20, -0.01)),
    _p("leg_back_right", (0.02, 0.02, 0.21), (0.2, 0.2), (-0.30, -0.20, -0.01)),
]

SOFA = [
    _p("seat", (0.20, 0.36, 0.06), (0.2, 0.2), (0.0, 0.0, -0.05)),
    _p("back", (0.05, 0.36, 0.18), (0.25, 0.25), (-0.17, 0.0, 0.14)),
    _p("arm_left", (0.20, 0.05, 0.12), (0.3, 0.3), (0.0, 0.33, 0.08)),
    _p("arm_right", (0.20, 0.05, 0.12), (0.3, 0.3), (0.0, -0.33, 0.08)),
    _p("base", (0.20, 0.36, 0.05), (0.15, 0.15), (0.0, 0.0, -0.15)),
]

AIRPLANE = [
    _p("fuselage", (0.44, 0.05, 0.05), (0.4, 1.0), (0.0, 0.0, 0.0)),
    _p("wing_left", (0.10, 0.34, 0.012), (0.15, 0.6), (-0.02, 0.30, 0.0)),
    _p("wing_right", (0.10, 0.34, 0.012), (0.15, 0.6), (-0.02, -0.30, 0.0)),
    _p("tail_fin", (0.07, 0.012, 0.10), (0.2, 0.3), (-0.38, 0.0, 0.10)),
    _p("tailplane_left", (0.05, 0.11, 0.01), (0.15, 0.5), (-0.38, 0.10, 0.02)),
    _p("tailplane_right", (0.05, 0.11, 0.01), (0.15, 0.5), (-0.38, -0.10, 0.02)),
]

CAR = [
    _p("body", (0.40, 0.17, 0.10), (0.3, 0.35), (0.0, 0.0, -0.02)),
    _p("cabin", (0.18, 0.15, 0.08), (0.35, 0.35), (-0.05, 0.0, 0.13)),
    _p("wheel_front_left", (0.08, 0.03, 0.08), (0.9, 0.15), (0.24, 0.17, -0.16)),
    _p("wheel_front_right", (0.08, 0.03, 0.08), (0.9, 0.15), (0.24, -0.17, -0.16)),
    _p("wheel_back_left", (0.08, 0.03, 0.08), (0.9, 0.15), (-0.24, 0.17, -0.16)),
    _p("wheel_back_right", (0.08, 0.03, 0.08), (0.9, 0.15), (-0.24, -0.17, -0.16)),
]

LAMP = [
    _p("base", (0.14, 0.14, 0.02), (0.15, 1.0), (0.0, 0.0, -0.42),
       material="metal", form="solid"),
    _p("stem", (0.02, 0.02, 0.28), (0.15, 1.0), (0.0, 0.0, -0.12),
       material="metal", form="tube"),
    _p("shade", (0.18, 0.18, 0.14), (0.35, 1.0), (0.0, 0.0, 0.28),
       material="fabric", form="shell", color="#e8dcc0"),
]

CABINET = [
    _p("body", (0.18, 0.30, 0.42), (0.12, 0.12), (0.0, 0.0, 0.0)),
    _p("door_left", (0.02, 0.14, 0.38), (0.12, 0.12), (0.19, 0.15, 0.0)),
    _p("door_right", (0.02, 0.14, 0.38), (0.12, 0.12), (0.19, -0.15, 0.0)),
]

GENERIC = [
    _p("body", (0.28, 0.28, 0.28), (0.3, 0.3), (0.0, 0.0, 0.0)),
]

TEMPLATES: dict[str, list[dict[str, Any]]] = {
    "chair": CHAIR, "bench": SOFA, "sofa": SOFA, "table": TABLE, "desk": TABLE,
    "airplane": AIRPLANE, "aeroplane": AIRPLANE, "plane": AIRPLANE,
    "car": CAR, "vehicle": CAR, "lamp": LAMP, "cabinet": CABINET,
    "display": CABINET, "monitor": CABINET, "loudspeaker": CABINET,
    "watercraft": CAR, "boat": CAR, "rifle": AIRPLANE, "telephone": CABINET,
}


def template_for(category: str) -> list[dict[str, Any]]:
    key = (category or "").strip().lower()
    for name, prims in TEMPLATES.items():
        if name in key:
            return [dict(p) for p in prims]
    return [dict(p) for p in GENERIC]


_STUB_SCENE_OBJECTS = [
    ("sofa", "sofa", (60, 250, 420, 520)),
    ("coffee_table", "table", (380, 330, 620, 470)),
    ("armchair", "chair", (620, 280, 840, 500)),
    ("floor_lamp", "lamp", (840, 120, 960, 480)),
]


def offline_response(system: str, turns: Sequence[Any], call_index: int) -> str:
    """Produce a schema-valid response for whichever stage is being asked."""
    last = turns[-1].text if turns else ""

    # -- quality judge (vlm_eval.py); a critique quotes its grade back, so not that
    if '"major_parts"' in last and "Refinement round" not in last:
        crit = {"evidence": "offline", "score": 2}
        return json.dumps({"major_parts": ["body"], **{k: crit for k in (
            "proportions", "placement", "inventory", "part_shape", "identity", "structure", "materials")},
            "orientation": "unsure"})
    if "pairwise_winner" in last:
        return json.dumps({"pairwise_winner": "tie", "margin": "slight", "reason": "offline"})
    if "overall_score" in last:
        return json.dumps({"overall_score": 5, "shape_proportions": 3, "parts": 3, "placement_structure": 3,
                           "materials": 3, "main_problem": "offline"})

    # -- evaluation judge (evolve/judge.py) -------------------------------------
    if "orientation_consistent" in last:
        return json.dumps({"orientation_consistent": True, "missing_parts": [],
                           "extra_part_colors": [], "material_mismatch_colors": [],
                           "on_ground": True})

    # -- scene stages ------------------------------------------------------
    if "Identify the individual objects" in last:
        return json.dumps(
            {
                "scene_type": "living room",
                "camera": {"height_m": 1.4, "pitch_deg": -5, "horizontal_fov_deg": 90},
                "objects": [
                    {
                        "name": n,
                        "category": c,
                        "bbox": list(b),
                        # an octagon inscribed in the box, standing in for a trace
                        "outline": [
                            [b[0] + fx * (b[2] - b[0]), b[1] + fy * (b[3] - b[1])]
                            for fx, fy in ((0.3, 0.0), (0.7, 0.0), (1.0, 0.3), (1.0, 0.7),
                                           (0.7, 1.0), (0.3, 1.0), (0.0, 0.7), (0.0, 0.3))
                        ],
                        "occluded": False,
                        "note": "offline stub",
                    }
                    for n, c, b in _STUB_SCENE_OBJECTS
                ],
            }
        )

    if "place them in the scene frame" in last or "Scene refinement round" in last:
        # Object names appear alongside "category", part names do not.
        names = re.findall(r'"name"\s*:\s*"([^"]+)",\s*\n?\s*"category"', last)
        seen = list(dict.fromkeys(names)) or [n for n, _, _ in _STUB_SCENE_OBJECTS]
        placements = []
        for i, name in enumerate(seen):
            placements.append(
                {
                    "name": name,
                    "position": [round(-1.2 + 0.9 * i, 2), round(2.6 + 0.4 * i, 2), -1.0],
                    "size_m": 1.2,
                    "yaw_deg": 0.0,
                }
            )
        payload = {
            "floor_z": -1.4,
            "room": {"width_m": 5.0, "depth_m": 5.0, "height_m": 2.6},
            "reasoning": "offline stub layout",
            "placements": placements,
        }
        if "Scene refinement round" in last:
            payload["critique"] = "offline stub: no visual comparison performed"
            payload["done"] = True
        return json.dumps(payload)

    # -- object stages -----------------------------------------------------
    if "inventory its parts" in last:
        return json.dumps(
            {
                "category": "chair",
                "camera": {"azimuth_deg": 35.0, "elevation_deg": 15.0, "confidence": 0.3},
                "up_axis_note": "offline stub: no image was inspected",
                "proportions": {"extent_x": 0.6, "extent_y": 0.6, "extent_z": 1.0},
                "symmetry": "bilateral_xz",
                "parts": [{"name": "body", "description": "stub", "count": 1, "visible": True}],
            }
        )

    category = "chair"
    m = re.search(r'"category"\s*:\s*"([^"]+)"', last)
    if m:
        category = m.group(1)

    prims = template_for(category)
    if "Refinement round" in last:
        # Pretend to converge: shrink slightly each round so the loop's
        # best-iteration bookkeeping has something to chew on.
        factor = max(0.9, 1.0 - 0.02 * call_index)
        for p in prims:
            p["size"] = [round(v * factor, 4) for v in p["size"]]
        return json.dumps(
            {
                "critique": "offline stub: no visual comparison performed",
                "done": call_index >= 3,
                "category": category,
                "reasoning": "offline template",
                "primitives": prims,
            }
        )

    return json.dumps(
        {"category": category, "reasoning": "offline template", "primitives": prims}
    )
