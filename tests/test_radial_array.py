"""Radial arrays: one written part, n copies in the geometry, one part again when written back."""

import json
import math
from dataclasses import replace

import numpy as np

from physdec.prompts import primitive_schema, system_prompt
from physdec.proposal import to_primitive_set
from physdec.superquadric import PrimitiveSet, recenter_and_scale, symmetry_error

ARM = {"name": "arm", "size": [0.12, 0.02, 0.02], "shape": [0.5, 0.5], "rotation_deg": [0, 0, 0],
       "position": [0.3, 0.1, 0.2], "repeat": {"count": 6, "center": [0.1, 0.1]}}
TUBE = {"name": "curl", "kind": "tube", "spine": [[0.15, 0.0, 0.0], [0.25, 0.0, -0.08], [0.35, 0.0, -0.05],
                                                  [0.4, 0.0, 0.05]],
        "profile": [0.01, 0.01], "repeat": {"count": 4}}
STEM = {"name": "stem", "size": [0.03, 0.03, 0.4], "shape": [0.1, 1.0], "rotation_deg": [0, 0, 0],
        "position": [0.1, 0.1, 0.0]}


def test_a_ring_is_n_copies_evenly_round_the_axis():
    ps = PrimitiveSet.from_dict({"primitives": [STEM, ARM]})
    copies = [p for p in ps.primitives if p.array is not None]
    assert len(ps) == 7 and len(copies) == 6
    angles = sorted(math.degrees(math.atan2(p.position[1] - 0.1, p.position[0] - 0.1)) % 360 for p in copies)
    assert np.allclose(angles, [0, 60, 120, 180, 240, 300], atol=1e-6)
    assert all(abs(p.position[2] - 0.2) < 1e-9 for p in copies)
    # each copy is turned with its position, so an arm keeps pointing away from the axis
    assert all(abs(math.degrees(math.atan2(p.R[1, 0], p.R[0, 0])) % 360 - a) < 1e-6 or
               abs(math.degrees(math.atan2(p.R[1, 0], p.R[0, 0])) % 360 - a) > 359.99
               for p, a in zip(copies, [0, 60, 120, 180, 240, 300]))


def test_a_ring_is_written_back_as_the_one_part_the_model_wrote():
    ps = PrimitiveSet.from_dict({"primitives": [STEM, ARM]})
    out = ps.to_dict()["primitives"]
    assert len(out) == 2 and ps.n_written == 2
    assert out[1]["repeat"] == {"count": 6, "center": [0.1, 0.1]} and out[1]["position"] == [0.3, 0.1, 0.2]
    assert len(PrimitiveSet.from_dict(ps.to_dict())) == 7


def test_without_rings_the_written_form_is_unchanged():
    ps = PrimitiveSet.from_dict({"primitives": [STEM, {**ARM, "repeat": None}]})
    assert ps.to_dict()["primitives"] == [p.to_dict() for p in ps.primitives]
    assert ps.n_written == len(ps) == 2


def test_a_tube_ring_turns_its_spine():
    ps = PrimitiveSet.from_dict({"primitives": [TUBE]})
    spines = [np.asarray(p.spine) @ p.R.T + p.t for p in ps.primitives]
    turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    assert np.allclose(spines[1], spines[0] @ turn.T, atol=1e-9)
    assert ps.to_dict()["primitives"][0]["spine"] == TUBE["spine"]


def test_normalising_moves_the_axis_with_the_parts():
    ps = recenter_and_scale(PrimitiveSet.from_dict({"primitives": [STEM, ARM]}))
    again = PrimitiveSet.from_dict(json.loads(json.dumps(ps.to_dict())))
    a = np.array([p.position for p in ps.primitives])
    b = np.array([p.position for p in again.primitives])
    assert np.allclose(a, b, atol=2e-4), "re-expanding the written ring reproduces every copy"


def test_a_ring_missing_a_copy_is_written_copy_by_copy():
    ps = PrimitiveSet.from_dict({"primitives": [ARM]})
    ps = replace(ps, primitives=ps.primitives[:-1])
    out = ps.to_dict()["primitives"]
    assert len(out) == 5 and not any("repeat" in d for d in out)


def test_ring_copies_are_not_asked_for_mirror_twins():
    ps = PrimitiveSet.from_dict({"primitives": [{**ARM, "repeat": {"count": 5, "center": [0.1, 0.1]}}]})
    assert symmetry_error(ps) == 0.0
    m = ps.primitives[0].mirror_y()
    assert m.array[3:] == (0.1, -0.1)


def test_the_budget_counts_a_ring_once_and_plain_runs_drop_it():
    payload = {"primitives": [STEM, {**ARM, "repeat": {"count": 12, "center": [0.1, 0.1]}}]}
    ext = to_primitive_set(payload, {}, max_primitives=2, extended=True)
    assert ext.n_written == 2 and len(ext) == 13
    plain = to_primitive_set(payload, {}, max_primitives=2, extended=False)
    assert len(plain) == 2 and all(p.array is None for p in plain.primitives)
    one = to_primitive_set(payload, {}, max_primitives=1, extended=True)
    assert one.n_written == 1


def test_the_prompt_offers_rings_only_with_the_extras():
    assert '"repeat"' not in system_prompt() and '"repeat"' in system_prompt(extended=True)
    assert "repeat" not in primitive_schema()["primitives"][0]
    ext = primitive_schema(extended=True)["primitives"]
    assert "repeat" in ext[0] and "repeat" in ext[1]
