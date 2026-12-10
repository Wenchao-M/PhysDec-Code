"""Tapering, bending and tubes: known answers, and nothing changes when they are off."""

import math

import numpy as np
import pytest
from scipy.spatial import cKDTree

from physdec.physics import contact_components, convex_pieces
from physdec.prompts import SYSTEM, primitive_schema, system_prompt
from physdec.proposal import to_primitive_set
from physdec.superquadric import PrimitiveSet, Superquadric, recenter_and_scale

FLIP_Y = np.array([1.0, -1.0, 1.0])


def box(**kw):
    return Superquadric(size=(0.2, 0.2, 0.3), shape=(0.1, 0.1), **kw)


def rod(**kw):
    return Superquadric(size=(0.03, 0.03, 0.4), shape=(0.1, 1.0), **kw)


def tube(spine, **kw):
    return Superquadric(kind="tube", size=(0.03, 0.03, 0.1), shape=(0.5, 1.0), spine=spine, **kw)


STRAIGHT = ((0, 0, -0.3), (0, 0, -0.1), (0, 0, 0.1), (0, 0, 0.3))
ARCH = ((-0.3, 0, 0), (-0.25, 0, 0.4), (0.25, 0, 0.4), (0.3, 0, 0))


def test_defaults_leave_a_primitive_exactly_as_it_was():
    p = Superquadric(size=(0.1, 0.2, 0.3), shape=(0.4, 0.7), rotation_deg=(10, 20, 30), position=(0.1, 0, 0.2))
    assert not p.deformed and p.spine is None
    assert list(p.to_dict()) == ["name", "size", "shape", "rotation_deg", "position"]
    assert p.as_rigid() is p


def test_a_tapered_box_is_a_frustum():
    t = box(taper=(-0.5, -0.5))
    v, _ = t.mesh(24, 48)
    top, bottom = v[v[:, 2] > 0.29], v[v[:, 2] < -0.29]
    assert abs(top[:, 0]).max() == pytest.approx(0.1, abs=0.01)
    assert abs(bottom[:, 0]).max() == pytest.approx(0.3, abs=0.02)  # e = 0.1 still rounds the corner a little
    assert t.volume() / box().volume() == pytest.approx(1 + 0.5 ** 2 / 3, rel=0.02)
    assert np.median(t.inside_outside(v)) == pytest.approx(1.0, abs=0.01)


def test_a_bent_rod_follows_its_arc_and_keeps_its_volume():
    r = rod(bend_deg=90, bend_dir_deg=0)
    k = math.radians(90) / 0.8
    v, _ = r.mesh(24, 48)
    tip = v[v[:, 2] > v[:, 2].max() - 0.01].mean(axis=0)
    assert tip[0] == pytest.approx((1 - math.cos(k * 0.4)) / k, abs=0.03), "the ends swing toward +x"
    assert tip[2] == pytest.approx(math.sin(k * 0.4) / k, abs=0.02)
    assert r.volume() == pytest.approx(rod().volume(), rel=0.03)
    assert np.median(r.inside_outside(v)) == pytest.approx(1.0, abs=0.01)
    assert r.inside_outside(np.zeros((1, 3)))[0] < 1.0


def test_bending_along_another_axis_and_toward_another_side():
    plank = Superquadric(size=(0.05, 0.3, 0.02), shape=(0.1, 0.1), bend_deg=60, bend_dir_deg=90, deform_axis="y")
    v, _ = plank.mesh(24, 48)
    ends = v[np.abs(v[:, 1]) > np.abs(v[:, 1]).max() - 0.01]
    assert ends[:, 2].mean() > 0.04, "with deform axis y, 90 deg is toward +z, so the ends lift"
    assert Superquadric(size=(0.05, 0.3, 0.02), shape=(0.1, 0.1), bend_deg=-60, bend_dir_deg=270,
                        deform_axis="y").bend_dir_deg == pytest.approx(90.0)


@pytest.mark.parametrize("p", [
    Superquadric(size=(0.05, 0.3, 0.03), shape=(0.1, 0.1), bend_deg=60, deform_axis="y", taper=(0.2, 0.0),
                 position=(0, 0.2, 0), rotation_deg=(5, 10, 15)),
    rod(bend_deg=70, bend_dir_deg=40, taper=(0.3, -0.2), position=(0.1, 0.15, 0)),
    tube(ARCH, position=(0, 0.2, 0)),
])
def test_mirroring_reflects_the_deformed_shape(p):
    v, _ = p.mesh(32, 64)
    vm, _ = p.mirror_y().mesh(32, 64)
    assert cKDTree(vm).query(v * FLIP_Y)[0].mean() < 2e-3


def test_a_straight_round_tube_is_a_cylinder():
    t = tube(STRAIGHT)
    assert t.size[2] == pytest.approx(0.3)
    assert t.volume() == pytest.approx(math.pi * 0.03 ** 2 * 0.6, rel=0.03)


def test_a_curved_tube_contains_its_spine_and_ends_at_its_caps():
    t = tube(ARCH, position=(0.1, 0.0, 0.1))
    v, _ = t.mesh(32, 32)
    assert np.median(t.inside_outside(v)) == pytest.approx(1.0, abs=0.01)
    spine = t._spine_at(np.linspace(0.02, 0.98, 25))[0] + t.t
    assert (t.inside_outside(spine) < 1.0).all()
    start = np.asarray(ARCH[0]) + t.t
    assert t.inside_outside((start + np.array([-0.05, 0, -0.05]))[None])[0] > 1.0, "nothing beyond the cap"


def test_a_tube_round_trips_through_json_in_object_coordinates():
    t = tube(ARCH, position=(0.1, 0.0, 0.1), taper=(0.3, 0.0), material="metal", form="tube")
    d = t.to_dict()
    assert d["kind"] == "tube" and "position" not in d and "size" not in d
    assert d["spine"][0] == pytest.approx([-0.2, 0.0, 0.1])
    back = Superquadric.from_dict(d)
    assert np.abs(back.mesh(16, 16)[0] - t.mesh(16, 16)[0]).max() < 1e-3
    assert back.to_dict() == d


def test_normalising_and_moving_a_set_scales_and_turns_its_tubes():
    ps = PrimitiveSet([box(), tube(ARCH, position=(0.5, 0, 0))])
    out = recenter_and_scale(ps)
    v, _, _ = out.mesh(16, 32)
    assert np.linalg.norm(v - (v.min(0) + v.max(0)) / 2, axis=1).max() == pytest.approx(0.5, abs=0.02)
    t = ps.primitives[1]
    turned = t.transformed(scale=2.0, yaw_deg=90.0)
    yaw = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    assert cKDTree(turned.mesh(24, 24)[0]).query(2 * t.mesh(24, 24)[0] @ yaw.T)[0].max() < 1e-6


def test_bent_parts_and_tubes_reach_the_simulator_in_convex_pieces():
    assert len(convex_pieces(rod(bend_deg=90))) >= 6
    assert len(convex_pieces(tube(ARCH))) >= 10
    assert len(convex_pieces(box(taper=(-0.3, -0.3)))) == 1, "a tapered box is still convex"


def test_a_tube_joining_two_blocks_makes_one_piece():
    a = Superquadric(size=(0.08, 0.08, 0.08), shape=(0.1, 0.1), position=(-0.3, 0, 0))
    b = Superquadric(size=(0.08, 0.08, 0.08), shape=(0.1, 0.1), position=(0.3, 0, 0))
    bridge = tube(((-0.28, 0, 0), (-0.1, 0, 0.25), (0.1, 0, 0.25), (0.28, 0, 0)))
    labels, _, _ = contact_components(PrimitiveSet([a, b, bridge]))
    assert labels.max() == 0
    labels, _, _ = contact_components(PrimitiveSet([a, b]))
    assert labels.max() == 1


def test_an_arch_stands_on_its_two_feet():
    pytest.importorskip("mujoco")
    from physdec.physics import simulate

    res = simulate(PrimitiveSet([tube(((-0.3, 0, -0.2), (-0.25, 0, 0.3), (0.25, 0, 0.3), (0.3, 0, -0.2)),
                                      material="metal", form="solid")]), expect_standing=True)
    assert res.max_tilt_deg < 10


def test_as_rigid_replaces_a_tube_by_a_cylinder_along_its_chord():
    r = tube(ARCH, position=(0.1, 0.0, 0.1)).as_rigid()
    assert r.kind == "ellipsoid" and r.spine is None
    v, _ = r.mesh(24, 48)
    assert v[:, 0].min() == pytest.approx(-0.2, abs=0.005) and v[:, 0].max() == pytest.approx(0.4, abs=0.005)
    assert not rod(bend_deg=40).as_rigid().deformed


def test_the_prompt_offers_the_extras_only_when_asked():
    assert system_prompt() == SYSTEM
    ext = system_prompt(extended=True)
    assert "# Tapering, bending, tubes and rings" in ext and "cannot taper asymmetrically" not in ext
    assert ext.index("# Tapering, bending, tubes and rings") < ext.index("# Symmetry")
    plain, both = primitive_schema(), primitive_schema(extended=True)
    assert len(plain["primitives"]) == 1 and "taper" not in plain["primitives"][0]
    assert both["primitives"][1]["kind"] == "'tube'" and "taper" in both["primitives"][0]


def test_volunteered_extras_are_stripped_unless_offered():
    payload = {"primitives": [
        {"name": "arm", "kind": "tube", "spine": [list(p) for p in ARCH], "profile": [0.03, 0.03], "roundness": 1},
        {"name": "shade", "size": [0.1, 0.1, 0.1], "shape": [0.1, 1.0], "position": [0, 0, 0.4], "taper": [-0.3, -0.3]},
    ]}
    off = to_primitive_set(payload, {}, 14)
    on = to_primitive_set(payload, {}, 14, extended=True)
    assert {p.kind for p in off.primitives} == {"ellipsoid"} and not any(p.deformed for p in off.primitives)
    assert {p.kind for p in on.primitives} == {"tube", "ellipsoid"} and any(p.deformed for p in on.primitives)


def test_an_offline_agent_run_with_the_extras(tmp_path):
    from pathlib import Path

    from physdec.agent import PrimitiveAgent
    from physdec.evolve import splits
    from physdec.llm import OfflineClient

    if not splits.pool_available():
        pytest.skip("needs the downloaded object pool (scripts/fetch_objects.py --manifest data/evolve/splits_sf.json)")
    obj = next(iter(splits.load_objects("train").values()))
    image = Path(__file__).resolve().parents[1] / obj["image"]
    agent = PrimitiveAgent(OfflineClient(), refine_rounds=1, extended_primitives=True, logger=None,
                           assets_dir=tmp_path)
    assert "# Tapering, bending, tubes and rings" in agent.system
    assert agent.run(image, tmp_path).best is not None
