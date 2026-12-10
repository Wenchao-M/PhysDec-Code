"""Known-answer checks for the physics verifier.

A verifier that reports confidently and wrongly is worse than no verifier, and
this one has two ways to be quietly wrong: the contact solver can manufacture
movement in a decomposition that is actually fine, or the convex decomposition
can hand MuJoCo a different shape from the one the model asked for. The toroid
is the sharp case for the second -- its convex hull is a solid disc, so a
careless implementation simulates a plate where the model specified a ring.
"""

import numpy as np
import pytest

from physdec.physics import (
    GROUND_TOL,
    QUIET,
    PhysicsUnavailable,
    ground_clearance,
    contact_components,
    convex_pieces,
    simulate,
)
from physdec.superquadric import PrimitiveSet, Superquadric

mujoco = pytest.importorskip("mujoco", reason="physics verifier is optional")


def box(name, size, pos, **kw):
    return Superquadric(name=name, size=size, shape=(0.2, 0.2),
                        rotation_deg=(0, 0, 0), position=pos, **kw)


def stool(short_leg=None):
    """A four-legged stool, optionally with one leg shortened."""
    def part(name, size, pos):
        return Superquadric(name=name, size=size, shape=(0.15, 0.15),
                            rotation_deg=(0, 0, 0), position=pos)

    s, full = 0.22, 0.20
    prims = [part("seat", (0.30, 0.30, 0.04), (0.0, 0.0, 0.40))]
    for name, x, y in (("leg_fl", s, s), ("leg_fr", s, -s),
                       ("leg_bl", -s, s), ("leg_br", -s, -s)):
        L = short_leg if (name == "leg_br" and short_leg) else full
        prims.append(part(name, (0.03, 0.03, L), (x, y, 0.40 - L)))
    return PrimitiveSet(primitives=prims, category="stool")


def test_a_short_leg_is_caught_even_though_nothing_falls():
    """Three good legs hold the stool up, so the drop test sees nothing.

    Welding the parts is the right model -- what we want to know is whether the
    assembly stands -- but it means there is no relative motion to observe, and
    a tripod is perfectly stable. A leg that does not reach the floor is still a
    real error, and clearance is the only thing that notices it.
    """
    good = simulate(stool())
    assert good.max_drop < QUIET, "a symmetric stool must stand"
    assert not good.uneven_footing, good.uneven_footing
    assert len(good.to_dict()["parts_on_the_ground"]) == 4

    short = simulate(stool(short_leg=0.14))
    assert short.max_drop < QUIET, "it still stands, on the other three legs"
    assert short.n_components == 1, "and the short leg is still attached"
    assert [n for n, _ in short.uneven_footing] == ["leg_br"]
    d = short.to_dict()
    assert sorted(d["parts_on_the_ground"]) == ["leg_bl", "leg_fl", "leg_fr"]
    assert d["parts_just_off_the_ground"][0]["name"] == "leg_br"
    assert d["parts_just_off_the_ground"][0]["clearance"] > GROUND_TOL


def test_ground_clearance_needs_no_simulator():
    """It reads the resting pose, so it must survive without MuJoCo.

    Connectivity was deliberately kept outside `simulate` for this reason and
    clearance belongs outside it for the same one: neither touches the solver,
    and losing a geometric check because an optional physics engine is absent
    would be a silly way to lose it.
    """
    import builtins

    ps = stool(short_leg=0.14)
    clear, uneven = ground_clearance(ps)
    assert [n for n, _ in uneven] == ["leg_br"]

    real_import = builtins.__import__

    def no_mujoco(name, *a, **kw):
        if name == "mujoco":
            raise ImportError("hidden for this test")
        return real_import(name, *a, **kw)

    builtins.__import__ = no_mujoco
    try:
        with pytest.raises(PhysicsUnavailable):
            simulate(ps)
        again, uneven_again = ground_clearance(ps)
    finally:
        builtins.__import__ = real_import

    assert again == clear and uneven_again == uneven, "must not depend on mujoco"


def test_objects_that_do_not_stand_are_not_asked_to():
    """A rifle toppling says nothing about its decomposition, so it is withheld.

    The drop test fired on 100% of rounds for airplanes, rifles, phones and wall
    lamps. Connectivity still applies to them, and is still reported.
    """
    d = simulate(stool(), expect_standing=False).to_dict()
    assert d["connected_pieces"] == 1 and "widest_gap" in d
    for withheld in ("max_part_movement", "max_tilt_deg", "parts_that_moved",
                     "parts_on_the_ground", "parts_just_off_the_ground"):
        assert withheld not in d, withheld
    assert "does not stand on a floor" in d["note"]


def test_a_stool_whose_legs_all_lean_one_way_falls_over():
    """Clearance and the drop test catch different faults, so keep both.

    Here every leg reaches the floor, so clearance is clean -- but the centre of
    mass is outside them and the thing topples.
    """
    def part(name, size, pos):
        return Superquadric(name=name, size=size, shape=(0.15, 0.15),
                            rotation_deg=(0, 0, 0), position=pos)

    prims = [part("seat", (0.30, 0.30, 0.04), (0.0, 0.0, 0.40))]
    for name, x, y in (("leg_fl", 0.22, 0.22), ("leg_fr", 0.22, -0.22),
                       ("leg_bl", 0.10, 0.22), ("leg_br", 0.10, -0.22)):
        prims.append(part(name, (0.03, 0.03, 0.20), (x, y, 0.20)))
    r = simulate(PrimitiveSet(primitives=prims, category="stool"))
    assert not r.uneven_footing, "every leg does reach the floor"
    assert r.max_drop > 0.1 and r.max_tilt_deg > 20, (r.max_drop, r.max_tilt_deg)


def test_a_box_standing_on_the_plane_does_not_move():
    """The noise floor. Everything else is measured against this."""
    r = simulate(PrimitiveSet(primitives=[box("slab", (0.3, 0.3, 0.1), (0, 0, 0))]))
    assert r.n_components == 1
    assert r.settled
    assert r.max_drop < QUIET
    assert r.plausible


def test_parts_that_touch_are_welded_into_one_body():
    """Joint overlap is allowed by design, so touching parts must not be treated
    as separate objects resting on each other -- that would read the overlap as
    interpenetration and fling them apart."""
    ps = PrimitiveSet(primitives=[box("base", (0.3, 0.3, 0.1), (0, 0, 0)),
                                  box("top", (0.2, 0.2, 0.1), (0, 0, 0.18))])
    labels, gap, _ = contact_components(ps)
    assert len(set(labels.tolist())) == 1
    assert gap == 0.0
    r = simulate(ps)
    assert r.n_components == 1
    assert r.max_drop < QUIET
    assert r.plausible


def test_a_plate_sunk_into_the_middle_of_a_long_beam_is_attached():
    """A boxy exponent bunches a mesh's vertices at the ends of a long beam, so
    no vertex of the beam lies under a seat at its middle and no vertex of the
    seat lies inside the beam. The vertex test called such a bench's middle seats
    floating (sf_bench_12); the overlap they share must count."""
    beam = Superquadric(name="beam", size=(0.016, 0.016, 0.47), shape=(0.1, 1.0),
                        rotation_deg=(90, 0, 0), position=(-0.017, 0.0, -0.018))
    seat = Superquadric(name="seat", size=(0.092, 0.082, 0.008), shape=(0.1, 0.1),
                        rotation_deg=(0, 0, 0), position=(0.017, 0.0, 0.001))
    labels, gap, _ = contact_components(PrimitiveSet(primitives=[beam, seat]))
    assert len(set(labels.tolist())) == 1
    assert gap == 0.0

    lifted = Superquadric(name="seat", size=(0.092, 0.082, 0.008), shape=(0.1, 0.1),
                          rotation_deg=(0, 0, 0), position=(0.017, 0.0, 0.06))
    labels, gap, _ = contact_components(PrimitiveSet(primitives=[beam, lifted]))
    assert len(set(labels.tolist())) == 2, "a seat clear of the beam is still apart"


def test_a_floating_part_is_detected_and_falls():
    ps = PrimitiveSet(primitives=[box("base", (0.3, 0.3, 0.1), (0, 0, 0)),
                                  box("floater", (0.2, 0.2, 0.1), (0, 0, 0.9))])
    r = simulate(ps)
    assert r.n_components == 2
    assert not r.plausible
    moved = {p.name: p.drop for p in r.parts}
    assert moved["floater"] > 0.4
    assert moved["base"] < QUIET
    assert not next(p for p in r.parts if p.name == "floater").supported


def test_a_toroids_convex_pieces_do_not_plug_its_hole():
    """Cheap geometric guard, no simulation: no piece may straddle the axis."""
    ring = Superquadric(name="ring", size=(0.4, 0.4, 0.1), shape=(1.0, 1.0),
                        rotation_deg=(0, 0, 0), position=(0, 0, 0),
                        kind="toroid", hole=3.0)
    pieces = convex_pieces(ring)
    assert len(pieces) > 1, "a single hull would fill the hole in"
    for chunk in pieces:
        # every wedge sits off to one side; none is centred on the axis
        assert np.linalg.norm(chunk.mean(axis=0)[:2]) > 1e-3


def test_the_hole_in_a_toroid_survives_into_the_simulation():
    """The end-to-end version: a ball above the hole must fall through it."""
    ring = Superquadric(name="ring", size=(0.4, 0.4, 0.1), shape=(1.0, 1.0),
                        rotation_deg=(0, 0, 0), position=(0, 0, 0),
                        kind="toroid", hole=3.0)
    ball = Superquadric(name="ball", size=(0.06, 0.06, 0.06), shape=(1.0, 1.0),
                        rotation_deg=(0, 0, 0), position=(0, 0, 0.6))
    solid = Superquadric(name="plate", size=(0.4, 0.4, 0.1), shape=(0.2, 0.2),
                         rotation_deg=(0, 0, 0), position=(0, 0, 0))

    through = {p.name: p.drop for p in simulate(
        PrimitiveSet(primitives=[ring, ball])).parts}["ball"]
    stopped = {p.name: p.drop for p in simulate(
        PrimitiveSet(primitives=[solid, ball])).parts}["ball"]
    # Falling to the floor is a longer trip than landing on the lid.
    assert through > stopped + 0.05


def test_a_convex_primitive_needs_exactly_one_hull():
    p = box("plain", (0.2, 0.3, 0.1), (0, 0, 0))
    assert len(convex_pieces(p)) == 1


@pytest.mark.parametrize("kind,extra", [("toroid", {"hole": 2.5}),
                                        ("hyperboloid1", {"waist": 0.35}),
                                        ("hyperboloid2", {"waist": 0.5})])
def test_every_non_convex_family_is_split_up(kind, extra):
    p = Superquadric(name="x", size=(0.3, 0.3, 0.2), shape=(0.6, 0.8),
                     rotation_deg=(0, 0, 0), position=(0, 0, 0), kind=kind, **extra)
    pieces = convex_pieces(p)
    assert len(pieces) > 1
    assert all(len(c) >= 4 for c in pieces), "a hull needs four points"


def test_an_empty_decomposition_is_handled():
    r = simulate(PrimitiveSet(primitives=[]))
    assert r.n_components == 0
    assert r.settled


def test_the_report_names_the_parts_that_moved():
    ps = PrimitiveSet(primitives=[box("base", (0.3, 0.3, 0.1), (0, 0, 0)),
                                  box("floater", (0.2, 0.2, 0.1), (0, 0, 0.9))])
    d = simulate(ps).to_dict()
    assert d["connected_pieces"] == 2
    assert d["widest_gap"] > 0
    assert d["parts_that_moved"][0]["name"] == "floater"
