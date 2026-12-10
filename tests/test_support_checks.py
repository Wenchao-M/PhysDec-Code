"""Known-answer checks for the support-specific physics tests.

Each test is put the case it exists to catch next to the case it must let
through: a phone that lies flat and one that rocks, a sconce with a mounting
plate and one touching the wall at a point, an aircraft balanced left and right
and one with a heavier wing or an engine joined to nothing.
"""

import numpy as np
import pytest

from physdec.superquadric import PrimitiveSet
from physdec.support_checks import check_for, hang_test, rest_check, support_check, wall_check

mujoco = pytest.importorskip("mujoco", reason="physics verifier is optional")


def parts(*prims):
    return PrimitiveSet.from_dict({"primitives": list(prims)})


def part(name, size, pos, material="plastic", form="solid", shape=(0.2, 0.2)):
    return {"name": name, "size": list(size), "shape": list(shape), "position": list(pos),
            "material": material, "form": form}


SLAB = part("body", (0.012, 0.08, 0.16), (0.0, 0.0, 0.0))
BUMP_BACK = part("bump_back", (0.03, 0.03, 0.03), (-0.04, 0.05, 0.12), "metal", shape=(1.0, 1.0))
BUMP_FRONT = part("bump_front", (0.03, 0.03, 0.03), (0.04, -0.05, -0.12), "metal", shape=(1.0, 1.0))


@pytest.mark.parametrize("support,category,test", [
    ("free_standing", "chair", "stand"), ("lies_flat", "phone", "rest"), ("handheld", "rifle", "rest"),
    ("wall_mounted", "sconce", "wall"), ("airborne_or_afloat", "sailboat", "hang"),
    ("airborne_or_afloat", "airliner", "hang"), ("ceiling_hung", "chandelier", "hang"), ("", "chair", "stand"),
])
def test_each_support_gets_its_own_test(support, category, test):
    assert check_for(support, category) == test


def test_a_flat_phone_lies_still():
    r = rest_check(parts(SLAB))
    assert r.ok, r.reason


def test_a_bump_on_one_face_is_forgiven_by_the_other():
    """A phone with a camera bump lies on its screen; that is how it is put down."""
    r = rest_check(parts(SLAB, BUMP_BACK))
    assert r.ok and r.detail["pose"] == "front down", r.detail
    assert r.detail["poses"]["back down"]["moved"]


def test_a_phone_labelled_handheld_is_not_stood_on_its_edge():
    """Handheld and lies-flat share one test: the phone passes lying on its back."""
    r = support_check(parts(SLAB), "handheld", "telephone")
    assert r.ok and r.detail["pose"] in ("back down", "front down"), r.detail


def test_off_centre_bumps_on_every_face_rock_it_over():
    """Bumps on back and front alone are not enough: on its side, they widen its footing."""
    side_bumps = [part(n, (0.03, 0.03, 0.03), pos, "metal", shape=(1.0, 1.0))
                  for n, pos in (("bump_left", (0.0, 0.1, -0.12)), ("bump_right", (0.0, -0.1, 0.12)))]
    r = rest_check(parts(SLAB, BUMP_BACK, BUMP_FRONT, *side_bumps))
    assert r.ok is False, r.detail


def test_a_wall_screen_sits_flat_against_the_wall():
    r = wall_check(parts(part("screen", (0.02, 0.5, 0.3), (0, 0, 0), form="shell", shape=(0.1, 0.1))))
    assert r.ok and r.detail["contact_share"] > 0.9, r.detail


def test_a_sconce_needs_a_face_not_a_point_at_the_wall():
    shade = part("shade", (0.12, 0.12, 0.1), (0.05, 0, 0.05), "fabric", "shell", (1.0, 1.0))
    plate = part("plate", (0.008, 0.05, 0.08), (-0.2, 0, 0), "metal", shape=(0.1, 0.1))
    arm_tube = part("arm", (0.1, 0.01, 0.01), (-0.1, 0, 0), "metal", "tube", (0.1, 1.0))
    arm_round = part("arm", (0.1, 0.01, 0.01), (-0.1, 0, 0), "metal", shape=(1.0, 1.0))
    assert wall_check(parts(plate, arm_tube, shade)).ok
    point = wall_check(parts(arm_round, shade))
    assert point.ok is False and point.detail["contact_share"] < 0.01, point.detail


FUSELAGE = part("fuselage", (0.5, 0.06, 0.06), (0, 0, 0), "metal", "shell", (1.0, 1.0))
LEFT_WING = part("left_wing", (0.12, 0.3, 0.01), (0, 0.3, 0), "metal", "shell")
RIGHT_WING = part("right_wing", (0.12, 0.3, 0.01), (0, -0.3, 0), "metal", "shell")


def test_a_balanced_aircraft_hangs_level():
    r = support_check(parts(FUSELAGE, LEFT_WING, RIGHT_WING), "airborne_or_afloat", "airliner")
    assert r.test == "hang" and r.ok, r.reason
    assert abs(r.detail["tilt_deg"]) < 0.1


def test_a_heavier_wing_swings_down_to_where_the_centre_of_mass_says():
    """The simulated hang must match the angle the centre of mass predicts."""
    heavy = dict(RIGHT_WING, form="tube")  # 1200 kg/m^3 against the left wing's 200
    r = hang_test(parts(FUSELAGE, LEFT_WING, heavy)).check
    assert r.ok is False and r.detail["heavy_side"] == "right", r.detail
    assert r.detail["tilt_deg"] == pytest.approx(r.detail["expected_tilt_deg"], abs=0.2)
    assert r.detail["tilt_deg"] > 5.0  # turned about +X: the right side goes down


def test_the_rod_meets_the_body_under_the_hinge_not_the_height_of_the_fin():
    fin = part("fin", (0.05, 0.01, 0.12), (-0.45, 0.0, 0.15), "metal", "shell")
    res = hang_test(parts(FUSELAGE, LEFT_WING, RIGHT_WING, fin), record_every=1.0)
    top = res.attach[0] - res.frames[0][0][1]   # back in the object's own frame, at rest
    assert top[2] == pytest.approx(0.06, abs=0.003), top  # the top of the fuselage, not the fin's 0.27
    assert np.allclose(top[:2], res.pivot[:2] - res.frames[0][0][1][:2]), top  # straight under the hinge


def test_a_part_joined_to_nothing_falls_away():
    engine = part("engine", (0.05, 0.03, 0.03), (0.1, 0.3, -0.12), "metal", "solid", (1.0, 1.0))
    res = hang_test(parts(FUSELAGE, LEFT_WING, RIGHT_WING, engine), record_every=1.0)
    assert res.check.ok is False and res.check.detail["loose_parts"] == ["engine"], res.check.detail
    start, end = res.frames[0][3][1][2], res.frames[-1][3][1][2]
    assert start - end > 0.2, (start, end)  # it fell, while the hinged body stayed put
    assert abs(res.frames[-1][0][1][2] - res.frames[0][0][1][2]) < 1e-3


def test_the_loop_gives_an_object_that_is_not_dropped_its_support_test(tmp_path):
    """In the loop, the analysis's support picks the test evaluation gives: a sconce
    meeting the wall at a point fails it and is vetoed; a standing object keeps the
    drop test alone."""
    import numpy as np

    from physdec.agent import PrimitiveAgent, Round
    from physdec.llm import OfflineClient

    agent = PrimitiveAgent(OfflineClient(), refine_rounds=0, resolution=64, logger=None, assets_dir=tmp_path)
    mask = np.ones((64, 64), dtype=bool)
    shade = part("shade", (0.12, 0.12, 0.1), (0.05, 0, 0.05), "fabric", "shell", (1.0, 1.0))
    plate = part("plate", (0.008, 0.05, 0.08), (-0.2, 0, 0), "metal", shape=(0.1, 0.1))
    arm_tube = part("arm", (0.1, 0.01, 0.01), (-0.1, 0, 0), "metal", "tube", (0.1, 1.0))
    arm_round = part("arm", (0.1, 0.01, 0.01), (-0.1, 0, 0), "metal", shape=(1.0, 1.0))
    for prims, ok in (((plate, arm_tube, shade), True), ((arm_round, shade), False)):
        ps = parts(*prims)
        _, m = agent._score(ps, {}, mask, expect_standing=False, support="wall_mounted")
        assert m["support_check"]["test"] == "wall" and m["support_check"]["ok"] is ok, m["support_check"]
        assert Round(0, ps, m, 0.0).stands_up is ok
    _, m = agent._score(parts(SLAB), {}, mask, expect_standing=True, support="free_standing")
    assert "support_check" not in m


def test_the_critique_explains_the_support_check_only_when_there_is_one():
    from physdec.prompts import critique_prompt

    metrics = {"connected_pieces": 1, "chamfer": {"chamfer_l1": 1.0}}
    check = {"test": "hang", "ok": False, "reason": "1 part(s) joined to nothing fall away: engine"}
    without = critique_prompt(1, 3, {"primitives": []}, metrics, 14)
    shown = critique_prompt(1, 3, {"primitives": []}, {**metrics, "support_check": check}, 14)
    assert "'support_check'" not in without and "hang level" not in without
    assert "in 'support_check'" in shown and "hang level" in shown
