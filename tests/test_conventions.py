"""Guard the frame conventions the prompts promise the model.

An earlier revision of ``prompts.SYSTEM`` described the ``front`` and ``left``
views mirrored. Nothing crashed; the agent just quietly swapped left and right
on every asymmetric object and then "corrected" correct geometry during
refinement. These tests pin the renderer's actual behaviour against the text.
"""

from __future__ import annotations

import numpy as np
import pytest

from physdec import prompts
from physdec.render import CANONICAL_VIEWS, Camera, render, render_views
from physdec.superquadric import (
    PrimitiveSet,
    Superquadric,
    enforce_symmetry,
    euler_to_matrix,
    matrix_to_euler,
    recenter_and_scale,
    symmetry_error,
)

CORE = Superquadric(name="core", size=(0.10, 0.10, 0.10), shape=(0.1, 0.1))
ARM_LEFT = Superquadric(name="left", size=(0.05, 0.25, 0.05), shape=(0.1, 0.1),
                        position=(0.0, 0.30, 0.0))
ARM_FRONT = Superquadric(name="front", size=(0.25, 0.05, 0.05), shape=(0.1, 0.1),
                         position=(0.30, 0.0, 0.0))
ARM_TOP = Superquadric(name="top", size=(0.05, 0.05, 0.25), shape=(0.1, 0.1),
                       position=(0.0, 0.0, 0.30))

PROBE = PrimitiveSet(primitives=[CORE, ARM_LEFT, ARM_FRONT, ARM_TOP])
LEFT_ID, FRONT_ID, TOP_ID = 1, 2, 3


def _centroid(view, prim_id: int) -> tuple[float, float]:
    """Normalised (x, y) centroid of one primitive in a render; y grows downward."""
    ys, xs = np.nonzero(view.prim_id == prim_id)
    assert len(xs) > 0, f"primitive {prim_id} is not visible"
    h, w = view.prim_id.shape
    return float(xs.mean() / w), float(ys.mean() / h)


@pytest.fixture(scope="module")
def views():
    return render_views(PROBE, CANONICAL_VIEWS, resolution=200)


def test_front_view_puts_object_left_on_screen_right(views):
    """Facing the object, its +Y (left) side appears on screen-right."""
    x, _ = _centroid(views["front"], LEFT_ID)
    assert x > 0.6
    assert "Screen-right is +Y" in prompts.SYSTEM


def test_left_view_puts_object_front_on_screen_left(views):
    """Standing on +Y, the object's front (+X) falls to screen-left."""
    x, _ = _centroid(views["left"], FRONT_ID)
    assert x < 0.4
    assert "Screen-right is -X" in prompts.SYSTEM


def test_top_view_puts_object_front_up_and_left_on_screen_left(views):
    x_front, y_front = _centroid(views["top"], FRONT_ID)
    x_left, _ = _centroid(views["top"], LEFT_ID)
    assert y_front < 0.4, "object's front should be toward the top of the page"
    assert x_left < 0.4, "object's left (+Y) should be on screen-left, i.e. right is -Y"
    assert "Screen-right is -Y" in prompts.SYSTEM
    assert "Screen-up is +X" in prompts.SYSTEM


def test_up_is_up_in_every_side_view(views):
    for name in ("front", "left", "three-quarter"):
        _, y = _centroid(views[name], TOP_ID)
        assert y < 0.4, f"+Z should render toward the top of the {name} view"


def test_three_quarter_is_front_left_above(views):
    x_front, _ = _centroid(views["three-quarter"], FRONT_ID)
    x_left, _ = _centroid(views["three-quarter"], LEFT_ID)
    assert x_front < x_left, "front should sit left of the object's left side"


def test_positive_roll_turns_object_clockwise():
    """The +Z arm should swing toward screen-right as roll goes positive."""
    def top_arm_x(roll: float) -> float:
        cam = Camera.from_spherical(0, 0, orthographic=True, resolution=200, roll_deg=roll)
        return _centroid(render(PROBE, cam), TOP_ID)[0]

    assert top_arm_x(0.0) == pytest.approx(0.5, abs=0.03)
    assert top_arm_x(30.0) > 0.55
    assert top_arm_x(-30.0) < 0.45


# -- parameter semantics ---------------------------------------------------


def test_exponents_match_documented_shapes():
    """[0.1,0.1] fills its box like a cuboid; [1,1] is an ellipsoid, so smaller."""
    def occupancy(e1: float, e2: float) -> float:
        sq = Superquadric(size=(0.3, 0.3, 0.3), shape=(e1, e2))
        return sq.volume() / (2 * 0.3) ** 3

    assert occupancy(0.1, 0.1) > 0.93, "near-zero exponents should fill the box"
    assert 0.45 < occupancy(1.0, 1.0) < 0.58, "ellipsoid is pi/6 ~ 0.524 of its box"
    assert occupancy(1.0, 1.0) > occupancy(1.8, 1.8), "higher exponents pinch inward"


def test_cylinder_has_circular_cross_section():
    """[e1=0.1, e2=1.0] is documented as a cylinder: round in local XY, flat ends."""
    sq = Superquadric(size=(0.2, 0.2, 0.3), shape=(0.1, 1.0))
    pts = sq.sample_surface(3000, np.random.default_rng(0))
    wall = pts[np.abs(pts[:, 2]) < 0.15]
    radius = np.linalg.norm(wall[:, :2], axis=1)
    assert radius.std() < 0.02, "cross-section should be a circle of constant radius"
    assert np.abs(pts[:, 2]).max() == pytest.approx(0.3, abs=0.01)


def test_size_is_half_extent():
    sq = Superquadric(size=(0.2, 0.1, 0.05), shape=(0.1, 0.1))
    verts, _ = sq.mesh(24, 48)
    extent = verts.max(axis=0) - verts.min(axis=0)
    np.testing.assert_allclose(extent, (0.4, 0.2, 0.1), atol=0.01)


def test_radial_distance_vanishes_on_the_surface():
    sq = Superquadric(size=(0.2, 0.13, 0.31), shape=(0.4, 0.7),
                      rotation_deg=(12, -30, 45), position=(0.1, -0.05, 0.2))
    pts = sq.sample_surface(500, np.random.default_rng(1))
    assert np.abs(sq.radial_distance(pts)).max() < 1e-6
    assert np.allclose(sq.inside_outside(pts), 1.0, atol=1e-6)


def test_inside_outside_separates_interior_from_exterior():
    sq = Superquadric(size=(0.2, 0.2, 0.2), shape=(0.3, 0.3), position=(0.1, 0.0, 0.0))
    assert sq.inside_outside(np.array([[0.1, 0.0, 0.0]]))[0] < 1.0
    assert sq.inside_outside(np.array([[0.9, 0.0, 0.0]]))[0] > 1.0


# -- symmetry --------------------------------------------------------------


def test_euler_roundtrip():
    for angles in [(0, 0, 0), (15, -30, 45), (-80, 12, 170)]:
        R = euler_to_matrix(*angles)
        np.testing.assert_allclose(euler_to_matrix(*matrix_to_euler(R)), R, atol=1e-9)


def test_mirror_negates_x_and_z_rotation_but_not_y():
    """The rule the system prompt states, checked against the actual reflection."""
    sq = Superquadric(size=(0.06, 0.26, 0.02), shape=(0.15, 0.6),
                      rotation_deg=(10, 20, 25), position=(0.0, 0.25, 0.1))
    m = sq.mirror_y()
    assert m.rotation_deg == (-10, 20, -25)
    assert m.position == (0.0, -0.25, 0.1)

    # And the geometry really is the reflection of the original.
    pts = sq.sample_surface(600, np.random.default_rng(2))
    reflected = pts * np.array([1.0, -1.0, 1.0])
    assert np.abs(m.radial_distance(reflected)).max() < 1e-6


def test_mirror_rule_is_stated_in_the_prompt():
    text = prompts.SYSTEM
    assert "negate rotation rx and rz" in text
    assert "KEEP rotation ry" in text


def test_symmetry_error_is_zero_for_a_correctly_mirrored_pair():
    left = Superquadric(name="left_wing", size=(0.06, 0.26, 0.02), shape=(0.15, 0.6),
                        rotation_deg=(0, 0, 25), position=(0.0, 0.25, 0.0))
    good = PrimitiveSet(primitives=[CORE, left, left.mirror_y()])
    assert symmetry_error(good) < 1e-9


def test_symmetry_error_catches_position_only_mirroring():
    """The failure mode the metric exists for: right spot, wrong orientation."""
    left = Superquadric(name="left_wing", size=(0.06, 0.26, 0.02), shape=(0.15, 0.6),
                        rotation_deg=(0, 0, 25), position=(0.0, 0.25, 0.0))
    naive = Superquadric(name="right_wing", size=left.size, shape=left.shape,
                         rotation_deg=left.rotation_deg, position=(0.0, -0.25, 0.0))
    assert naive.rotation_deg != left.mirror_y().rotation_deg
    assert symmetry_error(PrimitiveSet(primitives=[CORE, left, naive])) > 0.01


def test_enforce_symmetry_pairs_up_near_mirrors():
    left = Superquadric(name="left_leg", size=(0.02, 0.02, 0.2), shape=(0.2, 0.2),
                        position=(0.0, 0.18, -0.2))
    sloppy = Superquadric(name="right_leg", size=(0.021, 0.019, 0.205), shape=(0.2, 0.2),
                          position=(0.004, -0.171, -0.196))
    fixed = enforce_symmetry(PrimitiveSet(primitives=[CORE, left, sloppy]))
    assert len(fixed) == 3
    assert symmetry_error(fixed) < 1e-9


# -- normalisation ---------------------------------------------------------


def test_recenter_and_scale_fits_the_half_unit_sphere():
    tiny = PrimitiveSet(
        primitives=[
            Superquadric(size=(0.02, 0.02, 0.02), shape=(0.1, 0.1), position=(3.0, 3.0, 3.0)),
            Superquadric(size=(0.01, 0.01, 0.05), shape=(0.1, 0.1), position=(3.1, 3.0, 3.0)),
        ]
    )
    fixed = recenter_and_scale(tiny)
    verts, _, _ = fixed.mesh(10, 20)
    centre = (verts.min(axis=0) + verts.max(axis=0)) / 2
    assert np.linalg.norm(centre) < 1e-6
    assert np.linalg.norm(verts - centre, axis=1).max() == pytest.approx(0.5, abs=1e-6)


def test_recenter_preserves_relative_proportions():
    ps = PrimitiveSet(
        primitives=[
            Superquadric(size=(0.4, 0.4, 0.05), shape=(0.1, 0.1), position=(0, 0, 0)),
            Superquadric(size=(0.05, 0.05, 0.3), shape=(0.1, 0.1), position=(0, 0, -0.3)),
        ]
    )
    before = ps.primitives[0].volume() / ps.primitives[1].volume()
    after_set = recenter_and_scale(ps)
    after = after_set.primitives[0].volume() / after_set.primitives[1].volume()
    assert after == pytest.approx(before, rel=1e-9)


# -- projection ------------------------------------------------------------
# `fov_deg` used to be applied to both screen axes with no aspect correction,
# so non-square frames got non-square pixels. Every render in the object
# pipeline is square, which hid it completely; the scene renders are 640x363.


BALL = PrimitiveSet(primitives=[Superquadric(size=(0.5, 0.5, 0.5), shape=(1.0, 1.0))])


def _span(cam: Camera) -> tuple[float, float]:
    """Width and height of a rendered ball's ink, in pixels."""
    v = render(BALL, cam, n_eta=48, n_omega=96)
    ys, xs = np.nonzero(v.mask)
    return float(xs.max() - xs.min()), float(ys.max() - ys.min())


@pytest.mark.parametrize("orthographic", [False, True])
def test_pixels_are_square_on_a_wide_frame(orthographic: bool) -> None:
    """A sphere must render as a circle whatever the frame's aspect ratio."""
    cam = Camera.from_spherical(0, 0, distance=3.0, orthographic=orthographic,
                                ortho_scale=1.0)
    cam.width, cam.height = 640, 360
    w, h = _span(cam)
    assert w == pytest.approx(h, rel=0.03), f"sphere renders {w:.0f}x{h:.0f} px, not round"


def test_vertical_fov_is_the_one_that_is_honoured() -> None:
    """fov_deg is documented as vertical, which is what Replica intrinsics give us."""
    cam = Camera.from_spherical(0, 0, distance=3.0, fov_deg=60.0)
    cam.width, cam.height = 800, 400
    _, h = _span(cam)
    # A radius-0.5 ball at 3 m has a tangent cone of half-angle asin(0.5/3).
    # A pinhole is linear in tangent, not in angle, so compare tangents.
    expected = np.tan(np.arcsin(0.5 / 3.0)) / np.tan(np.radians(30.0)) * 400
    assert h == pytest.approx(expected, rel=0.02)


# -- scene frame -----------------------------------------------------------


# -- objective ---------------------------------------------------------------


def test_joint_interpenetration_is_free_as_the_prompt_promises() -> None:
    """`prompts.SYSTEM` says overlap at joints is not penalised; the score must agree.

    Charging from zero quietly preferred decompositions whose parts floated
    apart from each other over ones that were properly joined.
    """
    from physdec.agent import OVERLAP_FREE, W_OVERLAP

    assert "not penalised" in prompts.SYSTEM
    charge = lambda o: W_OVERLAP * max(0.0, o - OVERLAP_FREE)  # noqa: E731
    # observed joint overlap on the objects run so far
    for joint in (0.000, 0.003, 0.021, 0.039):
        assert charge(joint) == 0.0, f"joints at {joint} should cost nothing"
    # a redundant primitive stacked on another still costs
    assert charge(0.40) > 0.05


def test_one_silhouette_prefers_the_wrong_depth_and_two_do_not() -> None:
    """The single-view objective is not merely blind to depth, it is biased.

    A monitor reconstructed as a narrow column scored IoU 0.862, among the best
    of 26 objects, while its Chamfer was more than twice a single bounding
    ellipsoid's. Edge on, a column and a panel have the same outline, and the
    pose search maximises over viewpoint -- so it finds the angle that hides
    the error. Replayed on shapes whose answer is known, the wrong one wins.
    """
    from physdec.imaging import best_pose_iou, best_pose_iou_multi
    from physdec.render import render_views

    def block(sy, name):
        return PrimitiveSet(primitives=[Superquadric(
            name=name, size=(0.08, sy, 0.50), shape=(0.2, 0.2),
            rotation_deg=(0.0, 0.0, 0.0), position=(0.0, 0.0, 0.0))])

    panel, stick = block(0.30, "panel"), block(0.09, "stick")
    shots = render_views(panel, {"hide": (90.0, 0.0), "reveal": (0.0, 0.0)}, resolution=200)
    hide, reveal = shots["hide"].mask, shots["reveal"].mask

    # one photograph, taken edge on: the wrong shape is preferred
    assert best_pose_iou(hide, stick)[0] > best_pose_iou(hide, panel)[0]

    # two photographs explained by one orientation: the ordering is restored
    both = lambda ps: best_pose_iou_multi(  # noqa: E731
        [(hide, 0.0, 0.0), (reveal, -90.0, 0.0)], ps)
    iou_panel, _, _, _ = both(panel)
    iou_stick, _, _, per_stick = both(stick)
    assert iou_panel > iou_stick + 0.2, (iou_panel, iou_stick)
    # and it fails on the view it cannot fake, not on the one it can
    assert per_stick[0] > 0.9 and per_stick[1] < 0.5, per_stick


def test_a_floating_part_cannot_be_bought_back_with_a_better_silhouette() -> None:
    """Connectivity must outrank the silhouette gain a model can realistically win.

    Reporting the split without scoring it lost every conflict. On the round
    table the model closed a three-piece decomposition to two, saw IoU fall
    0.493 -> 0.479, and reverted in as many words. Replay that trade: the
    connected round has to win despite the lower IoU.
    """
    from physdec.agent import W_COUNT, W_SPLIT

    score = lambda iou, n, pieces: iou - W_COUNT * n - W_SPLIT * (pieces - 1)  # noqa: E731

    assert score(0.479, 6, 1) > score(0.493, 6, 2), \
        "reconnecting must beat the 0.014 iou it cost on the round table"
    # and the incentive has to survive a whole round's worth of progress
    assert score(0.479, 6, 1) > score(0.479 + 0.04, 6, 2)
    # but not be so blunt that it overrides a decomposition that is simply better
    assert score(0.70, 8, 1) > score(0.64, 10, 1)

    # The model only reacts to what it is told. If connectivity is charged but
    # the critique still describes it as merely reported, the two disagree and
    # the model will trade it away again.
    text = prompts.critique_prompt(
        iteration=1,
        max_iterations=3,
        current={"primitives": []},
        metrics={"iou": 0.5, "connected_pieces": 2, "widest_gap": 0.08},
        max_primitives=12,
    )
    assert "connected_pieces" in text
    assert "SCORED" in text, "the critique must say connectivity costs score"

    silent = prompts.critique_prompt(
        iteration=1,
        max_iterations=3,
        current={"primitives": []},
        metrics={"iou": 0.5},
        max_primitives=12,
        physics_feedback=False,
    )
    assert "connected_pieces" not in silent
    assert "physics" not in silent
    assert "SCORED" not in silent
    from physdec.agent import PrimitiveAgent
    shown = PrimitiveAgent._model_facing_metrics(
        {"iou": 0.5, "connected_pieces": 2, "physics": {"max_part_movement": 1.0},
         "note": "iou: good. connected_pieces: hidden."},
        physics_feedback=False,
    )
    assert "connected_pieces" not in shown and "physics" not in shown
    assert "connected_pieces" not in shown.get("note", "")

    standing = "Only 'free_standing' objects are checked for whether they stand up."
    assert standing in prompts.analyze_prompt()
    assert standing not in prompts.analyze_prompt(physics_feedback=False)


def test_teacher_critique_never_mentions_iou() -> None:
    """Scored against ground truth, the round's shape term is Chamfer, so the
    critique must not steer by silhouette IoU: no IoU numbers, no IoU in the
    wording, and the progress line compares chamfer_l1. Without ground truth
    nothing changes."""
    import re

    from physdec.agent import PrimitiveAgent

    def measured(iou: float, l1: float) -> dict:
        return {"iou": iou, "iou_per_view": [iou, iou], "iou_at_your_camera": iou, "overlap": 0.1,
                "best_pose": {"azimuth_deg": 30.0, "elevation_deg": 15.0}, "azimuth_off_by_deg": 2.0,
                "connected_pieces": 1, "widest_gap": 0.0, "note": "iou: ...", "chamfer": {"chamfer_l1": l1}}

    # IoU fell while Chamfer improved: the old critique called this round WORSE.
    before = PrimitiveAgent._model_facing_metrics(measured(0.79, 2.40), physics_feedback=True, gt=True)
    after = PrimitiveAgent._model_facing_metrics(measured(0.73, 2.10), physics_feedback=True, gt=True)
    assert not after.keys() & {"iou", "iou_per_view", "iou_at_your_camera"}
    assert {"best_pose", "azimuth_off_by_deg", "connected_pieces", "chamfer"} <= after.keys()
    for camera in (True, False):
        text = prompts.critique_prompt(2, 3, {"primitives": []}, after, 12, previous=before, known_camera=camera)
        assert re.search(r"\biou", text, re.IGNORECASE) is None
        assert "chamfer_l1 from 2.400 to 2.100, so it IMPROVED" in text

    plain = measured(0.79, 2.40)
    assert PrimitiveAgent._model_facing_metrics(plain, physics_feedback=True) is plain
    text = prompts.critique_prompt(2, 3, {"primitives": []}, {"iou": 0.73}, 12, previous={"iou": 0.79})
    assert "IoU from 0.790 to 0.730" in text


def test_e1_tapers_a_blade_and_e2_does_not() -> None:
    """A fin's visible chord-by-height profile is governed by e1.

    The prompt describes e2 as the local-XY cross-section, which is correct but
    easy to misapply: for a blade standing along local Z the outline you see is
    in XZ, so reaching for e2 to taper it does nothing.
    """
    def tip_chord(e1: float, e2: float) -> float:
        blade = Superquadric(size=(0.30, 0.02, 0.40), shape=(e1, e2))
        xs = np.linspace(0, 0.45, 1500)
        z = 0.95 * 0.40
        pts = np.stack([xs, np.zeros_like(xs), np.full_like(xs, z)], axis=1)
        return xs[blade.inside_outside(pts) <= 1.0].max() / 0.30

    assert tip_chord(0.15, 0.6) > 0.9, "low e1 should keep full chord to the tip"
    assert tip_chord(0.90, 0.6) < 0.5, "high e1 should taper the blade"
    assert tip_chord(0.15, 0.6) == pytest.approx(tip_chord(0.15, 1.6), abs=0.02), \
        "e2 must not change a blade's profile"
    assert "governed by e1" in prompts.SYSTEM


def test_shape_score_does_not_depend_on_the_camera_guess() -> None:
    """IoU must judge the decomposition, not the model's viewpoint estimate.

    Scoring in the model's own guessed pose made three near-identical chairs
    score 0.63, 0.58 and 0.35 purely because they read the azimuth as 15, 35
    and -40 degrees. The camera estimate never reaches the output, so it must
    not move the shape term.
    """
    from physdec.imaging import aligned_iou, best_pose_iou

    ps = PrimitiveSet([
        Superquadric(size=(0.30, 0.12, 0.05), shape=(0.2, 0.2), position=(0, 0, 0.20)),
        Superquadric(size=(0.05, 0.05, 0.20), shape=(0.2, 1.0), position=(0, 0, 0.0)),
    ])
    truth = render_views(ps, {"v": (28.0, 16.0)}, resolution=200)["v"].mask

    iou, az, _ = best_pose_iou(truth, ps)
    # the search grid is coarse on purpose, so it lands near the pose, not on it
    assert iou > 0.85, "a set scored against its own render should nearly match"
    assert abs((az - 28.0 + 180) % 360 - 180) < 25, f"recovered azimuth {az} is far off"

    # The same shape photographed from a quite different angle. Judged in the
    # wrong pose it looks much worse; judged on shape it must score the same.
    wrong = render_views(ps, {"v": (-115.0, 40.0)}, resolution=200)["v"].mask
    assert aligned_iou(truth, wrong) < iou - 0.1, "test is vacuous if the poses agree"
    assert best_pose_iou(wrong, ps)[0] == pytest.approx(iou, abs=0.05)


def test_a_rotated_tube_points_along_x_only_if_its_length_is_in_size_z() -> None:
    """The 90-degree tube rule is only half a rule without the size that goes with it.

    Given `rotation_deg = [0, 90, 0]` a model that also puts the length in
    size[0] gets a part pointing straight down. Two of the thirteen ShapeNet
    categories failed exactly this way -- the airplane's fuselage and engines
    and the rifle's barrel and scope all stood on end.
    """
    long_in_z = Superquadric(size=(0.06, 0.06, 0.48), shape=(0.3, 1.0),
                             rotation_deg=(0, 90, 0))
    long_in_x = Superquadric(size=(0.48, 0.06, 0.06), shape=(0.3, 1.0),
                             rotation_deg=(0, 90, 0))

    def long_axis(p: Superquadric) -> np.ndarray:
        return euler_to_matrix(*p.rotation_deg) @ np.eye(3)[int(np.argmax(p.size))]

    assert long_axis(long_in_z) == pytest.approx([1, 0, 0], abs=1e-6), "should aim at +X"
    assert long_axis(long_in_x) == pytest.approx([0, 0, -1], abs=1e-6), "aims straight down"
    assert "size [r, r, half_length]" in prompts.SYSTEM
    assert "straight DOWN" in prompts.SYSTEM


# -- Barr's other three superquadric families ------------------------------


@pytest.mark.parametrize("kind", ["ellipsoid", "toroid", "hyperboloid1", "hyperboloid2"])
def test_every_family_satisfies_its_own_inside_outside_function(kind):
    """The meshed surface must be exactly the f = 1 level set of its family.

    This is the check that catches an algebra slip between the parametric form
    and the implicit one. It caught a real one: the two-sheet hyperboloid takes
    the waist normalisation twice in x and once in y, and dividing by it once
    in both put f nowhere near 1.
    """
    from physdec.superquadric import Superquadric

    sq = Superquadric(size=(0.3, 0.2, 0.25), shape=(0.6, 0.7), kind=kind)
    verts, _ = sq.mesh(40, 80)
    on_surface = verts[: 40 * 80]
    f = sq.inside_outside(on_surface)
    f = f[np.isfinite(f)]
    assert f.mean() == pytest.approx(1.0, abs=1e-6)
    assert f.std() < 1e-6


@pytest.mark.parametrize("kind", ["ellipsoid", "toroid", "hyperboloid1", "hyperboloid2"])
def test_size_means_bounding_box_half_extent_in_every_family(kind):
    """One invariant has to survive across all four families, and this is it.

    Barr's hyperboloids are unbounded and his supertoroid spans ``1 + alpha``
    times its semi-axis, so each family is renormalised. Without that the
    prompts would need four different explanations of ``size`` and the scene
    layout could not reason about extents at all.
    """
    from physdec.superquadric import Superquadric

    size = (0.3, 0.2, 0.25)
    sq = Superquadric(size=size, shape=(0.6, 0.7), kind=kind)
    verts, _ = sq.mesh(40, 80)
    assert np.abs(verts).max(axis=0) == pytest.approx(np.array(size), rel=1e-3)


def test_a_supertoroid_actually_has_a_hole_through_it():
    """The whole reason the family is here: a superellipsoid cannot be hollow.

    A boat hull and a solid block have the same silhouette, so this cannot be
    checked by the pipeline's own metric -- it has to be asserted directly.
    """
    from physdec.render import render_views
    from physdec.superquadric import PrimitiveSet, Superquadric

    donut = Superquadric(size=(0.3, 0.3, 0.08), shape=(1.0, 1.0), kind="toroid", hole=3.0)
    solid = Superquadric(size=(0.3, 0.3, 0.08), shape=(1.0, 1.0))
    for sq, expect_hole in ((donut, True), (solid, False)):
        mask = render_views(PrimitiveSet([sq]), {"top": (0.0, 89.0)}, resolution=200)["top"].mask
        h, w = mask.shape
        assert bool(mask[h // 2, w // 2]) is not expect_hole
    assert donut.inside_outside(np.zeros((1, 3)))[0] > 1.0


def test_truncated_hyperboloids_are_capped_and_do_not_occupy_infinite_z():
    """Barr's hyperboloids run to infinity; ours are cut and closed.

    Two failures are guarded here. An uncapped hourglass viewed end-on reads as
    a ring, and the silhouette score would happily believe it. And an implicit
    function that ignores the truncation would claim the whole column of space
    above the shape, which would wreck the overlap penalty.
    """
    from physdec.render import render_views
    from physdec.superquadric import PrimitiveSet, Superquadric

    sq = Superquadric(size=(0.3, 0.2, 0.25), shape=(0.6, 0.7), kind="hyperboloid1", waist=0.3)
    mask = render_views(PrimitiveSet([sq]), {"top": (0.0, 89.0)}, resolution=200)["top"].mask
    h, w = mask.shape
    assert bool(mask[h // 2, w // 2]), "end cap missing: the solid reads as a tube"
    far = np.array([[0.0, 0.0, 5.0], [0.0, 0.0, -5.0]])
    assert np.all(np.isinf(sq.inside_outside(far)))


@pytest.mark.parametrize("kind", ["ellipsoid", "toroid", "hyperboloid1", "hyperboloid2"])
def test_family_survives_serialisation_mirroring_and_placement(kind):
    """``kind`` and its extra parameter have to ride along with the geometry.

    Dropping them anywhere turns the primitive silently back into an ellipsoid,
    which is the kind of bug that shows up as a mysteriously worse score three
    refinement rounds later rather than as an exception.
    """
    from physdec.superquadric import Superquadric

    sq = Superquadric(
        size=(0.3, 0.2, 0.25), shape=(0.6, 0.7), kind=kind, hole=3.0, waist=0.3, name="left_part"
    )
    for made in (
        Superquadric.from_dict(sq.to_dict()),
        sq.mirror_y(),
        sq.transformed(scale=2.0, yaw_deg=30.0, translation=(1.0, 0.0, 0.0)),
    ):
        assert made.kind == kind
        if kind == "toroid":
            assert made.hole == pytest.approx(sq.hole)
        elif kind.startswith("hyperboloid"):
            assert made.waist == pytest.approx(sq.waist)


def test_an_ellipsoid_still_serialises_exactly_as_it_did_before():
    """Adding three fields must not rewrite every existing run's JSON."""
    from physdec.superquadric import Superquadric

    d = Superquadric(size=(0.3, 0.2, 0.25), shape=(0.6, 0.7)).to_dict()
    assert set(d) == {"name", "size", "shape", "rotation_deg", "position"}


def test_an_unknown_family_degrades_to_an_ellipsoid():
    """A typo from the model should not raise from inside a render loop."""
    from physdec.superquadric import Superquadric

    assert Superquadric(kind="supertoroid").kind == "ellipsoid"
    assert Superquadric.from_dict({"size": [0.2, 0.2, 0.2], "kind": "blob"}).kind == "ellipsoid"


def test_the_family_survives_the_whole_agent_post_processing_path():
    """Every proposal is normalised before it is scored, and that path lost it.

    ``recenter_and_scale`` rebuilt each primitive by listing fields, so a
    proposed toroid arrived at the renderer as an ellipsoid. Nothing raised.
    The model saw a hull with no hole, wrote "the toroid 'kind' on the hull was
    dropped" in its own critique, and spent the remaining rounds working around
    a bug. An earlier version of this test only covered from_dict, mirror_y and
    transformed -- the three call sites I thought of -- so it exercises the real
    pipeline entry point instead.
    """
    from physdec.superquadric import (
        PrimitiveSet,
        enforce_symmetry,
        merge_duplicates,
        recenter_and_scale,
    )

    payload = {
        "category": "boat",
        "primitives": [
            {"name": "hull", "size": [0.4, 0.18, 0.12], "shape": [0.4, 1.0],
             "position": [0, 0, 0], "kind": "toroid", "hole": 1.8},
            {"name": "mast", "size": [0.02, 0.02, 0.3], "shape": [0.2, 1.0],
             "position": [0, 0, 0.3], "kind": "hyperboloid1", "waist": 0.4},
            {"name": "float_left", "size": [0.05, 0.05, 0.3], "shape": [0.2, 1.0],
             "position": [0.0, 0.22, 0.0]},
            {"name": "float_right", "size": [0.05, 0.05, 0.3], "shape": [0.2, 1.0],
             "position": [0.0, -0.22, 0.0]},
        ],
    }
    ps = PrimitiveSet.from_dict(payload)
    assert [p.kind for p in ps.primitives][:2] == ["toroid", "hyperboloid1"]

    for step in (recenter_and_scale, merge_duplicates, enforce_symmetry):
        ps = step(ps)
        by_name = {p.name: p for p in ps.primitives}
        assert by_name["hull"].kind == "toroid", f"{step.__name__} dropped the toroid"
        assert by_name["hull"].hole == pytest.approx(1.8), f"{step.__name__} reset hole"
        assert by_name["mast"].kind == "hyperboloid1", f"{step.__name__} dropped the hyperboloid"
        assert by_name["mast"].waist == pytest.approx(0.4), f"{step.__name__} reset waist"


def test_symmetry_averaging_refuses_to_pair_across_families():
    """A toroid and an ellipsoid are not mirror twins, whatever their poses.

    ``replace`` starts from the left-hand primitive, so without this guard an
    ellipsoid paired against a toroid would come back as a toroid.
    """
    from physdec.superquadric import PrimitiveSet, Superquadric, enforce_symmetry

    ps = PrimitiveSet([
        Superquadric(size=(0.1, 0.1, 0.2), position=(0.0, 0.2, 0.0), kind="toroid", name="l"),
        Superquadric(size=(0.1, 0.1, 0.2), position=(0.0, -0.2, 0.0), name="r"),
    ])
    kinds = sorted(p.kind for p in enforce_symmetry(ps).primitives)
    assert kinds == ["ellipsoid", "toroid"]
