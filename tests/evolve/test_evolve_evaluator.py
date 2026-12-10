"""The offline evaluator on known answers.

A synthetic stool stands in for a ShapeNet object: its own surface is the
ground truth and a render of it is the photo. Broken copies of it -- a floating
seat, a short leg, legs bunched on one side -- must each cost exactly their term
of the score, and the feedback must name what broke.
"""

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("mujoco", reason="the drop test needs MuJoCo")

from physdec.chamfer import align_similarity, apply, chamfer, load_gt, sample_primitives  # noqa: E402
from physdec.evolve import config as C  # noqa: E402
from physdec.evolve import evaluator as E  # noqa: E402
from physdec.evolve import prompt_blocks as pb  # noqa: E402
from physdec.llm import LLMError, OfflineClient, TransportError  # noqa: E402
from physdec.render import Camera, render  # noqa: E402
from physdec.superquadric import PrimitiveSet, Superquadric  # noqa: E402


def part(name, size, pos, **kw):
    return Superquadric(name=name, size=size, shape=(0.15, 0.15), position=pos, **kw)


def stool(seat_z=0.40, legs=((0.22, 0.22), (0.22, -0.22), (-0.22, 0.22), (-0.22, -0.22)), short=None):
    prims = [part("seat", (0.30, 0.30, 0.04), (0.0, 0.0, seat_z))]
    for k, (x, y) in enumerate(legs):
        L = short if (short and k == 3) else 0.20
        prims.append(part(f"leg_{k}", (0.03, 0.03, L), (x, y, 0.40 - L)))
    return PrimitiveSet(primitives=prims, category="stool")


def make_object(tmp_path, ps, name="obj"):
    """GT points from ``ps``'s own surface, and one rendered 'photo' of it."""
    pts = ps.sample_surface(4000, seed=1).astype(np.float16)
    npz = tmp_path / f"{name}.npz"
    np.savez(npz, points=pts)
    cam = Camera.from_spherical(35, 20, resolution=160, orthographic=False)
    img = tmp_path / f"{name}.png"
    render(ps, cam).to_pil().save(img)
    return {"obj_id": f"synthetic_{name}", "category": "chair", "views": [str(img)], "npz": str(npz)}


@pytest.fixture(scope="module")
def stool_obj(tmp_path_factory):
    return make_object(tmp_path_factory.mktemp("stool"), stool(), "stool")


FREE = {"support": "free_standing", "parts_ref": {}, "materials_ref": {}}
WALL = {"support": "wall_mounted", "parts_ref": {}, "materials_ref": {}}


def recomputed(m):
    return (-m["chamfer"] / C.CHAMFER_SCALE - C.W_OVERLAP * max(0.0, m["overlap"] - C.OVERLAP_FREE)
            - C.W_COUNT * m["n"] - C.W_SPLIT * m["excess_pieces"] - C.W_FALL * m["fallen"]
            - C.W_GAP * m["short"] - C.W_JUDGE * m["judge"])


def test_a_sound_stool_pays_only_geometry_and_count(stool_obj):
    score, obj_scores, fb, m = E.score_decomposition(stool(), stool_obj, FREE)
    assert (m["pieces"], m["short"], m["fallen"], m["judge"]) == (1, 0, 0, 0)
    assert score == pytest.approx(recomputed(m))
    assert obj_scores["structure"] == 0.0 and obj_scores["geometry"] == pytest.approx(-m["chamfer"] / 4)
    assert "[Structure] One piece." in fb["propose"] and "stands" in fb["propose"]


def test_a_floating_seat_costs_a_split_per_extra_piece(stool_obj):
    # Raised off its legs, the seat and each of the four legs are separate pieces.
    score, _, fb, m = E.score_decomposition(stool(seat_z=0.60), stool_obj, FREE)
    assert m["pieces"] == 5
    assert score == pytest.approx(recomputed(m))
    assert "[Structure] 5 pieces (should be 1)." in fb["propose"]
    assert "leg_0 is 0.151 from seat (joined below 0.020)" in fb["propose"]


def test_only_pieces_beyond_the_real_objects_count_are_charged(stool_obj):
    floating = stool(seat_z=0.60)  # 5 pieces
    s1, _, _, m1 = E.score_decomposition(floating, stool_obj, FREE)
    s5, _, fb5, m5 = E.score_decomposition(floating, stool_obj, {**FREE, "pieces_ref": 5})
    s3, _, fb3, m3 = E.score_decomposition(floating, stool_obj, {**FREE, "pieces_ref": 3})
    assert (m1["excess_pieces"], m3["excess_pieces"], m5["excess_pieces"]) == (4, 2, 0)
    assert s5 - s1 == pytest.approx(4 * C.W_SPLIT) and s5 - s3 == pytest.approx(2 * C.W_SPLIT)
    assert "the real object is 5 separate things, so none is floating" in fb5["propose"]
    assert "[Structure] 5 pieces (the real object is 3 separate things)." in fb3["propose"]


def test_a_short_leg_costs_one_gap_and_is_named_with_its_siblings(stool_obj):
    score, _, fb, m = E.score_decomposition(stool(short=0.16), stool_obj, FREE)
    assert m["short"] == 1 and m["pieces"] == 1 and m["fallen"] == 0
    assert score == pytest.approx(recomputed(m))
    grounding = m["feedback_sections"]["Grounding"]
    assert grounding.startswith("[Grounding] leg_3 is ") and "while 3 parts of the same cross-section" in grounding


def test_a_stool_that_falls_costs_w_fall_only_when_the_reference_says_free_standing(stool_obj):
    leaning = stool(legs=((0.22, 0.22), (0.22, -0.22), (0.10, 0.22), (0.10, -0.22)))
    s_free, _, fb, m_free = E.score_decomposition(leaning, stool_obj, FREE)
    assert m_free["fallen_raw"] and m_free["fallen"] == 1
    assert s_free == pytest.approx(recomputed(m_free))
    assert "[Drop test] Reference support = free_standing; falls:" in fb["propose"]

    s_wall, _, fb_wall, m_wall = E.score_decomposition(leaning, stool_obj, WALL)
    assert m_wall["fallen_raw"] and m_wall["fallen"] == 0 and m_wall["short"] == 0
    assert "not drop-tested" in fb_wall["propose"]
    assert s_wall - s_free == pytest.approx(C.W_FALL)


def test_the_reference_support_is_used_never_the_models(stool_obj):
    leaning = stool(legs=((0.22, 0.22), (0.22, -0.22), (0.10, 0.22), (0.10, -0.22)))
    _, _, fb, m = E.score_decomposition(leaning, stool_obj, FREE, analysis={"support": "wall_mounted"})
    assert m["fallen"] == 1, "the model calling itself wall-mounted must not excuse a fall"
    assert "[Support] You said wall_mounted; the reference is free_standing." in fb["analyse"]


def lamp(base_material):
    m = lambda mat, form: {"material": mat, "form": form}  # noqa: E731
    return PrimitiveSet([
        Superquadric(name="base", size=(0.12, 0.12, 0.02), shape=(0.1, 1.0), position=(0, 0, 0.02),
                     **m(base_material, "solid")),
        Superquadric(name="pole", size=(0.012, 0.012, 0.40), shape=(0.1, 1.0), position=(0, 0, 0.44),
                     **m("metal", "tube")),
        Superquadric(name="arm", size=(0.01, 0.01, 0.25), shape=(0.1, 1.0), rotation_deg=(0, 90, 0),
                     position=(0.25, 0, 0.84), **m("metal", "tube")),
        # A glass shade: heavy enough out on the arm that only a dense base holds it.
        Superquadric(name="shade", size=(0.08, 0.08, 0.07), shape=(0.6, 1.0), position=(0.5, 0, 0.78),
                     **m("glass", "shell")),
    ])


def test_the_drop_test_is_rerun_with_reference_materials(tmp_path):
    obj = make_object(tmp_path, lamp("stone"), "lamp")
    ref = {"support": "free_standing", "parts_ref": {}, "materials_ref": {"base": "stone/solid"}}
    light = lamp("upholstery")  # a foam base cannot hold the arm out
    _, _, _, unaudited = E.score_decomposition(light, obj, {**ref, "materials_ref": {}})
    assert unaudited["fallen"] == 1
    _, _, fb, m = E.score_decomposition(light, obj, ref)
    assert m["fallen"] == 0 and m["material_agreement"] == 0.0
    assert m["material_swaps"] == [{"part": "base", "role": "base", "was": "upholstery/solid",
                                    "reference": "stone/solid"}]
    assert "Tested with the reference materials for: base (stone/solid instead of upholstery/solid)." \
        in fb["propose"]


def test_the_chamfer_is_the_benchmark_protocol(stool_obj):
    ps = stool(short=0.16)
    _, _, _, m = E.score_decomposition(ps, stool_obj, FREE)
    pred = sample_primitives(ps, 4096, seed=0)
    gt = load_gt(stool_obj["npz"], 4096)
    protocol = chamfer(apply(align_similarity(pred, gt, seed=0), pred), gt).chamfer_l1 * 100
    assert m["chamfer"] == pytest.approx(protocol, abs=1e-3)


def chair(turned=False):
    s = -1.0 if turned else 1.0
    prims = [part("seat", (0.25, 0.25, 0.04), (0.0, 0.0, 0.40)),
             part("back", (0.03, 0.25, 0.25), (-0.22 * s, 0.0, 0.69))]
    prims += [part(f"leg_{k}", (0.03, 0.03, 0.18), (x, y, 0.18))
              for k, (x, y) in enumerate(((0.2, 0.2), (0.2, -0.2), (-0.2, 0.2), (-0.2, -0.2)))]
    return PrimitiveSet(primitives=prims, category="chair")


def faced(ps, gt):
    pred = sample_primitives(ps, 4096, seed=0)
    return E.facing(pred, gt, align_similarity(pred, gt, n_coarse=200, seed=0))


@pytest.fixture(scope="module")
def chair_gt():
    p = chair().sample_surface(4000, seed=1)
    return np.stack([p[:, 0], p[:, 2], -p[:, 1]], axis=1)  # ONet is Y-up


@pytest.fixture(scope="module")
def chair_face(chair_gt):
    return faced(chair(), chair_gt)


def test_a_chair_facing_plus_x_is_judged_facing_the_right_way(chair_face):
    assert chair_face["tilt_deg"] < 10 and chair_face["margin"] > E.FRONT_MIN_MARGIN
    assert E.facing_verdict(chair_face, "chair") == (False, "")


def test_a_chair_turned_around_is_judged_flipped(chair_gt):
    face = faced(chair(turned=True), chair_gt)
    assert E.facing_verdict(face, "chair") == (True, "")


def test_facing_is_not_judged_where_it_cannot_be_trusted(chair_face):
    p = stool().sample_surface(4000, seed=1)
    face = faced(stool(), np.stack([p[:, 0], p[:, 2], -p[:, 1]], axis=1))
    assert face["margin"] < E.FRONT_MIN_MARGIN
    assert E.facing_verdict(face, "chair")[0] is None
    assert E.facing_verdict(chair_face, "lamp")[0] is None
    assert E.facing_verdict({**chair_face, "tilt_deg": 60.0}, "chair")[0] is None


def test_the_judge_counts_only_scored_gt_tier_questions(stool_obj):
    class AllBad:
        name, model = "judge", "m"

        def complete(self, system, turns, max_tokens=4096):
            return ('{"orientation_consistent": false, "missing_parts": ["a back"], '
                    '"extra_part_colors": ["red"], "material_mismatch_colors": ["blue"], "on_ground": false}')

    status = {q: "feedback_only" for q in E.IMAGE_TIER_JUDGE}
    s0, _, fb, m0 = E.score_decomposition(stool(), stool_obj, FREE, judge_cfg=E.JudgeConfig(AllBad(), status))
    assert m0["judge"] == 0, "nothing counts before calibration"
    assert "extra (not scored): seat (red)" in fb["propose"]
    status["missing_parts"] = status["orientation_consistent"] = "scored"
    s1, _, _, m1 = E.score_decomposition(stool(), stool_obj, FREE, judge_cfg=E.JudgeConfig(AllBad(), status))
    assert m1["judge"] == 1, "orientation is feedback-only in the GT tier even when scored"
    assert s0 - s1 == pytest.approx(C.W_JUDGE)


class Junk:
    name, model = "junk", "m"

    def complete(self, system, turns, max_tokens=4096):
        return "this is not json"


class Down:
    name, model = "down", "m"

    def __init__(self):
        self.calls = 0

    def complete(self, system, turns, max_tokens=4096):
        self.calls += 1
        raise TransportError("HTTP 502")


def test_an_unparsable_reply_scores_minus_two_and_does_not_raise(stool_obj):
    r = E.evaluate_serving(stool_obj, pb.SEED_ROUND1, None, client=Junk(),
                           references={stool_obj["obj_id"]: FREE})
    assert r.score == C.PARSE_FAILURE_SCORE and "could not get valid analysis" in r.trace["error"]


def test_an_api_that_will_not_answer_raises_after_retries(stool_obj):
    down, waits = Down(), []
    with pytest.raises(TransportError):
        E.evaluate_serving(stool_obj, pb.SEED_ROUND1, None, client=down, sleep=waits.append,
                           references={stool_obj["obj_id"]: FREE})
    assert down.calls == C.INFRA_RETRIES + 1 and len(waits) == C.INFRA_RETRIES


def test_the_evaluator_refuses_test_objects():
    from physdec.evolve import guard

    test_id = sorted(guard.TEST_IDS)[0]
    with pytest.raises(guard.IsolationError):
        E.evaluate_serving({"obj_id": test_id, "npz": "x", "views": ["y"]}, pb.SEED_ROUND1, None,
                           client=OfflineClient(), references={})


def test_offline_end_to_end_on_a_train_object(tmp_path):
    from physdec.evolve import splits

    if not splits.pool_available():
        pytest.skip("the object pool is not downloaded (scripts/fetch_objects.py --manifest data/evolve/splits_sf.json)")
    obj = next(o for o in splits.load_objects("train").values() if o["category"] == "chair")
    assets = tmp_path / "assets"
    from physdec.viz import shape_reference_sheet
    shape_reference_sheet(cache=assets / "shape_reference.png")
    from physdec.evolve.serve import ServeConfig
    r = E.evaluate_serving(obj, pb.SEED_ROUND1, None, client=OfflineClient(),
                           serve_cfg=ServeConfig(assets_dir=assets))
    assert set(r.objectives) == {"geometry", "image", "structure", "semantics"}
    assert r.trace["calls"] == 2 and r.trace["metrics"]["support_ref"] == "free_standing"
    assert r.feedback["propose"].startswith("[Structure]") and "[Geometry]" in r.feedback["propose"]
    assert r.score == pytest.approx(recomputed(r.trace["metrics"]))


def test_config_thresholds_match_the_benchmark_definition():
    from physdec import benchmark_metrics as B

    assert (C.MAJOR_FALL_MOVEMENT, C.MAJOR_FALL_TILT_DEG) == (B.MAJOR_FALL_MOVEMENT, B.MAJOR_FALL_TILT_DEG)
