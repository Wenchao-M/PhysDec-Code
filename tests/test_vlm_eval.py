"""VLM quality judge: both orders, position bias cancelled, pictures only."""

import json

import numpy as np
import pytest
from PIL import Image

from physdec import vlm_eval
from physdec.llm import OfflineClient
from physdec.superquadric import PrimitiveSet, Superquadric

STOOL = PrimitiveSet([Superquadric(name="seat", size=(0.3, 0.3, 0.04), shape=(0.1, 0.1), position=(0, 0, 0.4),
                                   material="wood", form="solid")])
SECRET = "seat_with_a_name_the_judge_must_not_see"


class Scripted:
    """Answers with a fixed winner per call, and keeps every request."""

    name, model = "scripted", "scripted"

    def __init__(self, replies):
        self.replies, self.turns = list(replies), []

    def complete(self, system, turns, max_tokens=4096):
        self.turns.append(turns)
        return self.replies.pop(0)


def win(w):
    return json.dumps({"pairwise_winner": w, "margin": "clear", "reason": "r"})


@pytest.mark.parametrize("replies, verdict, consistent", [
    ([win("A"), win("B")], "A", True),     # A first: A wins; swapped: the B slot holds A, and B wins
    ([win("A"), win("A")], "tie", False),  # always the first slot: pure position bias
    ([win("tie"), win("A")], "B", False),  # one order sees no difference; the other picks B
    (["no json", "still none", win("A")], "tie", False),  # first order unusable after one retry
])
def test_both_orders_are_asked_and_position_bias_cancels(replies, verdict, consistent):
    photos = [Image.new("RGB", (64, 64), "white")] * 2
    c = vlm_eval.compare(photos, (STOOL, None), (STOOL, None), Scripted(replies + [win("tie")] * 3))
    assert (c.verdict, c.consistent) == (verdict, consistent)


def test_the_judge_sees_pictures_and_never_the_primitives():
    named = PrimitiveSet([Superquadric(name=SECRET, size=(0.3, 0.3, 0.04), position=(0, 0, 0.4))])
    client = Scripted([win("A"), win("B")])
    vlm_eval.compare([Image.new("RGB", (64, 64), "white")], (named, {"azimuth_deg": 30}), (STOOL, None), client)
    for turns in client.turns:
        assert SECRET not in turns[0].text
        assert [i.label for i in turns[0].images] == ["photo 1", "reconstruction A", "reconstruction B"]


def test_a_rating_is_validated_and_retried():
    bad = json.dumps({"overall_score": 14, "shape_proportions": 3, "parts": 3, "placement_structure": 3, "materials": 3})
    good = json.dumps({"overall_score": 7, "shape_proportions": 4, "parts": 4, "placement_structure": 3,
                       "materials": 5, "main_problem": "legs a little short"})
    r = vlm_eval.rate([Image.new("RGB", (64, 64), "white")], (STOOL, None), Scripted([bad, good]))
    assert r["available"] and r["overall_score"] == 7 and len(r["raw"]) == 2


def graded(**scores):
    base = {k: 3 for k in vlm_eval.RUBRIC_WEIGHTS}
    base.update(scores)
    return json.dumps({"major_parts": ["seat", "legs"], "orientation": "yes",
                       **{k: {"evidence": "e", "score": v} for k, v in base.items()}})


def test_the_rubric_total_is_weighted_and_capped():
    assert vlm_eval.overall_score({k: 4 for k in vlm_eval.RUBRIC_WEIGHTS}) == 100.0
    assert vlm_eval.overall_score({k: 3 for k in vlm_eval.RUBRIC_WEIGHTS}) == 75.0
    worse_shape = {**{k: 4 for k in vlm_eval.RUBRIC_WEIGHTS}, "proportions": 2}
    worse_paint = {**{k: 4 for k in vlm_eval.RUBRIC_WEIGHTS}, "materials": 2}
    assert vlm_eval.overall_score(worse_shape) < vlm_eval.overall_score(worse_paint), "proportions weigh more"
    assert vlm_eval.overall_score({**{k: 4 for k in vlm_eval.RUBRIC_WEIGHTS}, "identity": 1}) == 30.0
    assert vlm_eval.overall_score({**{k: 4 for k in vlm_eval.RUBRIC_WEIGHTS}, "inventory": 1}) == 50.0


def test_a_grade_is_validated_and_retried():
    g = vlm_eval.grade([Image.new("RGB", (64, 64), "white")], (STOOL, None),
                       Scripted([graded(placement=7), graded(placement=2)]))
    assert g["available"] and g["placement"]["score"] == 2 and len(g["raw"]) == 2
    assert g["overall"] == vlm_eval.overall_score({**{k: 3 for k in vlm_eval.RUBRIC_WEIGHTS}, "placement": 2})


def test_a_retry_is_not_the_same_request_or_a_cache_would_answer_it():
    client = Scripted([graded(placement=7), graded()])
    vlm_eval.grade([Image.new("RGB", (64, 64), "white")], (STOOL, None), client)
    first, retry = (t[0] for t in client.turns)
    assert retry.text != first.text and retry.images == first.images


def test_a_content_filter_refusal_is_an_unavailable_grade_not_an_outage(monkeypatch):
    import httpx

    from physdec.llm import AnthropicClient, ContentRefusal, TransportError

    body = '{"detail": "litellm.ContentPolicyViolationError: ... \\"code\\":\\"content_policy_violation\\""}'
    monkeypatch.setattr(httpx.Client, "post", lambda self, url, **kw: httpx.Response(400, text=body))
    client = AnthropicClient(model="m", base_url="http://x", api_key="k", max_retries=1)
    with pytest.raises(ContentRefusal):
        client.complete("s", [], max_tokens=10)
    g = vlm_eval.grade([Image.new("RGB", (64, 64), "white")], (STOOL, None), client)
    assert not g["available"] and "content filter" in g["error"]
    monkeypatch.setattr(httpx.Client, "post", lambda self, url, **kw: httpx.Response(401, text="expired"))
    with pytest.raises(TransportError) as err:
        vlm_eval.grade([Image.new("RGB", (64, 64), "white")], (STOOL, None), client)
    assert not isinstance(err.value, ContentRefusal), "an expired token still stops the run"


def test_a_partial_object_then_the_full_one_is_read_from_the_end():
    text = ('{"major_parts": ["seat"]}\n\nNote: the JSON must be a single object, so the full answer is:\n\n'
            + graded(proportions=1))
    g = vlm_eval.grade([Image.new("RGB", (64, 64), "white")], (STOOL, None), Scripted([text]))
    assert g["available"] and g["proportions"]["score"] == 1 and len(g["raw"]) == 1


def choy_photos(tmp_path, poses):
    """Photos named like Choy2016 renders, with a cameras.npz placing each at
    ``(azimuth, elevation, distance)`` in the renderer's convention."""
    mats = {}
    for i, (az, el, d) in enumerate(poses):
        a, e = np.radians(az), np.radians(el)
        x, y, z = d * np.cos(e) * np.cos(a), d * np.cos(e) * np.sin(a), d * np.sin(e)
        mats[f"world_mat_{i}"] = np.c_[np.eye(3), -np.array([x, z, -y])]  # y-up npz frame
        mats[f"camera_mat_{i}"] = np.array([[149.844, 0, 68.5], [0, 149.844, 68.5], [0, 0, 1]])
        Image.new("RGB", (137, 137), "white").save(tmp_path / f"{i:03d}.jpg")
    np.savez(tmp_path / "cameras.npz", **mats)
    return [tmp_path / f"{i:03d}.jpg" for i in range(len(poses))]


def run_report(best_pose):
    return {"best_round": 0, "final": STOOL.to_dict(), "analysis": {},
            "rounds": [{"index": 0, "metrics": {"best_pose": best_pose}}]}


def test_photo_views_take_each_photos_camera_and_only_the_yaw_from_the_fit(tmp_path):
    photos = choy_photos(tmp_path, [(100, 26, 1.4), (160, 28, 1.2), (-150, 25, 1.5)])
    views = vlm_eval.photo_views(run_report({"azimuth_deg": 30.0, "elevation_deg": 36.0}), photos)
    assert [v.label for v in views] == ["as photo 1", "as photo 2", "as photo 3"]
    assert [round(v.azimuth_deg, 6) for v in views] == [30.0, 90.0, 140.0]
    assert [round(v.elevation_deg, 6) for v in views] == [26.0, 28.0, 25.0], "the photo's elevation, not the fit's"
    assert [round(v.distance, 6) for v in views] == [1.4, 1.2, 1.5]
    assert all(abs(v.fov_deg - 49.134) < 1e-3 for v in views)


def test_a_mesh_in_the_photos_frame_gets_every_camera_exactly(tmp_path):
    from physdec.imaging import SHAPENET_TO_RENDER
    from physdec.render import Camera

    photos = choy_photos(tmp_path, [(100, 26, 1.4), (160, 28, 1.2)])
    views = vlm_eval.known_views(photos)
    assert [(round(v.azimuth_deg, 6), round(v.elevation_deg, 6), round(v.distance, 6)) for v in views] == [
        (100.0, 26.0, 1.4), (160.0, 28.0, 1.2)]
    w = np.load(tmp_path / "cameras.npz")["world_mat_1"]
    centre = SHAPENET_TO_RENDER @ (-w[:3, :3].T @ w[:3, 3])
    assert np.allclose(centre, Camera.from_spherical(160.0, 28.0, distance=1.2).position), \
        "the mesh turned by SHAPENET_TO_RENDER sees the photo's camera where the renderer puts it"
    assert vlm_eval.known_views([tmp_path / "plain.jpg"]) == []


def test_a_ready_sheet_is_graded_as_drawn_through_the_photos(tmp_path):
    verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float) * 0.3
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    views = vlm_eval.known_views(choy_photos(tmp_path, [(30, 20, 1.5), (120, 20, 1.5)]))
    sheet = vlm_eval.mesh_sheet(verts, faces, views, tile=64)
    assert sheet.size[0] == 128 and np.asarray(sheet).min() < 200, "two panels, something drawn"
    client = Scripted([graded()])
    g = vlm_eval.grade([Image.new("RGB", (64, 64), "white")], None, client, sheet=sheet)
    turn = client.turns[0][0]
    assert g["available"] and turn.text == vlm_eval.GRADE_PROMPT_MATCHED
    assert turn.images[-1].label == "reconstruction"


BOX = PrimitiveSet([Superquadric(name="body", size=(0.5, 0.25, 0.2), shape=(0.1, 0.1), position=(0, 0, 0.2))])
L_SHAPE = PrimitiveSet([*BOX.primitives,
                        Superquadric(name="post", size=(0.08, 0.25, 0.4), shape=(0.1, 0.1), position=(0.42, 0, 0.6))])


def rendered_photos(tmp_path, ps, yaw, azimuths=(0.0, 70.0), el=20.0):
    """Photos of ``ps`` turned by ``yaw``, with cameras at ``azimuths``."""
    from physdec.render import render_views

    paths = choy_photos(tmp_path, [(a, el, 1.4) for a in azimuths])
    views = render_views(ps, {str(i): (yaw + a, el) for i, a in enumerate(azimuths)}, resolution=137)
    for i, p in enumerate(paths):
        views[str(i)].to_pil().save(p)
    return paths


def test_a_tied_turn_follows_the_models_camera_guess(tmp_path):
    photos = rendered_photos(tmp_path, BOX, yaw=30.0)
    pose = {"azimuth_deg": 30.0, "elevation_deg": 20.0}
    assert vlm_eval.settle_yaw(BOX, photos, pose, guess=200.0) == 210.0, "a box looks the same turned round"
    assert vlm_eval.settle_yaw(BOX, photos, pose, guess=50.0) == 30.0, "a guess near the fit leaves it alone"


def test_a_clear_outline_win_is_not_overridden_by_the_guess(tmp_path):
    photos = rendered_photos(tmp_path, L_SHAPE, yaw=30.0)
    assert vlm_eval.settle_yaw(L_SHAPE, photos, {"azimuth_deg": 30.0, "elevation_deg": 20.0}, guess=200.0) == 30.0


def test_ordinary_photos_fall_back_to_the_fixed_views(tmp_path):
    Image.new("RGB", (64, 64), "white").save(tmp_path / "chair.jpg")
    assert vlm_eval.photo_views(run_report({"azimuth_deg": 30.0, "elevation_deg": 20.0}), [tmp_path / "chair.jpg"]) == []
    assert vlm_eval.run_candidate(run_report({"azimuth_deg": 30.0, "elevation_deg": 20.0}))[2] == []


def test_a_grade_with_photo_views_says_so_and_sends_one_panel_per_photo(tmp_path):
    photos = choy_photos(tmp_path, [(100, 26, 1.4), (160, 28, 1.2)])
    cand = vlm_eval.run_candidate(run_report({"azimuth_deg": 30.0, "elevation_deg": 20.0}), photos)
    client = Scripted([graded()])
    vlm_eval.grade([Image.open(p) for p in photos], cand, client)
    turn = client.turns[0][0]
    assert '"as photo k" matches photo k' in turn.text
    assert turn.images[-1].label == "reconstruction" and len(turn.images) == 3
    assert vlm_eval.candidate_sheet(*cand).width == 2 * 384


def test_offline_backend_answers_both_questions():
    photos = [Image.new("RGB", (64, 64), "white")]
    assert vlm_eval.compare(photos, (STOOL, None), (STOOL, None), OfflineClient()).verdict == "tie"
    assert vlm_eval.rate(photos, (STOOL, None), OfflineClient())["overall_score"] == 5
    assert vlm_eval.grade(photos, (STOOL, None), OfflineClient())["overall"] == 50.0
