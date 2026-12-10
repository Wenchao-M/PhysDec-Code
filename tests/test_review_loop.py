"""The teacher loop with the photo's known camera and the VLM review in it."""

import json

import numpy as np
import pytest
from PIL import Image, ImageDraw

from physdec.agent import PrimitiveAgent
from physdec.evolve.config import RUBRIC_CENTER, W_RUBRIC
from physdec.imaging import choy_companion_views
from physdec.llm import OfflineClient

GRADE = {"major_parts": ["seat", "legs"],
         "proportions": {"evidence": "front view: too tall", "score": 1},
         "placement": {"evidence": "as photo 2: legs bunched", "score": 2},
         "inventory": {"evidence": "missing: none; extra: none", "score": 4},
         "part_shape": {"evidence": "seat flat, right", "score": 2},
         "identity": {"evidence": "a chair", "score": 3},
         "structure": {"evidence": "stands", "score": 4},
         "materials": {"evidence": "wood, right", "score": 4},
         "orientation": "yes"}
OVERALL = 61.5  # (3*1 + 3*2 + 2*4 + 2*2 + 3 + 4 + 4) / 52
SECOND = {**GRADE, "proportions": {"evidence": "a little tall", "score": 3}}
OVERALL_2 = 73.1  # proportions 3


class Recording(OfflineClient):
    def __init__(self):
        super().__init__()
        self.texts = []

    def complete(self, system, turns, *args, **kwargs):
        self.texts.append(turns[-1].text)
        return super().complete(system, turns, *args, **kwargs)


class Reviewer:
    """Answers a first grading pass with ``reply``, a repeat pass with ``repeat``."""

    name, model = "fake", "fake-reviewer"

    def __init__(self, reply, repeat=None):
        self.reply, self.repeat, self.asked = reply, repeat or reply, []

    def complete(self, system, turns, max_tokens=4096):
        self.asked.append(turns)
        return self.repeat if "(Independent grading pass" in turns[0].text else self.reply


@pytest.fixture
def shapenet_like(tmp_path):
    """Two renders of a box with the ONet cameras beside them: on the object's left, from above."""
    d = tmp_path / "img_choy2016"
    d.mkdir()
    for i in range(2):
        im = Image.new("RGB", (96, 96), "white")
        ImageDraw.Draw(im).rectangle((30, 20, 66, 80), fill=(90, 60, 40))
        im.save(d / f"00{i}.jpg")
    centre = np.array([0.0, 0.5, -1.0])
    k = np.array([[2.0, 0, 1.0], [0, 2.0, 1.0], [0, 0, 1.0]])
    np.savez(d / "cameras.npz", **{f"world_mat_{i}": np.hstack([np.eye(3), -centre[:, None]]) for i in range(2)},
             **{f"camera_mat_{i}": k for i in range(2)})
    return d / "000.jpg"


def run(image, tmp_path, name, **kw):
    client = Recording()
    agent = PrimitiveAgent(client, refine_rounds=1, resolution=96, logger=None, assets_dir=tmp_path, **kw)
    res = agent.run(image, tmp_path / name, extra_views=choy_companion_views(image, 1))
    return client, res


def test_the_loop_is_told_the_known_camera_and_reads_its_orientation_against_it(shapenet_like, tmp_path):
    told, res = run(shapenet_like, tmp_path, "known")
    assert "# Known camera" in told.texts[0] and "azimuth 90 deg, elevation 27 deg" in told.texts[0]
    assert res.camera["azimuth_deg"] == 90.0 and res.analysis["camera"]["elevation_deg"] == 26.6
    assert "TRUE camera" in told.texts[2] and "YOUR camera estimate" not in told.texts[2]
    assert json.loads((tmp_path / "known" / "report.json").read_text())["camera_source"] == "cameras.npz"

    asked, res = run(shapenet_like, tmp_path, "estimated", known_camera=False)
    assert "# Known camera" not in asked.texts[0] and "YOUR camera estimate" in asked.texts[2]
    assert json.loads((tmp_path / "estimated" / "report.json").read_text())["camera_source"] == "estimated"


def test_the_review_is_fed_back_and_counts_in_the_score(shapenet_like, tmp_path):
    reviewer = Reviewer(json.dumps(GRADE), json.dumps(SECOND))
    client, res = run(shapenet_like, tmp_path, "reviewed", review_client=reviewer)
    _, plain = run(shapenet_like, tmp_path, "plain")

    assert len(reviewer.asked) == 4, "every round is graded twice, the last one too"
    turn = reviewer.asked[0][0]
    assert [i.label for i in turn.images] == ["photo 1", "photo 2", "reconstruction"]
    assert '"primitives"' not in turn.text, "the reviewer sees pictures, never the JSON"
    assert reviewer.asked[1][0].text == turn.text + "\n\n(Independent grading pass 2.)"
    assert [i.data for i in reviewer.asked[1][0].images] == [i.data for i in turn.images]

    review = res.rounds[0].metrics["vlm_review"]
    mean = (OVERALL + OVERALL_2) / 2
    assert review["overall"] == pytest.approx(mean) and review["samples"] == [OVERALL, OVERALL_2]
    assert review["proportions"]["score"] == 1, "the criteria are the first pass's"
    assert review["placement"]["evidence"] == "as photo 2: legs bunched"
    term = W_RUBRIC * (mean - RUBRIC_CENTER) / 100.0
    assert res.rounds[0].metrics["vlm_review_term"] == pytest.approx(term, abs=1e-4)
    # round 0 is the same proposal either way; later rounds answer different critiques
    assert res.rounds[0].score == pytest.approx(plain.rounds[0].score + term, abs=1e-4)
    assert all("vlm_review_term" in r.metrics for r in res.rounds)

    critique = client.texts[2]
    assert "2c. VLM REVIEW" in critique and "legs bunched" in critique
    assert "averaged over its independent passes" in critique
    assert "follow the 3D error" not in critique, "no ground truth here, so nothing to defer to"


def test_without_a_shape_term_the_review_judges_the_shape(shapenet_like, tmp_path):
    """No ground truth, and IoU neither scored nor shown."""
    import re

    client, blind = run(shapenet_like, tmp_path, "blind", iou_feedback=False,
                        review_client=Reviewer(json.dumps(GRADE), json.dumps(SECOND)))
    _, seen = run(shapenet_like, tmp_path, "seen", review_client=Reviewer(json.dumps(GRADE), json.dumps(SECOND)))
    r0, s0 = blind.rounds[0], seen.rounds[0]
    assert r0.metrics["iou"] == s0.metrics["iou"], "still measured and logged"
    assert r0.score == pytest.approx(s0.score - s0.metrics["iou"], abs=1e-4)
    critique = client.texts[2]
    assert re.search(r"\biou\b", critique, re.IGNORECASE) is None and "chamfer" not in critique
    assert "never trade connectivity for a better grade" in critique
    assert "2.5 points of the review's overall" in critique and "2c. VLM REVIEW" in critique


def test_one_review_sample_is_taken_as_it_is(shapenet_like, tmp_path):
    reviewer = Reviewer(json.dumps(GRADE))
    client, res = run(shapenet_like, tmp_path, "once", review_client=reviewer, review_samples=1)
    assert len(reviewer.asked) == 2
    review = res.rounds[0].metrics["vlm_review"]
    assert review["overall"] == OVERALL and "samples" not in review
    assert "averaged over" not in client.texts[2]


def test_an_unusable_review_costs_nothing_and_is_not_offered_as_feedback(shapenet_like, tmp_path):
    reviewer = Reviewer("I cannot grade this.")
    client, res = run(shapenet_like, tmp_path, "unusable", review_client=reviewer)
    _, plain = run(shapenet_like, tmp_path, "plain")
    assert res.rounds[0].metrics["vlm_review"] == {"available": False}
    assert "vlm_review_term" not in res.rounds[0].metrics
    assert res.rounds[0].score == pytest.approx(plain.rounds[0].score)
    assert "2c. VLM REVIEW" not in client.texts[2]


def test_an_unusable_pass_leaves_the_usable_one_to_count(shapenet_like, tmp_path):
    reviewer = Reviewer("I cannot grade this.", json.dumps(SECOND))
    _, res = run(shapenet_like, tmp_path, "half", review_client=reviewer)
    review = res.rounds[0].metrics["vlm_review"]
    assert review["overall"] == OVERALL_2 and "samples" not in review
    assert res.rounds[0].metrics["vlm_review_term"] == pytest.approx(W_RUBRIC * (OVERALL_2 - RUBRIC_CENTER) / 100,
                                                                     abs=1e-4)
