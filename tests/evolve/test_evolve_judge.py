"""The VLM judge sees pictures only, and its failures are never scored as answers.

The anti-cheating rule is the one that matters: if any text the candidate
produced reached the judge, a candidate could name its parts "correct_leg" and
be believed. So the request is checked for every string the candidate wrote.
"""

import pytest
from PIL import Image

from physdec.evolve import judge as J
from physdec.llm import LLMError, OfflineClient
from physdec.superquadric import PrimitiveSet, Superquadric

CANDIDATE = PrimitiveSet(
    primitives=[
        Superquadric(name="zqx_secret_base", size=(0.2, 0.2, 0.03), position=(0, 0, -0.3),
                     material="stone", form="solid"),
        Superquadric(name="zqx_secret_pole", size=(0.02, 0.02, 0.3), position=(0, 0, 0),
                     material="metal", form="tube"),
    ],
    category="zqx_secret_category",
    notes="zqx_secret_reasoning: the base is definitely correct",
)
PHOTOS = [Image.new("RGB", (64, 64), "white") for _ in range(4)]


class Scripted:
    """Returns the given replies in order and records every request."""

    name = "scripted"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []

    def complete(self, system, turns, max_tokens=4096):
        self.requests.append((system, turns))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


GOOD = ('{"orientation_consistent": false, "missing_parts": ["the shade"], '
        '"extra_part_colors": ["blue"], "material_mismatch_colors": [], "on_ground": true}')


def test_the_judge_request_contains_no_text_the_candidate_wrote():
    client = Scripted(GOOD)
    J.judge(CANDIDATE, PHOTOS, client, camera={"azimuth_deg": 30, "elevation_deg": 10})
    system, turns = client.requests[0]
    visible = system + "".join(t.text + " ".join(i.label for i in t.images) for t in turns)
    for secret in ("zqx_secret_base", "zqx_secret_pole", "zqx_secret_category",
                   "zqx_secret_reasoning", "stone", "tube"):
        assert secret not in visible, secret
    assert len(turns) == 1 and len(turns[0].images) == len(PHOTOS) + 2


def test_answers_about_colours_come_back_as_part_names():
    res = J.judge(CANDIDATE, PHOTOS, Scripted(GOOD))
    assert res.available
    assert res.color_to_part == {"red": "zqx_secret_base", "blue": "zqx_secret_pole"}
    assert res.problems == {"orientation_consistent": True, "missing_parts": True,
                            "extra_part_colors": True, "material_mismatch_colors": False,
                            "on_ground": False}
    assert res.problem_parts()["extra_part_colors"] == ["zqx_secret_pole"]


def test_a_reply_that_will_not_parse_is_retried_once_then_unavailable():
    res = J.judge(CANDIDATE, PHOTOS, Scripted("not json", '{"orientation_consistent": true}'))
    assert not res.available and res.problems == {} and len(res.raw) == 2
    assert J.judge(CANDIDATE, PHOTOS, Scripted("not json", GOOD)).available


def test_a_transport_failure_is_raised_not_scored():
    with pytest.raises(LLMError):
        J.judge(CANDIDATE, PHOTOS, Scripted(LLMError("HTTP 502")))


def test_every_question_starts_feedback_only(tmp_path):
    assert set(J.load_config(tmp_path / "missing.json").values()) == {"feedback_only"}
    assert set(J.load_config().values()) == {"feedback_only"}


def test_offline_backend_end_to_end():
    res = J.judge(CANDIDATE, PHOTOS, OfflineClient())
    assert res.available and not any(res.problems.values())
