"""build_l2 distillation and the L2 A/B: resumable, cached, and the gate reads right."""

import json
import sys
from pathlib import Path

import pytest

from physdec.evolve import mining, splits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))


def pair(cat, typ, n):
    return {"pair": f"obj{n}/r0->r1", "obj_id": f"obj{n}", "category": cat, "type": typ, "score_delta": 0.1 * n,
            "before": {"chamfer": 3.0, "pieces": 2, "offground": ["leg_3"], "fall": False, "n": 6},
            "after": {"chamfer": 2.5, "pieces": 1, "offground": [], "fall": False, "n": 6},
            "rationale": "The leg was short.", "changes": ["leg_3 Z half-size 0.180 -> 0.200"]}


class OneRule:
    name, model = "fake", "fake"

    def __init__(self):
        self.calls = 0

    def complete(self, system, turns, max_tokens=4096):
        self.calls += 1
        return json.dumps({"operations": [{"op": "ADD", "scope": {"category": "global", "part_role": "leg"},
                                           "when": f"legs reach the floor ({self.calls})",
                                           "do": "give every leg the same bottom z", "why": "it rocks"}]})


def test_distillation_is_resumable_and_never_repeats_a_batch(tmp_path, monkeypatch):
    import build_l2

    fake = OneRule()
    monkeypatch.setattr("physdec.llm.build_client", lambda **kw: fake)
    pairs = [pair("lamp", "grounding", 1), pair("chair", "connectivity", 2)]
    rules, done = build_l2.distil(pairs, set(), yes=False, backend=None, model="m", insight_dir=tmp_path)
    assert (rules, done, fake.calls) == ([], False, 0), "nothing is called without --yes"
    rules, done = build_l2.distil(pairs[:1], set(), yes=True, backend=None, model="m", insight_dir=tmp_path)
    assert done and len(rules) == 1 and fake.calls == 1
    rules, done = build_l2.distil(pairs, set(), yes=True, backend=None, model="m", insight_dir=tmp_path)
    assert done and len(rules) == 2 and fake.calls == 2, "only the new batch is asked"
    state = json.loads((tmp_path / "state.json").read_text())
    assert len(state["done"]) == 2 and state["log"][0]["pairs"] == ["obj1/r0->r1"]


def test_correction_pairs_only_keep_steps_that_broke_nothing():
    from physdec.evolve import teacher

    if not splits.SPLITS_PATH.exists() or not teacher.TEACHER_DIR.exists():
        pytest.skip("needs the teacher runs")
    objects = dict(list(sorted(splits.load_objects("train").items()))[:6])
    pairs = mining.correction_pairs(teacher.TEACHER_DIR, objects)
    assert pairs, "the first six teacher runs have improving steps"
    for p in pairs:
        assert p["score_delta"] > 0 and p["after"]["pieces"] <= p["before"]["pieces"]
        assert not (p["after"]["fall"] and not p["before"]["fall"])
        assert p["type"] in mining.TYPES and p["rationale"]
