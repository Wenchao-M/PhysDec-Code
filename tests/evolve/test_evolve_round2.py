"""Round 2: extended primitives through serving, and the VLM rubric in L1 and L2."""

import json
import sys
from pathlib import Path

import pytest

from physdec import prompts
from physdec.evolve import mining, splits
from physdec.evolve import prompt_blocks as pb
from physdec.vlm_eval import RUBRIC_WEIGHTS

ROOT = Path(__file__).resolve().parents[2]
needs_pool = pytest.mark.skipif(not splits.pool_available(), reason="needs the downloaded object pool")
sys.path.insert(0, str(ROOT / "scripts"))

ANALYSIS = {"category": "lamp", "support": "free_standing", "parts": [{"name": "arm", "count": 6}]}


def grade(overall, **scores):
    base = {k: 4 for k in RUBRIC_WEIGHTS}
    base.update(scores)
    return {"available": True, "overall": overall, "major_parts": ["arm"],
            **{k: {"score": v, "evidence": f"{k} evidence"} for k, v in base.items()}}


# -- prompts and serving ----------------------------------------------------------------


def test_the_ext_variants_are_todays_extended_prompts_and_plain_ones_did_not_move():
    p = pb.assemble(pb.SEED_CURRENT_EXT, None, "loop_ext")
    assert p.system == prompts.system_prompt(extended=True)
    assert p.propose(ANALYSIS, 14) == prompts.propose_prompt(ANALYSIS, 14, extended=True)
    assert pb.frozen_hash("serving").startswith("b993f477"), "the round-1 serving prompt is unchanged"
    assert pb.assemble(pb.SEED_CURRENT).system == prompts.system_prompt()


def test_the_round2_seed_drops_the_disc_rule_for_tubes_and_rings():
    s = pb.SEED_ROUND2["propose.structure"]
    assert "use a solid disc" not in s and "ONE tube" in s and "repeat" in s
    assert pb.frozen_violations(s) == []
    assert '"repeat"' in pb.assemble(pb.SEED_ROUND2, None, "serving_ext").system


class Ring:
    name, model = "scripted", "scripted"

    def __init__(self):
        self.n = 0

    def complete(self, system, turns, max_tokens=4096):
        self.n += 1
        if self.n == 1:
            return json.dumps(ANALYSIS)
        return json.dumps({"category": "lamp", "primitives": [
            {"name": "stem", "size": [0.03, 0.03, 0.4], "shape": [0.2, 1.0], "position": [0, 0, 0]},
            {"name": "arm", "kind": "tube", "spine": [[0.02, 0, 0], [0.1, 0, -0.05], [0.2, 0, -0.05], [0.25, 0, 0.05]],
             "profile": [0.01, 0.01], "repeat": {"count": 6}}]})


@needs_pool
@pytest.mark.parametrize("variant, ring", [("serving_ext", True), ("serving", False)])
def test_serving_keeps_rings_only_in_the_ext_variants(tmp_path, variant, ring):
    from physdec.evolve.serve import ServeConfig, serve

    obj = next(iter(splits.load_objects("train").values()))
    res = serve([ROOT / v for v in obj["views"]], pb.SEED_ROUND2, None,
                ServeConfig(variant=variant, assets_dir=tmp_path), client=Ring())
    assert any("repeat" in p for p in res.primitives) == ring


# -- the rubric in the evaluator -------------------------------------------------------------


def test_review_feedback_lists_what_fell_short_and_routes_structure():
    from physdec.evolve.evaluator import CONSTRUCTION_SECTIONS, STRUCTURE_SECTIONS, review_sections

    s = review_sections(grade(71.2, inventory=2, structure=3))
    assert "inventory 2/4: inventory evidence" in s["Judge"] and "proportions" not in s["Judge"]
    assert "structure 3/4" in s["Review structure"] and "structure" not in s["Judge"].split("/100")[1]
    assert "Judge" in CONSTRUCTION_SECTIONS and "Review structure" in STRUCTURE_SECTIONS
    assert review_sections({"available": False})["Judge"].endswith("Unavailable this time.")
    assert review_sections(None) == {}


@needs_pool
def test_the_rubric_total_is_averaged_over_samples(monkeypatch):
    from physdec import vlm_eval
    from physdec.evolve.evaluator import rubric_review
    from physdec.superquadric import PrimitiveSet

    totals = iter([60.0, 70.0])
    monkeypatch.setattr(vlm_eval, "grade", lambda photos, cand, client, sample=1: grade(next(totals)))
    monkeypatch.setattr(vlm_eval, "views_for", lambda *a: [])
    obj = next(iter(splits.load_objects("train").values()))
    ps = PrimitiveSet.from_dict({"primitives": [{"name": "a", "size": [0.1, 0.1, 0.1]}]})
    r = rubric_review(ps, [ROOT / v for v in obj["views"]], {"azimuth_deg": 0, "elevation_deg": 20}, None,
                      client=None, samples=2)
    assert r["overall"] == 65.0 and r["samples"] == [60.0, 70.0]


# -- L2 ---------------------------------------------------------------------------------------


def fake_run(tmp_path, scores):
    """A run directory with one round per score, every round physically clean."""
    run = tmp_path / "obj0"
    (run / "rounds").mkdir(parents=True)
    rounds = []
    for i, s in enumerate(scores):
        prims = [{"name": "seat", "size": [0.2, 0.2, 0.05], "position": [0, 0, 0.3]},
                 {"name": "leg", "size": [0.03, 0.03, 0.15 + 0.01 * i], "position": [0, 0, 0.1]}]
        (run / "rounds" / f"round_{i}.json").write_text(json.dumps({"primitives": prims}))
        rounds.append({"index": i, "score": s, "critique": f"step {i}", "metrics": {
            "chamfer": {"chamfer_l1": 3.0 - s}, "connected_pieces": 1, "azimuth_off_by_deg": 0.0,
            "physics": {"parts_just_off_the_ground": [], "max_part_movement": 0.0, "max_tilt_deg": 0.0}}})
    (run / "report.json").write_text(json.dumps({"rounds": rounds, "best_round": 0}))
    return run


def test_mining_drops_a_step_the_rubric_saw_get_worse_and_adds_one_only_it_saw_improve(tmp_path, monkeypatch):
    monkeypatch.setattr(mining.guard, "assert_not_test", lambda *a: None)
    run = fake_run(tmp_path, [-1.0, -0.9, -0.91])  # step 0->1 helps the score, 1->2 costs 0.01
    rubric = {0: grade(70.0), 1: grade(60.0, inventory=2), 2: grade(75.0)}
    objects = {"obj0": {"category": "chair"}}
    plain = mining.correction_pairs(lambda oid: run, objects)
    assert [p["pair"] for p in plain] == ["obj0/r0->r1"], "without the rubric: the score-raising step only"
    dropped = []
    pairs = mining.correction_pairs(lambda oid: run, objects, rubric=lambda oid, k, rep: rubric[k], dropped=dropped)
    assert [d["pair"] for d in dropped] == ["obj0/r0->r1"]
    assert [(p["pair"], p["type"]) for p in pairs] == [("obj0/r1->r2", "semantic")]
    assert pairs[0]["review"]["changed"][0].startswith("inventory 2 -> 4/4")


def test_the_distiller_sees_the_review_and_the_seed_rules():
    from physdec.evolve.library.insights import batch_prompt

    p = {"pair": "o/r1->r2", "before": {"chamfer": 3.0, "pieces": 1, "offground": [], "fall": False, "n": 9},
         "after": {"chamfer": 3.0, "pieces": 1, "offground": [], "fall": False, "n": 11},
         "rationale": "added the missing arms", "changes": ["added arm"],
         "review": {"before": 60.0, "after": 75.0, "changed": ["inventory 2 -> 4/4 (before: x After: y)"]}}
    text = batch_prompt("lamp", "semantic", [p], [], base_rules="1. Every part must touch the main body.")
    assert "scored it 60 -> 75/100: inventory 2 -> 4/4" in text
    assert "already contains these rules" in text and "1. Every part must touch" in text
    assert "clearly more like the photographed object" in text
    plain = batch_prompt("lamp", "proportion", [{**p, "review": None}], [])
    assert "reviewer" not in plain and "up front.\n\nCurrent lessons:" in plain


def test_the_exemplar_gate_wants_the_category_median_rubric_too():
    from physdec.evolve.library.exemplars import eligible

    rs = [{"obj_id": f"o{i}", "category": "car", "chamfer": c, "pieces": 1, "pieces_ref": 1, "fall": False,
           "support": "free_standing", "rubric": r}
          for i, (c, r) in enumerate([(1.0, 50.0), (1.5, 80.0), (2.0, 70.0), (3.0, 90.0)])]
    assert [r["obj_id"] for r in eligible(rs)] == ["o0", "o1"]
    assert [r["obj_id"] for r in eligible(rs, rubric_gate=True)] == ["o1"]


# -- L1 selection and the A/B ---------------------------------------------------------------------


@needs_pool
def test_the_rubric_counts_toward_the_score_with_its_weight(monkeypatch):
    from physdec.evolve import evaluator
    from physdec.evolve.config import RUBRIC_CENTER, W_RUBRIC
    from physdec.superquadric import PrimitiveSet

    monkeypatch.setattr(evaluator, "rubric_review", lambda *a, **k: grade(85.0, structure=3))
    obj = next(iter(splits.load_objects("train").values()))
    ps = PrimitiveSet.from_dict({"primitives": [{"name": "seat", "size": [0.2, 0.2, 0.05], "position": [0, 0, 0.3]}]})
    ref = {"support": "free_standing", "pieces_ref": 1}
    scores = {}
    for w in (0.0, W_RUBRIC):
        cfg = evaluator.JudgeConfig(client=None, status={}, kind="rubric", weight=w)
        scores[w], objectives, _, m = evaluator.score_decomposition(ps, obj, ref, {}, "gt", cfg)
        assert objectives["semantics"] == 0.85 and m["best_pose"]
        sections = m["feedback_sections"]
    assert abs(scores[W_RUBRIC] - scores[0.0] - W_RUBRIC * (85.0 - RUBRIC_CENTER) / 100) < 1e-9
    assert sections["Review structure"].startswith("[VLM review, counts toward the score]")


def test_gpt_models_get_the_openai_style_client():
    from physdec.llm import OpenAICompatClient, build_client

    c = build_client(backend="anthropic", model="gpt-6-astra", base_url="https://gw.example", api_key="k")
    assert isinstance(c, OpenAICompatClient) and c.token_param == "max_completion_tokens"
    assert not isinstance(build_client(backend="anthropic", model="claude-opus-5-5", api_key="k"), OpenAICompatClient)


def test_each_vendor_gets_its_own_key(monkeypatch):
    from physdec.llm import build_client

    for k in ("PHYSDEC_LLM_API_KEY", "PHYSDEC_LLM_BASE_URL", "PHYSDEC_LLM_MODEL", "PHYSDEC_LLM_BACKEND"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "a-key")
    monkeypatch.setenv("OPENAI_API_KEY", "o-key")
    assert build_client(backend="anthropic", model="claude-opus-5-5").api_key == "a-key"
    judge = build_client(backend="openai", model="gpt-6.1-sol")
    assert judge.api_key == "o-key" and judge.base_url == "https://api.openai.com"
    assert build_client(model="gpt-6.1-sol").api_key == "o-key", "a GPT judge with no backend named"
    monkeypatch.setenv("PHYSDEC_LLM_API_KEY", "one-key")
    assert build_client(backend="openai", model="gpt-6.1-sol").api_key == "one-key"
