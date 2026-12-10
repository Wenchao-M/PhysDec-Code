"""The GEPA adapter: guards (one counterexample per rule), minibatches, reflective
data, fall-back to the parent, API failures, jump alarms, and a resumable run."""

import json

import pytest

from physdec.evolve import adapter as A
from physdec.evolve.evaluator import EvalResult
from physdec.evolve.prompt_blocks import SEED_ROUND1
from physdec.llm import TransportError

SEED = SEED_ROUND1["propose.structure"]
IDS = {"360d4f846b37b7fb5b9049c85f69b9b4"}


def violations(text, comp="propose.structure"):
    return A.guard_violations(comp, text, SEED_ROUND1[comp], A.FIXED | {k: SEED_ROUND1[k] for k in A.EVOLVED}, IDS)


def test_the_seed_passes_every_guard():
    assert violations(SEED) == []
    assert violations(SEED_ROUND1["propose.construction"], "propose.construction") == []


@pytest.mark.parametrize("text, expect", [
    (SEED + "\n9. Remember that +Z is up and sizes are full lengths.", "redefines a frozen term"),
    (SEED + "\n" + "Overlap joints generously. " * 80, "longer than twice the seed"),
    (SEED + "\n9. Copy object 360d4f846b37b7fb5b9049c85f69b9b4.", "mentions an object id"),
    (SEED + "\n9. For this lamp, make the shade a shell.", "points at one particular object"),
    ("   ", "empty"),
])
def test_each_guard_has_a_counterexample(text, expect):
    assert any(v.startswith(expect) for v in violations(text)), violations(text)


def test_a_candidate_that_does_not_assemble_fails_the_prompt_check():
    comps = dict(A.FIXED | {k: SEED_ROUND1[k] for k in A.EVOLVED})
    assert A.prompt_checks(comps) == []
    broken = {k: v for k, v in comps.items() if k != "propose.selfcheck"}
    assert any("does not assemble" in p for p in A.prompt_checks(broken))


class Loader:
    def __init__(self, n):
        self.n = n

    def all_ids(self):
        return list(range(self.n))


class State:
    def __init__(self, i):
        self.i = i


def test_minibatches_take_one_object_from_each_of_six_categories_and_repeat_on_resume():
    cats = [c for c in ("bench", "cabinet", "car", "chair", "display", "lamp", "sofa", "table", "watercraft")
            for _ in range(10)]
    s = A.StratifiedBatchSampler(cats, size=6)
    ids = s.next_minibatch_ids(Loader(90), State(3))
    assert len(ids) == 6 and len({cats[i] for i in ids}) == 6
    assert ids != s.next_minibatch_ids(Loader(90), State(3)), "a second draw in one iteration differs"
    assert A.StratifiedBatchSampler(cats).next_minibatch_ids(Loader(90), State(3)) == ids, "same draw after resume"


def objs(n=3):
    return [{"obj_id": f"o{k}", "category": "lamp", "views": [], "npz": ""} for k in range(n)]


def fake_eval(score=-0.5, fail=False):
    calls = []

    def run(obj, comps, library, tier, judge_cfg, *, variant, serve_cfg, references):
        calls.append((obj["obj_id"], comps["propose.structure"]))
        if fail:
            raise TransportError("502")
        sections = {"Structure": "[Structure] 2 pieces.", "Geometry": "[Geometry] Chamfer 3.0.",
                    "Judge": "[Judge] Material mismatch: red."}
        return EvalResult(score, {"geometry": -0.7, "image": 0.7, "structure": -1.0, "semantics": 0.0}, {},
                          {"metrics": {"support_ref": "free_standing", "feedback_sections": sections},
                           "analysis": {"category": "lamp"}, "primitives": [{"name": "base", "size": [1, 1, 1]}],
                           "retrieved": {"exemplars": ["ex_a"]}})
    run.calls = calls
    return run


def adapter(tmp_path, **kw):
    return A.PhysDecAdapter(None, reflection=kw.pop("reflection", A.OfflineReflection()), workers=2,
                            log_dir=tmp_path, forbidden_ids=IDS, **kw)


def test_evaluate_scores_with_the_fixed_components_and_returns_objectives(tmp_path):
    ev = fake_eval()
    ad = adapter(tmp_path, evaluate_fn=ev)
    cand = {"propose.structure": "NEW STRUCTURE", "propose.construction": SEED_ROUND1["propose.construction"]}
    eb = ad.evaluate(objs(), cand, capture_traces=True)
    assert eb.scores == [-0.5] * 3 and len(eb.objective_scores) == 3 and len(eb.trajectories) == 3
    assert {s for _, s in ev.calls} == {"NEW STRUCTURE"}
    assert len((tmp_path / "evals.jsonl").read_text().splitlines()) == 3
    assert ad.evaluate(objs(), cand).trajectories is None


def test_reflective_records_split_feedback_by_component(tmp_path):
    ad = adapter(tmp_path, evaluate_fn=fake_eval())
    cand = {k: SEED_ROUND1[k] for k in A.EVOLVED}
    ds = ad.make_reflective_dataset(cand, ad.evaluate(objs(1), cand, True), list(A.EVOLVED))
    s, c = ds["propose.structure"][0], ds["propose.construction"][0]
    assert set(s) == {"Inputs", "Generated Outputs", "Feedback"}
    assert "[Structure]" in s["Feedback"] and "[Geometry]" not in s["Feedback"]
    assert "[Geometry]" in c["Feedback"] and "[Judge]" in c["Feedback"] and "[Structure]" not in c["Feedback"]
    assert set(s["Inputs"]) == {"category", "reference support", "analysis"}
    assert "o0" not in json.dumps(ds), "object ids never reach the reflection model"


def test_iterations_that_evaluate_nothing_stop_the_run(tmp_path):
    from types import SimpleNamespace

    stop = A.InfraFailureStopper(adapter(tmp_path, evaluate_fn=fake_eval()), idle_limit=3)
    state = SimpleNamespace(total_num_evals=224)
    assert not any(stop(state) for _ in range(3))
    assert stop(state), "the 4th call in a row without a new evaluation"
    state.total_num_evals = 236
    assert not stop(state) and stop.idle == 0


def test_a_merge_between_siblings_works_with_negative_scores():
    import random

    from gepa.proposer import merge

    cands = [{"a": "x", "b": "y"}, {"a": "x2", "b": "y"}, {"a": "x", "b": "y2"}]
    call = dict(parent_list=[[None], [0], [0]], program_indexes=[1, 2], merges_performed=([], []),
                agg_scores=[-0.81, -0.80, -0.79], program_candidates=cands)
    original = merge.find_common_ancestor_pair
    try:
        with pytest.raises(ValueError, match="weights"):
            original(random.Random(0), **call)
        A.positive_merge_weights()
        A.positive_merge_weights()  # idempotent
        assert merge.find_common_ancestor_pair(random.Random(0), **call) == (1, 2, 0)
    finally:
        merge.find_common_ancestor_pair = original


def test_an_api_outage_raises_and_is_counted(tmp_path):
    ad = adapter(tmp_path, evaluate_fn=fake_eval(fail=True))
    stop = A.InfraFailureStopper(ad, limit=2)
    for _ in range(2):
        with pytest.raises(TransportError):
            ad.evaluate(objs(1), {k: SEED_ROUND1[k] for k in A.EVOLVED})
    assert stop(None)
    ad.evaluate_fn = fake_eval()
    ad.evaluate(objs(1), {k: SEED_ROUND1[k] for k in A.EVOLVED})
    assert ad.consecutive_failures == 0 and not stop(None)


def test_the_reflection_prompt_fences_off_the_frozen_text_and_states_the_limit(tmp_path):
    prompts = []

    def record(prompt):
        prompts.append(prompt)
        return "```\nGive every leg the same bottom height.\n```"

    ad = adapter(tmp_path, reflection=record)
    cand = {k: SEED_ROUND1[k] for k in A.EVOLVED}
    out = ad.propose_new_texts(cand, {"propose.structure": []}, ["propose.structure"])
    assert out == {"propose.structure": "Give every leg the same bottom height."}
    assert "ONE block of a larger prompt" in prompts[0] and f"under {int(0.9 * 2 * len(SEED))} characters" in prompts[0]
    assert prompts[0].rstrip().endswith("Provide the new instructions within ``` blocks.")


def test_a_proposal_that_fails_the_guards_twice_skips_the_iteration(tmp_path):
    prompts = []

    def bad(prompt):
        prompts.append(prompt)
        return "```\nFor this lamp, use +Z is up.\n```"

    ad = adapter(tmp_path, reflection=bad)
    cand = {k: SEED_ROUND1[k] for k in A.EVOLVED}
    with pytest.raises(A.ProposalRejected):
        ad.propose_new_texts(cand, {"propose.structure": [{"Inputs": {}, "Generated Outputs": "", "Feedback": "x"}]},
                             ["propose.structure"])
    logged = [json.loads(line) for line in (tmp_path / "proposals.jsonl").read_text().splitlines()]
    assert [r["attempt"] for r in logged] == [1, 2] and all(r["violations"] for r in logged)
    assert "was discarded because: " in prompts[1] and "points at one particular object" in prompts[1]
    assert ad.consecutive_rejections == 1 and ad.consecutive_failures == 0
    stop = A.InfraFailureStopper(ad, limit=2)
    with pytest.raises(A.ProposalRejected):
        ad.propose_new_texts(cand, {"propose.structure": []}, ["propose.structure"])
    assert stop(None), "two refusals in a row stop the run"
    good = adapter(tmp_path)
    assert good.propose_new_texts(cand, {"propose.structure": []}, ["propose.structure"])["propose.structure"] \
        .endswith("(offline edit 1).")


@pytest.mark.parametrize("scores, flagged", [
    ([-0.70, -0.69, -0.68, -0.60], [3]),       # +0.08 after +0.02 total
    ([-0.70, -0.69, -0.685, -0.68], []),       # steady small gains
    ([-0.70, -0.65], [1]),                     # a first gain above the noise floor
    ([-0.70, -0.71, -0.705], []),              # never above the seed
])
def test_jump_alarms(scores, flagged):
    assert A.jump_alarms(scores, min_jump=0.02) == flagged


class Result:
    val_aggregate_scores = [-0.7, -0.6, -0.65, -0.5, -0.62]
    per_val_instance_best_candidates = {0: {1, 3}, 1: {2}, 2: {4}}
    per_objective_best_candidates = {"structure": {0}}


def test_final_selection_takes_the_best_frontier_candidates_that_are_not_flagged():
    assert A.frontier_top(Result, 3, exclude=set()) == [3, 1, 4]
    assert A.frontier_top(Result, 3, exclude={3}) == [1, 4, 2]


def test_final_selection_counts_identical_texts_once():
    class Dups(Result):
        candidates = [{"s": "seed"}, {"s": "a"}, {"s": "seed"}, {"s": "b"}, {"s": "a"}]
    assert A.frontier_top(Dups, 3, exclude=set()) == [3, 1, 2]


def test_a_small_gepa_run_finishes_and_resumes_from_its_run_dir(tmp_path):
    gepa = pytest.importorskip("gepa")
    ad = adapter(tmp_path / "logs", evaluate_fn=fake_eval())
    train = [{"obj_id": f"t{k}", "category": c, "views": [], "npz": ""}
             for k, c in enumerate(["bench", "car", "chair", "lamp", "sofa", "table"] * 2)]
    val = objs(3)
    kw = dict(seed_candidate={k: SEED_ROUND1[k] for k in A.EVOLVED}, trainset=train, valset=val, adapter=ad,
              frontier_type="hybrid", use_merge=True, skip_perfect_score=False,
              batch_sampler=A.StratifiedBatchSampler([o["category"] for o in train], size=3),
              run_dir=str(tmp_path / "run"), seed=0, raise_on_exception=False,
              stop_callbacks=[A.InfraFailureStopper(ad)])
    first = gepa.optimize(max_metric_calls=10, **kw)
    assert (tmp_path / "run" / "gepa_state.bin").exists()
    n_first, calls_first = first.total_metric_calls, len(ad.evaluate_fn.calls)
    ad.skip_first_eval = True
    second = gepa.optimize(max_metric_calls=30, **kw)
    assert second.total_metric_calls > n_first and len(second.candidates) >= len(first.candidates)
    paid = len(ad.evaluate_fn.calls) - calls_first
    assert paid == second.total_metric_calls - n_first, "the resumed run pays only for new evaluations"
