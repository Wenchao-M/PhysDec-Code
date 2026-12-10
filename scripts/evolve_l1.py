#!/usr/bin/env python3
"""Evolve ``propose.structure`` and ``propose.construction`` with GEPA.

Default mode runs gepa.optimize on the train objects of the split (260 in round 2)
with the val objects (26) as the Pareto set, or resumes it from ``--run-dir``. Without ``--yes`` it prints the
plan and the number of calls and stops. Touch ``<run-dir>/gepa.stop`` to stop it
cleanly; rerun the same command to continue.

``--select`` runs after optimisation: it flags jump-alarm candidates
(``needs_review.json``), takes the three best frontier candidates that are not
flagged (or that you listed in ``reviewed.json``), re-runs each on val three
times, and exports the best to ``prompts/evolved/<hash>.json`` with a diff against
the seed.

Round 2 (the default; ``--round 1`` is M8) starts from ``SEED_ROUND2`` with the
extended primitives (``serving_ext``) and the round-2 library, and its judge is
the VLM rubric by ``JUDGE_MODEL_ROUND2`` (GPT-6.1 sol): one sample per evaluation, its evidence in the feedback,
its total as the "semantics" objective and ``W_RUBRIC * (rubric - 75) / 100`` in
the score. The summary puts each jump-alarm candidate's val rubric beside its
score jump. ``--select`` grades twice per evaluation, exports the best mean
score, and has Sonnet re-grade the chosen candidate's outputs and the seed's
(the round-2 A/B's S2 runs) as a check that the gain is not one judge's taste.

Usage:
    python scripts/evolve_l1.py                          # plan
    python scripts/evolve_l1.py --yes                    # run / resume
    python scripts/evolve_l1.py --backend offline --max-metric-calls 20 --run-dir runs/evolve/l1_dry --yes
    python scripts/evolve_l1.py --select                 # plan the final re-runs
    python scripts/evolve_l1.py --select --yes
"""

from __future__ import annotations

import argparse
import difflib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from physdec.evolve import config as C  # noqa: E402
from physdec.evolve import guard, splits  # noqa: E402
from physdec.evolve.adapter import (  # noqa: E402
    EVOLVED, FIXED, InfraFailureStopper, OfflineReflection, PhysDecAdapter, StratifiedBatchSampler,
    frontier_top, jump_alarms, positive_merge_weights, reflection_lm,
)
from physdec.evolve.evaluator import JudgeConfig, evaluate_serving, load_references  # noqa: E402
from physdec.evolve.library import Library  # noqa: E402
from physdec.evolve.prompt_blocks import SEED_ROUND1, SEED_ROUND2, components_hash  # noqa: E402
from physdec.evolve.serve import ServeConfig  # noqa: E402

EVOLVED_DIR = ROOT / "prompts" / "evolved"
SEED_OUTPUTS = ROOT / "runs" / "evolve" / "ab_l2_round2" / "S2"  # the seed's val outputs for the hold-out
ROUNDS = {1: {"seed": SEED_ROUND1, "variant": "serving", "serve": "serve.yaml", "run_dir": "runs/evolve/l1_round1",
              "judge": "questions"},
          2: {"seed": SEED_ROUND2, "variant": "serving_ext", "serve": "serve_round2.yaml",
              "run_dir": "runs/evolve/l1_round2", "judge": "rubric"}}


def default_library(serve_yaml: str = "serve.yaml") -> str:
    yaml = ROOT / serve_yaml
    for line in yaml.read_text().splitlines() if yaml.exists() else []:
        if line.startswith("library:"):
            return line.split(":", 1)[1].strip()
    return ""


def data():
    train = [o for _, o in sorted(splits.load_objects("train").items())]
    val = [o for _, o in sorted(splits.load_objects("val").items())]
    guard.assert_not_test([o["obj_id"] for o in train + val])
    return train, val


def make_adapter(args, run_dir: Path, library) -> PhysDecAdapter:
    from physdec.llm import build_client

    offline = args.backend == "offline"
    rcfg = ROUNDS[args.round]
    judge_cfg = None
    if args.judge:
        judge_cfg = JudgeConfig(build_client(backend=args.backend, model=args.judge_model), kind=rcfg["judge"],
                                weight=C.W_RUBRIC if rcfg["judge"] == "rubric" else 0.0)
    reflect = OfflineReflection() if offline else reflection_lm(args.reflection_model, args.backend,
                                                                run_dir / "reflection.jsonl")
    return PhysDecAdapter(
        library, reflection=reflect, judge_cfg=judge_cfg, workers=args.j,
        serve_cfg=ServeConfig(model=args.model, backend=args.backend, variant=rcfg["variant"]),
        forbidden_ids=set(splits.load_objects()) | set(guard.TEST_IDS), log_dir=run_dir / "adapter_logs",
        references=load_references(), seed_texts=rcfg["seed"])


def plan(args, train, val) -> str:
    per_eval = 2 + (1 if args.judge else 0)
    iters = max(1, (args.max_metric_calls - len(val)) // (2 * C.GEPA_MINIBATCH + len(val) // 2))
    judge = "rubric" if ROUNDS[args.round]["judge"] == "rubric" else "judge"
    return (f"round {args.round}: GEPA on {len(train)} train / {len(val)} val objects, budget "
            f"{args.max_metric_calls} evaluations (minibatch {C.GEPA_MINIBATCH}, frontier {C.GEPA_FRONTIER}, "
            f"merge {C.GEPA_USE_MERGE}, variant {ROUNDS[args.round]['variant']}) -> about "
            f"{per_eval * args.max_metric_calls} calls ({2 * args.max_metric_calls} {args.model}"
            + (f" + {args.max_metric_calls} {args.judge_model} {judge}" if args.judge else "")
            + f") + about {iters}-{2 * iters} {args.reflection_model} reflection calls")


def optimise(args, run_dir: Path) -> int:
    import gepa

    train, val = data()
    print(plan(args, train, val))
    if not args.yes:
        print("not calling anything without --yes")
        return 0
    library = Library.load(ROOT / args.library) if args.library != "none" else None
    adapter = make_adapter(args, run_dir, library)
    adapter.skip_first_eval = (run_dir / "gepa_state.bin").exists()
    if adapter.skip_first_eval:
        print("resuming: the seed's throw-away valset evaluation is skipped")
    run_dir.mkdir(parents=True, exist_ok=True)
    seed = ROUNDS[args.round]["seed"]
    (run_dir / "config.json").write_text(json.dumps({
        "round": args.round, "variant": ROUNDS[args.round]["variant"],
        "model": args.model, "reflection_model": args.reflection_model, "judge": args.judge,
        "judge_kind": ROUNDS[args.round]["judge"],
        "judge_model": args.judge_model, "backend": args.backend, "library": library.hash if library else "none",
        "max_metric_calls": args.max_metric_calls, "minibatch": C.GEPA_MINIBATCH, "frontier": C.GEPA_FRONTIER,
        "use_merge": C.GEPA_USE_MERGE, "seed": C.GEPA_SEED, "seed_components": components_hash(seed)},
        indent=1))
    positive_merge_weights()
    result = gepa.optimize(
        seed_candidate={k: seed[k] for k in EVOLVED},
        trainset=train, valset=val, adapter=adapter,
        frontier_type=C.GEPA_FRONTIER, use_merge=C.GEPA_USE_MERGE, skip_perfect_score=False,
        batch_sampler=StratifiedBatchSampler([o["category"] for o in train]),
        max_metric_calls=args.max_metric_calls, run_dir=str(run_dir), seed=C.GEPA_SEED,
        raise_on_exception=False, stop_callbacks=[InfraFailureStopper(adapter)])
    summarise(result, run_dir)
    return 0


def val_rubric(run_dir: Path, result) -> dict[int, float]:
    """Each candidate's mean rubric ("semantics") over its val evaluations, from the adapter's log."""
    log = run_dir / "adapter_logs" / "evals.jsonl"
    if not log.exists():
        return {}
    val_ids = set(splits.load_objects("val"))
    by_hash: dict[str, list[float]] = {}
    for line in log.read_text().splitlines():
        rec = json.loads(line)
        sem = (rec.get("objectives") or {}).get("semantics")
        if rec.get("obj_id") in val_ids and sem is not None and not rec.get("error"):
            by_hash.setdefault(rec["candidate"], []).append(float(sem))
    out = {}
    for i, cand in enumerate(result.candidates):
        vals = by_hash.get(components_hash({**FIXED, **{k: cand[k] for k in EVOLVED}}))
        if vals:
            out[i] = 100.0 * float(np.mean(vals))
    return out


def summarise(result, run_dir: Path) -> dict:
    flagged = jump_alarms(list(result.val_aggregate_scores))
    rubric = val_rubric(run_dir, result)
    rows = [{"index": i, "val_mean": round(float(s), 4), "parents": result.parents[i],
             "val_rubric": round(rubric[i], 1) if i in rubric else None,
             "discovered_after": result.discovery_eval_counts[i], "needs_review": i in flagged,
             "chars": {k: len(result.candidates[i][k]) for k in EVOLVED}}
            for i, s in enumerate(result.val_aggregate_scores)]
    # A jump in score that the rubric does not share is the first thing to look at.
    for i in flagged:
        before = [r for r in rows[:i] if r["val_rubric"] is not None]
        prev = max(before, key=lambda r: r["val_mean"]) if before else None
        if prev is not None and rows[i]["val_rubric"] is not None:
            rows[i]["rubric_change_vs_previous_best"] = round(rows[i]["val_rubric"] - prev["val_rubric"], 1)
    summary = {"candidates": rows, "best_idx": result.best_idx, "needs_review": flagged}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    (run_dir / "needs_review.json").write_text(json.dumps(flagged))
    for r in rows:
        rub = f"  rubric {r['val_rubric']:.1f}" if r["val_rubric"] is not None else ""
        alarm = ""
        if r["needs_review"]:
            d = r.get("rubric_change_vs_previous_best")
            alarm = "  NEEDS REVIEW" + (f" (rubric {d:+.1f} vs the previous best)" if d is not None else "")
        print(f"  cand {r['index']:2d}  val {r['val_mean']:+.4f}{rub}  parents {r['parents']}  "
              f"after {r['discovered_after']} evals{alarm}")
    return summary


def holdout_grade(cache_path: Path, prims: list, analysis: dict, pose: dict | None, obj: dict, client) -> float | None:
    """One rubric grade by the hold-out judge of an output already scored, cached."""
    if cache_path.exists():
        return json.loads(cache_path.read_text()).get("overall")
    from physdec import vlm_eval
    from physdec.imaging import load_image
    from physdec.superquadric import PrimitiveSet

    if not prims or not pose:
        return None
    ps = PrimitiveSet.from_dict({"primitives": prims})
    images = [ROOT / v for v in obj["views"]]
    camera = analysis.get("camera") or {}
    views = vlm_eval.views_for(ps, images, pose, camera.get("azimuth_deg"))
    g = vlm_eval.grade([load_image(p) for p in images], (ps, camera, views), client)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({"overall": g.get("overall") if g.get("available") else None,
                                      "available": bool(g.get("available"))}, indent=1))
    return g.get("overall") if g.get("available") else None


def holdout(args, run_dir: Path, best: int, val: list[dict]) -> dict:
    """The chosen candidate against the seed under the hold-out judge.

    The seed's outputs are the round-2 A/B's S2 runs -- ``SEED_ROUND2`` with the
    same library, the configuration GEPA started from -- so no new reconstructions
    are needed: only the judge's calls."""
    from scipy.stats import wilcoxon

    from physdec.llm import build_client

    ab = SEED_OUTPUTS
    final = run_dir / "final" / f"cand{best}"
    client = build_client(backend=args.backend, model=C.HOLDOUT_JUDGE_MODEL)
    jobs = []
    for obj in val:
        for f in sorted(final.glob(f"rep*/{obj['obj_id']}.json")):
            jobs.append(("candidate", f, obj))
        for f in sorted(ab.glob(f"pass*/{obj['obj_id']}.json")):
            jobs.append(("seed", f, obj))

    def one(job):
        who, f, obj = job
        rec = json.loads(f.read_text())
        trace = rec.get("trace") or rec
        pose = (trace.get("metrics") or {}).get("best_pose") or rec.get("best_pose")
        tag = f"{who}_{f.parent.name}_{obj['obj_id']}"
        own = ((trace.get("metrics") or {}).get("review") or rec.get("review") or {}).get("overall")
        return who, obj["obj_id"], own, holdout_grade(run_dir / "final" / "holdout" / f"{tag}.json",
                                                      trace.get("primitives") or [], trace.get("analysis") or {},
                                                      pose, obj, client)

    with ThreadPoolExecutor(max_workers=args.j) as pool:
        rows = list(pool.map(one, jobs))
    per: dict[str, dict[str, dict[str, list]]] = {}
    for who, oid, own, held in rows:
        d = per.setdefault(oid, {}).setdefault(who, {"own": [], "held": []})
        if own is not None:
            d["own"].append(own)
        if held is not None:
            d["held"].append(held)
    both = [o for o, d in per.items() if all(d.get(w, {}).get("held") for w in ("candidate", "seed"))]
    out = {"judge": C.HOLDOUT_JUDGE_MODEL, "objects": len(both)}
    for key, name in (("held", C.HOLDOUT_JUDGE_MODEL), ("own", args.judge_model)):
        diffs = [np.mean(per[o]["candidate"][key]) - np.mean(per[o]["seed"][key]) for o in both
                 if per[o]["candidate"][key] and per[o]["seed"][key]]
        if diffs:
            out[name] = {"candidate": float(np.mean([np.mean(per[o]["candidate"][key]) for o in both])),
                         "seed": float(np.mean([np.mean(per[o]["seed"][key]) for o in both])),
                         "mean_diff": float(np.mean(diffs)),
                         "p": float(wilcoxon(diffs).pvalue) if np.any(diffs) else 1.0}
    (run_dir / "final" / "holdout.json").write_text(json.dumps(out, indent=1))
    return out


def select(args, run_dir: Path) -> int:
    from gepa.core.result import GEPAResult
    from gepa.core.state import GEPAState

    result = GEPAResult.from_state(GEPAState.load(str(run_dir)), run_dir=str(run_dir), seed=C.GEPA_SEED)
    summarise(result, run_dir)
    flagged = set(jump_alarms(list(result.val_aggregate_scores)))
    reviewed_path = run_dir / "reviewed.json"
    reviewed = set(json.loads(reviewed_path.read_text())) if reviewed_path.exists() else set()
    top = frontier_top(result, C.FINAL_TOP_K, flagged - reviewed)
    _, val = data()
    final = run_dir / "final"
    rubric_round = ROUNDS[args.round]["judge"] == "rubric"
    samples = C.AB_RUBRIC_SAMPLES if rubric_round else 1
    jobs = [(i, rep, o) for i in top for rep in range(1, C.FINAL_REPEATS + 1) for o in val
            if not (final / f"cand{i}" / f"rep{rep}" / f"{o['obj_id']}.json").exists()]
    per_eval = 2 + (samples if args.judge else 0)
    print(f"final selection: candidates {top} x {C.FINAL_REPEATS} repeats x {len(val)} val objects; "
          f"{len(jobs)} to run -> about {per_eval * len(jobs)} calls"
          + (f"; then a {C.HOLDOUT_JUDGE_MODEL} hold-out grade of the chosen candidate's "
             f"{C.FINAL_REPEATS * len(val)} outputs and the seed's A/B outputs" if rubric_round else ""))
    if jobs and not args.yes:
        print("not calling anything without --yes")
        return 0
    library = Library.load(ROOT / args.library) if args.library != "none" else None
    adapter = make_adapter(args, run_dir, library)
    judge_cfg = adapter.judge_cfg
    if judge_cfg is not None and rubric_round:
        judge_cfg = replace(judge_cfg, samples=samples)

    def run(job):
        i, rep, obj = job
        comps = adapter.components(result.candidates[i])
        r = evaluate_serving(obj, comps, library, "gt", judge_cfg,
                             serve_cfg=adapter.serve_cfg, references=adapter.references)
        m = r.trace.get("metrics") or {}
        dest = final / f"cand{i}" / f"rep{rep}" / f"{obj['obj_id']}.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps({"score": r.score, "objectives": r.objectives, "review": m.get("review"),
                                    "best_pose": m.get("best_pose"), "primitives": r.trace.get("primitives"),
                                    "analysis": r.trace.get("analysis"), "error": r.trace.get("error")},
                                   indent=1, default=str))
        return f"cand {i} rep {rep} {obj['obj_id'][:8]}: {r.score:+.3f}"

    with ThreadPoolExecutor(max_workers=args.j) as pool:
        for line in pool.map(run, jobs):
            print("  " + line, flush=True)
    recs = {i: [json.loads(p.read_text()) for p in sorted((final / f"cand{i}").glob("rep*/*.json"))] for i in top}
    means = {i: float(np.mean([r["score"] for r in recs[i]])) for i in top}
    rep_means = {i: [float(np.mean([json.loads(p.read_text())["score"]
                                    for p in (final / f"cand{i}" / f"rep{rep}").glob("*.json")]))
                     for rep in range(1, C.FINAL_REPEATS + 1)] for i in top}
    rubric = {}
    if rubric_round:
        rubric = {i: float(np.mean([r["review"]["overall"] for r in recs[i] if (r.get("review") or {}).get("available")]))
                  for i in top if any((r.get("review") or {}).get("available") for r in recs[i])}
    # Round 2's score already carries the rubric, so the best mean score decides.
    best = max(means, key=means.get)
    if rubric_round and not SEED_OUTPUTS.exists():  # the seed's outputs come from the round-2 A/B, not shipped
        print(f"no seed outputs in {SEED_OUTPUTS.relative_to(ROOT)}: the hold-out check is skipped")
    held = holdout(args, run_dir, best, val) if rubric_round and SEED_OUTPUTS.exists() else {}
    seed = ROUNDS[args.round]["seed"]
    comps = adapter.components(result.candidates[best])
    h = components_hash(comps)[:12]
    EVOLVED_DIR.mkdir(parents=True, exist_ok=True)
    (EVOLVED_DIR / f"{h}.json").write_text(json.dumps({
        "components": comps, "candidate_index": best, "final_val_means": means,
        "final_val_rep_means": rep_means, "final_val_rubric": rubric, "holdout": held,
        "round": args.round, "variant": ROUNDS[args.round]["variant"],
        "gepa_run": str(run_dir), "library": library.hash if library else "none",
        "seed_components": components_hash(seed)}, indent=1))
    name = "SEED_ROUND2" if args.round == 2 else "SEED_ROUND1"
    diff = [f"# Evolved result {h} vs {name} (candidate {best})", ""]
    for k in EVOLVED:
        diff += [f"## {k}", "", "```diff", *difflib.unified_diff(
            seed[k].splitlines(), comps[k].splitlines(), "seed", "evolved", lineterm=""), "```", ""]
    (EVOLVED_DIR / f"{h}.diff.md").write_text("\n".join(diff))
    print(f"final val means {means}; rubric {rubric}; exported candidate {best} -> {EVOLVED_DIR / (h + '.json')}")
    if held:
        print(f"hold-out ({C.HOLDOUT_JUDGE_MODEL}) on {held['objects']} val objects: {json.dumps(held)}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--round", type=int, choices=(1, 2), default=2)
    ap.add_argument("--select", action="store_true", help="final re-runs of the frontier and export")
    ap.add_argument("--run-dir", default=None, help="default runs/evolve/l1_round<round>")
    ap.add_argument("--library", default=None, help="default: the round's serve yaml")
    ap.add_argument("--max-metric-calls", type=int, default=C.GEPA_MAX_METRIC_CALLS)
    ap.add_argument("--backend", default=None)
    ap.add_argument("--model", default=C.TASK_MODEL)
    ap.add_argument("--reflection-model", default=C.REFLECTION_MODEL)
    ap.add_argument("--judge", action=argparse.BooleanOptionalAction, default=True,
                    help="round 1: the five questions, feedback only; round 2: the rubric, in feedback and score; "
                         "one call per evaluation")
    ap.add_argument("--judge-model", default=None, help=f"default {C.JUDGE_MODEL_ROUND2} (round 2)")
    ap.add_argument("-j", type=int, default=6, help="evaluations in parallel")
    args = ap.parse_args()
    args.judge_model = args.judge_model or (C.JUDGE_MODEL_ROUND2 if args.round == 2 else C.JUDGE_MODEL)
    args.run_dir = args.run_dir or ROUNDS[args.round]["run_dir"]
    args.library = args.library or default_library(ROUNDS[args.round]["serve"])
    if not args.library:
        raise SystemExit(f"no library: run build_l2.py first (it writes {ROUNDS[args.round]['serve']}), "
                         "or pass --library library/<hash> (e.g. the shipped library/5364a739af5d) or none")
    run_dir = ROOT / args.run_dir
    return select(args, run_dir) if args.select else optimise(args, run_dir)


if __name__ == "__main__":
    raise SystemExit(main())
