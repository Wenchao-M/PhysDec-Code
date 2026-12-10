#!/usr/bin/env python3
"""Build the retrieval library from the teacher runs (round 2 by default).

Round 1 (``--round 1``, M7) learns from the plain teacher runs. Round 2 learns
from the --extended-primitives teacher runs (the chandelier's from its rerun
with radial arrays) and reads the VLM rubric's grades:

* exemplars must also score at least their category's median rubric;
* material priors also take every clean result whose materials scored 4/4 in
  each rubric sample, besides the 17 human-checked plain results;
* every non-delivered teacher round is graded once (``--grade``), and a
  correction pair is dropped when the rubric saw it get clearly worse, added
  ("semantic") when only the rubric saw it get clearly better -- "clearly" being
  twice the judge's own sample-to-sample spread -- and shown to the distiller
  with the evidence for what changed;
* distillation starts from an empty list, told which rules the round-2 seed
  already has, and keeps its state in ``runs/evolve/insights_round2/``.

Model calls only with ``--yes``: ``--grade`` (one judge call per round, GPT-6.1 sol by default) and
``--distill`` (one Opus call per batch, round 2 only after every round is
graded). Without ``--yes`` it prints the counts and stops. Both resume.

Writes ``library/<hash>/``, the serve config (``serve.yaml``; ``serve_round2.yaml``
in round 2) and the global insights document.

Usage:
    python scripts/build_l2.py                               # plan
    python scripts/build_l2.py --grade --distill --yes       # grade rounds, distil, snapshot
    python scripts/build_l2.py --round 1                     # the M7 library
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from physdec.evolve import config as C  # noqa: E402
from physdec.evolve import guard, mining, review, splits, teacher  # noqa: E402
from physdec.evolve.evaluator import load_references  # noqa: E402
from physdec.evolve.library import insights as ins  # noqa: E402
from physdec.evolve.library import save_snapshot  # noqa: E402
from physdec.evolve.library.exemplars import (  # noqa: E402
    Exemplar, eligible, image_hash, mean_embedding,
)
from physdec.evolve.library.priors import build_priors, role_of  # noqa: E402

LIBRARY_ROOT = ROOT / "library"
ROUND = {
    1: {"insights": ROOT / "runs" / "evolve" / "insights",
        "globals": ROOT / "runs" / "evolve" / "insights" / "global_insights.md",
        "serve": ROOT / "serve.yaml", "components": "seed_round1", "variant": "serving"},
    2: {"insights": ROOT / "runs" / "evolve" / "insights_round2",
        "globals": ROOT / "runs" / "evolve" / "insights_round2" / "global_insights.md",
        "serve": ROOT / "serve_round2.yaml", "components": "seed_round2", "variant": "serving_ext"},
}


def teacher_results(objects: dict, refs: dict, rnd: int = 1) -> list[dict]:
    out = []
    for oid in sorted(objects):
        guard.assert_not_test(oid)
        report = teacher.teacher_report(oid) if rnd == 1 else review.teacher_report(oid)
        if report is None:
            continue
        run = teacher.TEACHER_DIR / oid if rnd == 1 else review.run_dir(oid)
        best = next(rd for rd in report["rounds"] if rd["index"] == report["best_round"])
        m = mining.round_metrics(run, best)
        ref = refs.get(oid, {})
        r = {"obj_id": oid, "category": objects[oid]["category"], "chamfer": m["chamfer"],
             "pieces": m["pieces"], "pieces_ref": int(ref.get("pieces_ref") or 1), "fall": m["fall"],
             "support": ref.get("support", ""), "primitives": report["final"]["primitives"],
             "camera": (report.get("analysis") or {}).get("camera")}
        if rnd == 2:
            gs = review.delivered_grades(oid)
            r["rubric"] = review.delivered_rubric(oid)
            r["materials_ok"] = bool(gs) and all(g["materials"]["score"] == 4 for g in gs)
        out.append(r)
    return out


def thumbnail(obj: dict, r: dict):
    from PIL import Image

    from physdec.imaging import load_image
    from physdec.render import Camera
    from physdec.superquadric import PrimitiveSet
    from physdec.textures import render_materials

    cam = r["camera"] or {}
    camera = Camera.from_spherical(cam.get("azimuth_deg", 35.0), cam.get("elevation_deg", 15.0),
                                   resolution=256, orthographic=False, roll_deg=cam.get("roll_deg", 0.0))
    photo = load_image(ROOT / obj["views"][0]).convert("RGB").resize((256, 256))
    render = render_materials(PrimitiveSet.from_dict({"primitives": r["primitives"]}), camera).resize((256, 256))
    out = Image.new("RGB", (512, 256), "white")
    out.paste(photo, (0, 0))
    out.paste(render, (256, 0))
    return out


def build_exemplars(results: list[dict], objects: dict, rubric_gate: bool = False) -> tuple[list[Exemplar], dict, list[str]]:
    from physdec.imaging import load_image

    embedder = splits.Embedder()
    ok = eligible(results, rubric_gate)
    chosen = [r for r in ok if r["obj_id"] not in C.EXEMPLAR_EXCLUDE]
    excluded = sorted(r["obj_id"] for r in ok if r["obj_id"] in C.EXEMPLAR_EXCLUDE)
    entries, thumbs = [], {}
    for r in chosen:
        obj = objects[r["obj_id"]]
        views = [ROOT / v for v in obj["views"]]
        eid = f"ex_{r['obj_id']}"
        entries.append(Exemplar(
            id=eid, category=r["category"], support=r["support"], thumbnail="",
            embedding=[round(float(x), 6) for x in mean_embedding(embedder, [load_image(p) for p in views])],
            parts=dict(Counter(x for x in (role_of(p["name"]) for p in r["primitives"]) if x != "other")),
            primitives=r["primitives"],
            metrics={k: r[k] for k in ("chamfer", "pieces", "pieces_ref", "fall", *(("rubric",) if rubric_gate else ()))},
            image_hashes=[image_hash(p) for p in views]))
        thumbs[eid] = thumbnail(obj, r)
    return entries, thumbs, excluded


def checked_objects() -> set[str]:
    if not teacher.MATERIAL_CHECK_PATH.exists():
        return set()
    ok: dict[str, bool] = {}
    with teacher.MATERIAL_CHECK_PATH.open() as fh:
        for r in csv.DictReader(fh):
            ok[r["obj_id"]] = ok.get(r["obj_id"], True) and r.get("ok", "").strip() == "1"
    return {o for o, v in ok.items() if v}


def is_clean(r: dict) -> bool:
    return r["pieces"] <= r["pieces_ref"] and not (r["fall"] and r["support"] == "free_standing")


def grade_rounds(objects: dict, yes: bool, backend: str | None, model: str, workers: int) -> int:
    """Grade every non-delivered round-2 teacher round once. Returns how many are still missing."""
    from physdec.llm import Transcript, build_client

    missing = review.missing_round_grades(objects)
    print(f"rubric: {len(missing)} teacher rounds to grade once -> about {len(missing)} {model} calls")
    if not missing or not yes:
        if missing:
            print("not grading without --yes")
        return len(missing)
    out = ROOT / C.GRADES_ROUNDS
    out.mkdir(parents=True, exist_ok=True)
    client = build_client(backend=backend, model=model, transcript=Transcript(out / "transcript.jsonl"))

    def one(job):
        oid, k = job
        g = review.grade_round(oid, k, objects[oid], client)
        return f"  {objects[oid]['category']:10s} {oid[:8]} round {k}: {g.get('overall', 'unavailable')}"

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for line in pool.map(one, missing):
            print(line, flush=True)
    return len(review.missing_round_grades(objects))


def distil(pairs: list[dict], forbidden: set[str], yes: bool, backend: str | None, model: str,
           insight_dir: Path, base_rules: str = "") -> tuple[list, bool]:
    """Run (or resume) distillation. Returns the insights so far and whether every
    batch is done."""
    from physdec.llm import LLMError, Transcript, Turn, build_client

    insight_dir.mkdir(parents=True, exist_ok=True)
    state_path = insight_dir / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"done": [], "insights": [], "log": []}
    current = [ins.Insight.from_dict(d) for d in state["insights"]]
    todo = [(c, t, ps) for c, t, ps in ins.batches(pairs) if f"{c}/{t}/{ps[0]['pair']}" not in state["done"]]
    print(f"insights: {len(pairs)} correction pairs in {len(ins.batches(pairs))} batches, {len(todo)} to go -> "
          f"about {len(todo)} {model} calls (up to {2 * len(todo)} with parse retries)")
    if todo and not yes:
        print("not distilling without --yes")
        return current, False
    client = build_client(backend=backend, model=model, transcript=Transcript(insight_dir / "transcript.jsonl"))
    for n, (cat, typ, batch) in enumerate(todo, 1):
        prompt = ins.batch_prompt(cat, typ, batch, current, base_rules)
        ops = None
        for attempt in range(2):
            try:
                text = prompt if attempt == 0 else prompt + "\n\n(Your previous reply could not be read.)"
                ops = ins.parse_reply(client.complete(ins.SYSTEM, [Turn("user", text)]))
                break
            except LLMError:
                continue
        current, log = ins.apply_ops(current, ops or [], [p["pair"] for p in batch], forbidden, C.CATEGORIES)
        state["done"].append(f"{cat}/{typ}/{batch[0]['pair']}")
        state["insights"] = [i.to_dict() for i in current]
        state["log"].append({"batch": f"{cat}/{typ}", "pairs": [p["pair"] for p in batch],
                             "parsed": ops is not None, "ops": log})
        state_path.write_text(json.dumps(state, indent=1))
        print(f"  [{n}/{len(todo)}] {cat}/{typ}: " + "; ".join(e["result"] for e in log) if log
              else f"  [{n}/{len(todo)}] {cat}/{typ}: no operations", flush=True)
    return current, True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--round", type=int, choices=(1, 2), default=2)
    ap.add_argument("--grade", action="store_true", help="round 2: grade the non-delivered teacher rounds")
    ap.add_argument("--distill", action="store_true", help="distil insights from the correction pairs")
    ap.add_argument("--yes", action="store_true", help="actually make the grading / distillation calls")
    ap.add_argument("--backend", default=None)
    ap.add_argument("--model", default=C.REFLECTION_MODEL)
    ap.add_argument("--judge-model", default=None, help=f"default {C.JUDGE_MODEL_ROUND2} (round 2)")
    ap.add_argument("-j", type=int, default=6)
    args = ap.parse_args()
    rnd, cfg = args.round, ROUND[args.round]
    args.judge_model = args.judge_model or (C.JUDGE_MODEL_ROUND2 if rnd == 2 else C.JUDGE_MODEL)

    objects = splits.load_objects("train")
    refs = load_references()
    results = teacher_results(objects, refs, rnd)

    exemplars, thumbs, excluded = build_exemplars(results, objects, rubric_gate=rnd == 2)
    checked = checked_objects()
    clean = [r for r in results if is_clean(r)]
    if rnd == 1:
        prior_from = [r for r in clean if r["obj_id"] in checked]
    else:
        plain = [r for r in teacher_results(objects, refs, 1) if is_clean(r) and r["obj_id"] in checked]
        prior_from = plain + [r for r in clean if r["materials_ok"]]
    priors = build_priors(prior_from)

    dropped: list = []
    if rnd == 1:
        pairs = mining.correction_pairs(teacher.TEACHER_DIR, objects)
    else:
        missing = grade_rounds(objects, args.yes and args.grade, args.backend, args.judge_model, args.j) \
            if args.grade else len(review.missing_round_grades(objects))
        if missing and not args.grade:
            print(f"rubric: {missing} teacher rounds not graded yet (use --grade); pairs use what is there")
        spread = review.sample_spread(objects)
        rubric_delta = 2.0 * spread if spread else C.RUBRIC_PAIR_DELTA
        print(f"rubric: the judge's samples differ by {spread if spread is not None else float('nan'):.1f} "
              f"points on average; a step counts as a rubric change at {rubric_delta:.1f}")
        pairs = mining.correction_pairs(review.run_dir, objects, rubric=review.round_grade, dropped=dropped,
                                        rubric_delta=rubric_delta)
    insight_dir = cfg["insights"]
    insight_dir.mkdir(parents=True, exist_ok=True)
    (insight_dir / "pairs.json").write_text(json.dumps(pairs, indent=1))
    (insight_dir / "dropped_pairs.json").write_text(json.dumps(dropped, indent=1))
    forbidden = set(splits.load_objects()) | set(guard.TEST_IDS)
    base_rules = ""
    if rnd == 2:
        from physdec.evolve.prompt_blocks import STRUCTURE_SEED_EXT

        base_rules = STRUCTURE_SEED_EXT
    if args.distill and rnd == 2 and review.missing_round_grades(objects):
        print("not distilling: grade every round first (--grade --yes), or the pairs would miss the rubric")
        args.distill = False
    if args.distill:
        insights, complete = distil(pairs, forbidden, args.yes, args.backend, args.model, insight_dir, base_rules)
    else:
        state = insight_dir / "state.json"
        insights = [ins.Insight.from_dict(d) for d in json.loads(state.read_text())["insights"]] if state.exists() else []
        complete = state.exists() and len(json.loads(state.read_text())["done"]) == len(ins.batches(pairs))
        print(f"insights: {len(pairs)} correction pairs in {len(ins.batches(pairs))} batches; "
              f"{'all distilled' if complete else 'not distilled yet (use --distill)'}")

    if rnd == 1:
        for i in insights:
            if i.id in C.INSIGHTS_IN_SEED:
                i.status = "in_seed"
    meta = {"encoder": splits.ENCODER, "encoder_revision": splits.Embedder().revision,
            "exemplar_k": C.EXEMPLAR_K, "max_insights": C.MAX_INSIGHTS, "prior_top_n": C.PRIOR_TOP_N,
            "max_chars": None, "insights_complete": complete, "correction_pairs": len(pairs),
            "excluded_exemplars": excluded, "prior_objects": sorted(r["obj_id"] for r in prior_from)}
    if rnd == 2:
        meta.update(round=2, extended=True, rubric_gate=True, dropped_pairs=len(dropped),
                    semantic_pairs=sum(p["type"] == "semantic" for p in pairs), judge=args.judge_model,
                    rubric_pair_delta=round(rubric_delta, 2),
                    teacher=C.TEACHER_ROUND2, teacher_overrides=C.TEACHER_ROUND2_OVERRIDES)
    snap = save_snapshot(LIBRARY_ROOT, exemplars, insights, priors, meta, thumbs)
    shown = snap.relative_to(ROOT) if snap.is_relative_to(ROOT) else snap
    cfg["globals"].parent.mkdir(parents=True, exist_ok=True)
    cfg["globals"].write_text(ins.export_global(insights))
    cfg["serve"].write_text(
        f"# Serving configuration (round {rnd}): the prompt components and the library snapshot it retrieves from.\n"
        f"components: {cfg['components']}\nvariant: {cfg['variant']}\nlibrary: {shown}\n")

    by_cat = Counter(e.category for e in exemplars)
    scopes = Counter(i.scope.get("category") for i in insights)
    print(json.dumps({"snapshot": str(shown), "exemplars": dict(sorted(by_cat.items())),
                      "excluded": excluded, "prior_categories": {c: sorted(v) for c, v in priors.items()},
                      "pairs": dict(Counter(p["type"] for p in pairs)), "dropped_pairs": len(dropped),
                      "insights": dict(sorted(scopes.items())), "insights_complete": complete}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
