"""Judge two sets of runs object by object with a VLM (physdec.vlm_eval).

Pairwise: for every object finished in both run roots, which delivered
reconstruction better captures the photographed object (both orders asked).
With --rate, each reconstruction also gets a rubric score from 1 to 10.

The report also checks the judge itself: how often the two orders agree, and,
on the pairs whose Chamfer distances differ a lot, how often it picks the one
with the lower Chamfer.

Prints the plan and the number of calls and stops unless --yes is given;
answers are cached per object, so a rerun only pays for what is missing.

    python scripts/vlm_compare.py --a runs/evolve/teacher --b runs/evolve/teacher_extended
    python scripts/vlm_compare.py --a runs/evolve/teacher --b runs/evolve/teacher_extended --rate --yes -j 6
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from physdec.evolve import guard, splits  # noqa: E402
from physdec.evolve.config import JUDGE_MODEL  # noqa: E402


def delivered_cd(report: dict) -> float:
    return report["rounds"][[rd["index"] for rd in report["rounds"]].index(report["best_round"])]["metrics"]["chamfer"]["chamfer_l1"]


def make_client(args, out: Path, tag: str = "calls"):

    from physdec.llm import Transcript, build_client

    # One file per job: a Transcript truncates its file when it opens.
    transcript = Transcript(out / "transcripts" / f"{tag}.jsonl")
    # A gpt-* model (another vendor's, for a cross-check) gets the OpenAI client.
    return build_client(backend=args.backend, model=args.model, transcript=transcript)


def judge_one(job, args, out: Path) -> str:
    from physdec.imaging import load_image
    from physdec import vlm_eval

    oid, obj, rep_a, rep_b = job
    client = make_client(args, out, oid)
    photos = [load_image(ROOT / v) for v in obj["views"]]
    lines = []
    pair = out / f"pair_{oid}.json"
    if not pair.exists():
        c = vlm_eval.compare(photos, vlm_eval.run_candidate(rep_a), vlm_eval.run_candidate(rep_b), client)
        pair.write_text(json.dumps({"obj_id": oid, "category": obj["category"], **c.to_dict()}, indent=1))
        lines.append(f"verdict {c.verdict}{'' if c.consistent else ' (orders disagree)'}")
    if args.rate:
        for name, rep in ((args.names[0], rep_a), (args.names[1], rep_b)):
            dest = out / f"rate_{name}_{oid}.json"
            if not dest.exists():
                r = vlm_eval.rate(photos, vlm_eval.run_candidate(rep), client)
                dest.write_text(json.dumps({"obj_id": oid, **r}, indent=1))
                lines.append(f"{name} {r.get('overall_score', '?')}")
    return f"{obj['category']:10s} {oid[:8]} " + ("; ".join(lines) or "(cached)")


def report(jobs, args, out: Path) -> str:
    from scipy.stats import binomtest, spearmanr

    A, B = args.names
    rows = []
    for oid, obj, rep_a, rep_b in jobs:
        p = out / f"pair_{oid}.json"
        if not p.exists():
            continue
        pr = json.loads(p.read_text())
        row = {"obj_id": oid, "category": obj["category"], "verdict": pr["verdict"], "consistent": pr["consistent"],
               "reasons": [o.get("reason", "") if o else "" for o in pr["orders"]],
               "cd_a": delivered_cd(rep_a), "cd_b": delivered_cd(rep_b)}
        for name, key in ((A, "rate_a"), (B, "rate_b")):
            f = out / f"rate_{name}_{oid}.json"
            if f.exists():
                row[key] = json.loads(f.read_text())
        rows.append(row)
    n = len(rows)
    if not n:
        return "no judged objects yet\n"
    wins_b = sum(r["verdict"] == "B" for r in rows)
    wins_a = sum(r["verdict"] == "A" for r in rows)
    ties = n - wins_a - wins_b
    p = binomtest(wins_b, wins_a + wins_b).pvalue if wins_a + wins_b else 1.0
    lines = [f"# VLM judge: {B} vs {A} ({n} objects, judge model {args.model})", "",
             "The judge sees images only: the input photo, plus 4 views of each delivered result rendered with its "
             "materials (its own estimated photo view + 3 fixed views); it sees no JSON or text. Each pair is asked in "
             "both orders, and a result wins only if both answers pick it; one tie and one pick count as a win for the "
             "pick; two opposite answers count as a tie.", "",
             f"| Result | Objects |", "|---|---|",
             f"| {B} better | {wins_b} |", f"| Tie | {ties} |", f"| {A} better | {wins_a} |", "",
             f"- Sign test (ties excluded): p = {p:.3f}.",
             f"- Objects where both orders agree: {sum(r['consistent'] for r in rows)}/{n}."]
    for gap in (0.3, 0.5):
        dec = [r for r in rows if abs(r["cd_a"] - r["cd_b"]) >= gap and r["verdict"] != "tie"]
        agree = sum((r["verdict"] == "B") == (r["cd_b"] < r["cd_a"]) for r in dec)
        lines.append(f"- Of the {len(dec)} objects whose two Chamfer values differ by ≥ {gap} and that the judge did not "
                     "call a tie, the judge picked the lower-Chamfer result in: "
                     + (f"{agree}/{len(dec)} ({100 * agree / len(dec):.0f}%)." if dec else "none."))
    lines += ["", "## By category", "", f"| Category | {B} better | Tie | {A} better |", "|---|---|---|---|"]
    for cat in sorted({r["category"] for r in rows}):
        rs = [r for r in rows if r["category"] == cat]
        lines.append(f"| {cat} | {sum(r['verdict'] == 'B' for r in rs)} | {sum(r['verdict'] == 'tie' for r in rs)} | "
                     f"{sum(r['verdict'] == 'A' for r in rs)} |")
    rated = [r for r in rows if r.get("rate_a", {}).get("available") and r.get("rate_b", {}).get("available")]
    if rated:
        sa = np.array([r["rate_a"]["overall_score"] for r in rated], dtype=float)
        sb = np.array([r["rate_b"]["overall_score"] for r in rated], dtype=float)
        scores = np.concatenate([sa, sb])
        cds = np.array([r["cd_a"] for r in rated] + [r["cd_b"] for r in rated])
        rho = spearmanr(scores, cds).statistic
        lines += ["", "## Absolute scores (1–10)", "",
                  f"| | {A} | {B} |", "|---|---|---|",
                  f"| Mean overall score | {sa.mean():.2f} | {sb.mean():.2f} |"]
        from physdec.vlm_eval import SUBSCORES
        for k in SUBSCORES:
            lines.append(f"| {k} (1–5) | {np.mean([r['rate_a'][k] for r in rated]):.2f} | "
                         f"{np.mean([r['rate_b'][k] for r in rated]):.2f} |")
        lines += ["", f"- Spearman correlation of overall score with Chamfer (all {len(scores)} results): {rho:+.2f} "
                  "(negative means lower Chamfer, higher score).",
                  f"- On the same object, {B} scores higher on {int((sb > sa).sum())}, the same on {int((sb == sa).sum())}, "
                  f"and {A} higher on {int((sb < sa).sum())}."]
    big = sorted([r for r in rows if r["verdict"] != "tie" and (r["verdict"] == "B") != (r["cd_b"] < r["cd_a"])],
                 key=lambda r: -abs(r["cd_a"] - r["cd_b"]))[:6]
    if big:
        lines += ["", "## Objects where the judge and Chamfer disagree, largest Chamfer gap first", "",
                  f"| Object | Category | {A} CD | {B} CD | Judge picked | Judge's reason (first order) |",
                  "|---|---|---|---|---|---|"]
        for r in big:
            lines.append(f"| {r['obj_id'][:8]} | {r['category']} | {r['cd_a']:.2f} | {r['cd_b']:.2f} | "
                         f"{B if r['verdict'] == 'B' else A} | {r['reasons'][0][:140]} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, help="run root with <obj_id>/report.json")
    ap.add_argument("--b", required=True)
    ap.add_argument("--names", nargs=2, default=None, help="labels for --a and --b (default: directory names)")
    ap.add_argument("--split", default="train")
    ap.add_argument("--rate", action="store_true", help="also score each reconstruction on the 1-10 rubric")
    ap.add_argument("--model", default=JUDGE_MODEL)
    ap.add_argument("--backend", default=None)
    ap.add_argument("--keys", nargs="*", help="only these objects (id prefixes)")
    ap.add_argument("--out", default=None)
    ap.add_argument("-j", type=int, default=6)
    ap.add_argument("--yes", action="store_true")
    args = ap.parse_args()
    root_a, root_b = ROOT / args.a, ROOT / args.b
    args.names = args.names or [root_a.name, root_b.name]
    out = ROOT / (args.out or f"runs/evolve/vlm_judge/{args.names[1]}_vs_{args.names[0]}")
    out.mkdir(parents=True, exist_ok=True)

    objects = splits.load_objects(args.split)
    guard.assert_not_test(list(objects))
    jobs = []
    for oid, obj in sorted(objects.items()):
        if args.keys and not any(oid.startswith(k) for k in args.keys):
            continue
        ra, rb = root_a / oid / "report.json", root_b / oid / "report.json"
        if ra.exists() and rb.exists():
            jobs.append((oid, obj, json.loads(ra.read_text()), json.loads(rb.read_text())))
    n_pair = sum(not (out / f"pair_{j[0]}.json").exists() for j in jobs)
    n_rate = sum(not (out / f"rate_{name}_{j[0]}.json").exists() for j in jobs for name in args.names) if args.rate else 0
    print(f"{len(jobs)} objects finished in both; {n_pair} comparisons ({2 * n_pair} calls) and {n_rate} ratings "
          f"({n_rate} calls) to go with {args.model}; about {2 * n_pair + n_rate} calls, up to twice that with retries")
    if (n_pair or n_rate) and not args.yes:
        print("not calling anything without --yes")
        return 0
    with ThreadPoolExecutor(max_workers=args.j) as pool:
        for line in pool.map(lambda j: judge_one(j, args, out), jobs):
            print("  " + line, flush=True)
    (out / "report.md").write_text(report(jobs, args, out))
    print(f"wrote {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
