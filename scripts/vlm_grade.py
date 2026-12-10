"""Grade finished runs on the VLM rubric (physdec.vlm_eval.grade; the rubric of the supplementary material).

Every delivered reconstruction is graded twice -- the client cannot set a
temperature, so two samples measure how stable a grade is (the repeat carries a
pass number, or a caching proxy would answer it from its cache) -- and a third time
when the first two differ by more than 10 points; the grade is the mean. The
report checks the rubric itself: sample-to-sample spread, correlation with
Chamfer, and, when a pairwise run exists for the same two conditions, how often
the higher grade agrees with the pairwise verdict.

The reconstruction is drawn from each photo's own angle (vlm_eval.photo_views);
--fixed-views draws it the earlier way, from its own camera guess and three fixed
views, into a separate directory.

Prints the plan and stops unless --yes is given; grades are cached per sample.
--preview saves the images the judge would get, one file per reconstruction,
and calls nothing.

    python scripts/vlm_grade.py --runs teacher=runs/evolve/teacher extended=runs/evolve/teacher_extended
    python scripts/vlm_grade.py --runs teacher=runs/evolve/teacher --keys 8b7ee822 --preview
    python scripts/vlm_grade.py --runs teacher=runs/evolve/teacher extended=runs/evolve/teacher_extended --yes -j 6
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
sys.path.insert(0, str(ROOT / "scripts"))

from physdec.evolve import guard, splits  # noqa: E402
from physdec.evolve.config import JUDGE_MODEL  # noqa: E402
from physdec.vlm_eval import RUBRIC_WEIGHTS  # noqa: E402

THIRD_SAMPLE_GAP = 10.0


def cache(out: Path, name: str, oid: str, k: int) -> Path:
    return out / f"grade_{name}_{oid}_s{k}.json"


def done(out: Path, name: str, oid: str, k: int) -> bool:
    """A usable grade is cached; an unreadable reply is asked again on the next run."""
    f = cache(out, name, oid, k)
    return f.exists() and bool(json.loads(f.read_text()).get("available"))


def candidate(rep: dict, obj: dict, args) -> tuple:
    from physdec import vlm_eval

    return vlm_eval.run_candidate(rep, None if args.fixed_views else [ROOT / v for v in obj["views"]])


def preview(job, args, out: Path) -> Path:
    from PIL import Image

    from physdec import vlm_eval
    from physdec.imaging import contact_sheet, load_image, upscale_for_vision

    name, oid, obj, rep, _ = job
    photos = contact_sheet([(f"photo {i + 1}", upscale_for_vision(load_image(ROOT / v)))
                            for i, v in enumerate(obj["views"])], tile=384, cols=len(obj["views"]))
    sheet = vlm_eval.candidate_sheet(*candidate(rep, obj, args))
    img = Image.new("RGB", (max(photos.width, sheet.width), photos.height + sheet.height + 8), "white")
    img.paste(photos, (0, 0))
    img.paste(sheet, (0, photos.height + 8))
    dest = out / "preview" / f"{obj['category']}_{oid[:8]}_{name}.png"
    dest.parent.mkdir(parents=True, exist_ok=True)
    img.save(dest)
    return dest


def grade_one(job, args, out: Path) -> str:
    from vlm_compare import make_client

    from physdec import vlm_eval
    from physdec.imaging import load_image

    name, oid, obj, rep, k = job
    dest = cache(out, name, oid, k)
    if done(out, name, oid, k):
        return f"{name} {oid[:8]} s{k} (cached)"
    photos = [load_image(ROOT / v) for v in obj["views"]]
    cand = candidate(rep, obj, args)
    g = vlm_eval.grade(photos, cand, make_client(args, out, f"{name}_{oid}_s{k}"), sample=k)
    dest.write_text(json.dumps({"run": name, "obj_id": oid, "sample": k,
                                "views": [list(v) for v in cand[2]], **g}, indent=1))
    return f"{obj['category']:10s} {oid[:8]} {name:10s} s{k}: {g.get('overall', 'unavailable')}"


def samples(out: Path, name: str, oid: str) -> list[dict]:
    got = []
    for k in (1, 2, 3):
        f = cache(out, name, oid, k)
        if f.exists():
            g = json.loads(f.read_text())
            if g.get("available"):
                got.append(g)
    return got


def delivered_cd(report: dict) -> float:
    best = next(rd for rd in report["rounds"] if rd["index"] == report["best_round"])
    return best["metrics"]["chamfer"]["chamfer_l1"]


def collect(out: Path, reports: dict, objects: dict) -> dict:
    """Mean grade per reconstruction with at least two good samples."""
    rows = {}
    for (name, oid), rep in reports.items():
        ss = samples(out, name, oid)
        if len(ss) < 2:
            continue
        rows[name, oid] = {
            "overall": float(np.mean([s["overall"] for s in ss])),
            "spread": abs(ss[0]["overall"] - ss[1]["overall"]),
            "crit": {k: float(np.mean([s[k]["score"] for s in ss])) for k in RUBRIC_WEIGHTS},
            "orientation": ss[0]["orientation"], "cd": delivered_cd(rep), "category": objects[oid]["category"]}
    return rows


def checks(rows: dict, names: list[str], pair_dir: Path | None) -> dict:
    """The rubric's own checks: stability, agreement with Chamfer, and for two
    runs the paired difference and agreement with the pairwise verdicts."""
    from scipy.stats import spearmanr, wilcoxon

    allv = list(rows.values())
    spread = np.array([v["spread"] for v in allv])
    c = {"n": len(allv), "spread_mean": spread.mean(), "spread_median": float(np.median(spread)),
         "spread_big": int((spread > THIRD_SAMPLE_GAP).sum()),
         "rho": spearmanr([v["overall"] for v in allv], [v["cd"] for v in allv]).statistic,
         "rho_crit": {k: spearmanr([v["crit"][k] for v in allv], [v["cd"] for v in allv]).statistic
                      for k in RUBRIC_WEIGHTS},
         "mean": {n: float(np.mean([v["overall"] for (m, _), v in rows.items() if m == n])) for n in names}}
    if len(names) == 2:
        a, b = names
        common = sorted(oid for (n, oid) in rows if n == a and (b, oid) in rows)
        d = np.array([rows[b, o]["overall"] - rows[a, o]["overall"] for o in common])
        c.update(common=common, d=d, p=wilcoxon(d).pvalue if np.any(d) else 1.0, agree=0, decided=0)
        for o, x in zip(common, d):
            f = pair_dir / f"pair_{o}.json" if pair_dir else None
            if f is None or not f.exists() or abs(x) <= 5:
                continue
            v = json.loads(f.read_text())["verdict"]
            if v != "tie":
                c["decided"] += 1
                c["agree"] += (v == "B") == (x > 0)
    return c


def report(runs: dict, objects: dict, reports: dict, out: Path, args) -> str:
    names = list(runs)
    rows = collect(out, reports, objects)
    views = ("the reconstruction is rendered from its own estimated photo view and 3 fixed views" if args.fixed_views else
             "the reconstruction is rendered with the camera of each of the 4 photos (elevation, distance and field of "
             "view from the photo camera, azimuth from best_pose; when a 90°/180° turn fits the silhouette equally well, "
             "the direction closest to the reconstruction agent's own camera estimate is used), one render per photo")
    lines = [f"# VLM rubric grades (judge model {args.model})", "",
             "Each delivered result is graded twice (a third time when the two overall scores differ by more than "
             "10 points), and the grades are averaged. The overall score (0–100) is a weighted sum of 7 criteria scored 0–4 "
             "(proportions 3, placement 3, inventory 2, part_shape 2, identity 1, structure 1, materials 1); "
             "see the rubric in the supplementary material. "
             f"The judge sees the 4 input photos; {views}.", ""]
    if not rows:
        return "\n".join(lines + ["No complete results yet."]) + "\n"
    lines += ["| | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    lines.append("| Objects | " + " | ".join(str(sum(n == name for n, _ in rows)) for name in names) + " |")
    pair_dir = ROOT / "runs/evolve/vlm_judge" / args.pairwise if args.pairwise else None
    c = checks(rows, names, pair_dir)
    lines.append("| Mean overall score | " + " | ".join(f"{c['mean'][name]:.1f}" for name in names) + " |")
    for k in RUBRIC_WEIGHTS:
        lines.append(f"| {k} (0–4) | " + " | ".join(
            f"{np.mean([v['crit'][k] for (n, _), v in rows.items() if n == name]):.2f}" for name in names) + " |")
    lines.append("| Orientation yes / no / unsure | " + " | ".join(
        "/".join(str(sum(v["orientation"] == o for (n, _), v in rows.items() if n == name))
                 for o in ("yes", "no", "unsure")) for name in names) + " |")
    lines += ["", "## Checks on the grading itself", "",
              f"- Stability: the gap between the two overall scores of the same result averages {c['spread_mean']:.1f} "
              f"points (median {c['spread_median']:.1f}); "
              f"{c['spread_big']}/{c['n']} differ by more than 10 points (these were graded a third time).",
              f"- Spearman correlation of overall score with Chamfer ({c['n']} results): {c['rho']:+.2f} "
              "(negative means lower Chamfer, higher score).",
              "- Correlation of each criterion with Chamfer: " + ", ".join(f"{k} {r:+.2f}" for k, r in c["rho_crit"].items()) + "."]
    if len(names) == 2:
        a, b = names
        d, common = c["d"], c["common"]
        lines += ["", f"## {b} vs {a} (paired on the same objects, {len(common)} objects)", "",
                  f"- Overall score difference ({b} − {a}): mean {d.mean():+.1f}, median {np.median(d):+.1f}; "
                  f"Wilcoxon p = {c['p']:.3f}.",
                  f"- {b} higher by more than 5 points: {int((d > 5).sum())}; within 5 points: {int((abs(d) <= 5).sum())}; "
                  f"{a} higher by more than 5 points: {int((d < -5).sum())}."]
        if pair_dir and pair_dir.exists():
            lines.append(f"- Agreement with the pairwise comparison ({args.pairwise}): of the {c['decided']} objects where "
                         f"both pick a winner, {c['agree']} agree on the direction"
                         + (f" ({100 * c['agree'] / c['decided']:.0f}%)." if c["decided"] else "."))
        lines += ["", "| Category | " + f"{a} overall | {b} overall | Diff |", "|---|---|---|---|"]
        for cat in sorted({rows[a, o]["category"] for o in common}):
            os_ = [o for o in common if rows[a, o]["category"] == cat]
            ma, mb = np.mean([rows[a, o]["overall"] for o in os_]), np.mean([rows[b, o]["overall"] for o in os_])
            lines.append(f"| {cat} | {ma:.1f} | {mb:.1f} | {mb - ma:+.1f} |")
    base_dir = ROOT / args.baseline if args.baseline else None
    if base_dir and base_dir.exists() and base_dir.resolve() != out.resolve():
        base = collect(base_dir, reports, objects)
        both = sorted(set(rows) & set(base))
        new, old = ({k: r[k] for k in both} for r in (rows, base))
        cn, co = checks(new, names, pair_dir), checks(old, names, pair_dir)
        lines += ["", f"## Comparison with baseline {args.baseline} ({len(both)} results present in both)", "",
                  "| | Baseline | This run |", "|---|---|---|",
                  f"| Gap between the two overall scores: mean / median | {co['spread_mean']:.1f} / {co['spread_median']:.1f} | "
                  f"{cn['spread_mean']:.1f} / {cn['spread_median']:.1f} |",
                  f"| Two grades differ by more than 10 points | {co['spread_big']}/{co['n']} | {cn['spread_big']}/{cn['n']} |",
                  f"| Spearman of overall score with Chamfer | {co['rho']:+.2f} | {cn['rho']:+.2f} |"]
        lines += [f"| {k} with Chamfer | {co['rho_crit'][k]:+.2f} | {cn['rho_crit'][k]:+.2f} |" for k in RUBRIC_WEIGHTS]
        lines += [f"| {n} mean overall score | {co['mean'][n]:.1f} | {cn['mean'][n]:.1f} |" for n in names]
        if len(names) == 2:
            a, b = names
            lines += [f"| {b} − {a} paired difference: mean (Wilcoxon p) | {co['d'].mean():+.1f} ({co['p']:.3f}) | "
                      f"{cn['d'].mean():+.1f} ({cn['p']:.3f}) |",
                      f"| Same direction as the pairwise comparison | {co['agree']}/{co['decided']} | {cn['agree']}/{cn['decided']} |"]
        from scipy.stats import spearmanr
        same = spearmanr([old[k]["overall"] for k in both], [new[k]["overall"] for k in both]).statistic
        moved = np.array([new[k]["overall"] - old[k]["overall"] for k in both])
        lines += ["", f"- Spearman correlation of old and new overall scores of the same result: {same:+.2f}; "
                  f"this run minus the baseline averages {moved.mean():+.1f} points, "
                  f"{int((abs(moved) > 10).sum())} changed by more than 10 points."]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="name=run_root pairs")
    ap.add_argument("--split", default="train")
    ap.add_argument("--keys", nargs="*", help="only these objects (id prefixes)")
    ap.add_argument("--model", default=JUDGE_MODEL)
    ap.add_argument("--backend", default=None)
    ap.add_argument("--pairwise", default="teacher_extended_vs_teacher",
                    help="pairwise run under runs/evolve/vlm_judge/ to check agreement against")
    ap.add_argument("--out", default=None)
    ap.add_argument("--fixed-views", action="store_true",
                    help="draw the reconstruction from its own camera guess and three fixed views")
    ap.add_argument("--preview", action="store_true", help="save the judge's images and call nothing")
    ap.add_argument("--baseline", default=None,
                    help="earlier grade directory to compare against (default: the fixed-views grades)")
    ap.add_argument("-j", type=int, default=6)
    ap.add_argument("--yes", action="store_true")
    args = ap.parse_args()
    runs = dict(r.split("=", 1) for r in args.runs)
    from physdec.vlm_eval import RUBRIC_VERSION

    version = f"_r{RUBRIC_VERSION}" if RUBRIC_VERSION > 1 else ""
    out = ROOT / (args.out or f"runs/evolve/vlm_grade/{args.model}" + ("" if args.fixed_views else "_photo_views")
                  + version)
    if args.baseline is None and not args.fixed_views:
        args.baseline = f"runs/evolve/vlm_grade/{args.model}"
    out.mkdir(parents=True, exist_ok=True)

    objects = splits.load_objects(args.split)
    guard.assert_not_test(list(objects))
    reports = {}
    for oid, obj in sorted(objects.items()):
        if args.keys and not any(oid.startswith(k) for k in args.keys):
            continue
        paths = {name: ROOT / root / oid / "report.json" for name, root in runs.items()}
        if all(p.exists() for p in paths.values()):
            for name, p in paths.items():
                reports[name, oid] = json.loads(p.read_text())

    if args.preview:
        for (n, o), rep in reports.items():
            print(f"wrote {preview((n, o, objects[o], rep, 0), args, out)}")
        return 0

    def pending(k):
        return [(n, o, objects[o], rep, k) for (n, o), rep in reports.items() if not done(out, n, o, k)]

    first = pending(1) + pending(2)
    print(f"{len(reports)} reconstructions ({len(reports) // max(len(runs), 1)} objects x {len(runs)} runs); "
          f"{len(first)} grades to go with {args.model} -> about {len(first)} calls, plus a third sample where "
          f"two disagree by more than {THIRD_SAMPLE_GAP:.0f} points")
    if first and not args.yes:
        print("not calling anything without --yes")
        return 0
    with ThreadPoolExecutor(max_workers=args.j) as pool:
        for line in pool.map(lambda j: grade_one(j, args, out), first):
            print("  " + line, flush=True)
        third = []
        for (n, o), rep in reports.items():
            ss = samples(out, n, o)
            if len(ss) == 2 and abs(ss[0]["overall"] - ss[1]["overall"]) > THIRD_SAMPLE_GAP:
                if not done(out, n, o, 3):
                    third.append((n, o, objects[o], rep, 3))
        for line in pool.map(lambda j: grade_one(j, args, out), third):
            print("  " + line, flush=True)
    (out / "report.md").write_text(report(runs, objects, reports, out, args))
    print(f"wrote {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
