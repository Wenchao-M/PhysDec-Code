#!/usr/bin/env python3
"""PhysDec-Loop on the train objects: the teacher runs self-evolution learns from.

The configuration is the existing best one: four views, ground-truth
Chamfer feedback (--gt-npz), the error map, the four-frame physics image,
materials on, three refinement rounds -- with the task model (Opus 5.5) --
plus, since 2026-10-21, the photo's camera from cameras.npz and the VLM
review of every round (TEACHER_REVIEW_MODEL, TEACHER_REVIEW_SAMPLES grades a
round). Five task calls and eight review calls per object; ``teacher_batch.py`` runs the same loop at half price. Runs land in runs/evolve/teacher/<obj_id>/; an object
whose report.json exists is skipped, so an interrupted batch resumes.

Prints the plan and stops unless --yes is given.

Usage:
    export ANTHROPIC_API_KEY=...
    python scripts/teacher_runs.py            # plan: objects, calls, time
    python scripts/teacher_runs.py --yes -j 5
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from physdec.evolve import guard, splits  # noqa: E402
from physdec.evolve.config import TASK_MODEL, TEACHER_REVIEW_MODEL  # noqa: E402

# the loop's configuration: three refinement rounds, four views, the error map and the physics picture
FULLPHYS = ["--rounds", "3", "--extra-views", "3", "--gt-error-image", "--physics-image"]

OUT = ROOT / "runs" / "evolve" / "teacher"
OUT_EXTENDED = ROOT / "runs" / "evolve" / "teacher_extended"
CALLS_PER_OBJECT = 13  # analyse, propose, three critiques; two review grades for each of four rounds
MINUTES_PER_OBJECT = 6.7  # measured on the 45-object benchmark with this configuration


def run_one(obj: dict, model: str, out_root: Path = OUT, extended: bool = False) -> str:
    out = out_root / obj["obj_id"]
    if (out / "report.json").exists():
        return f"{obj['category']:10s} {obj['obj_id'][:8]} (done)"
    log = ROOT / "logs" / ("evolve_teacher_extended" if extended else "evolve_teacher") / f"{obj['obj_id']}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "physdec.cli", "run", str(ROOT / obj["image"]),
           "--backend", "anthropic", "--model", model, "--out", str(out),
           "--gt-npz", str(ROOT / obj["npz"]), *FULLPHYS, *(["--extended-primitives"] if extended else []),
           "--review-model", TEACHER_REVIEW_MODEL]
    with log.open("w") as fh:
        rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=ROOT).returncode
    best = [ln for ln in log.read_text().splitlines() if ln.startswith("best:")]
    return f"{obj['category']:10s} {obj['obj_id'][:8]} rc={rc} {best[-1] if best else 'no result'}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--model", default=TASK_MODEL)
    ap.add_argument("-j", type=int, default=5)
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--extended", action="store_true",
                    help="the same runs with --extended-primitives, into runs/evolve/teacher_extended/")
    ap.add_argument("--keys", nargs="*", help="only these objects (id prefixes)")
    args = ap.parse_args()

    out_root = OUT_EXTENDED if args.extended else OUT
    objects = sorted(splits.load_objects(args.split).values(), key=lambda o: (o["category"], o["obj_id"]))
    if args.keys:
        objects = [o for o in objects if any(o["obj_id"].startswith(k) for k in args.keys)]
    guard.assert_not_test([o["obj_id"] for o in objects] + [o["npz"] for o in objects])
    todo = [o for o in objects if not (out_root / o["obj_id"] / "report.json").exists()]
    hours = len(todo) * MINUTES_PER_OBJECT / max(args.j, 1) / 60
    print(f"{len(objects)} {args.split} objects, {len(todo)} to run with {args.model}: about "
          f"{CALLS_PER_OBJECT * len(todo)} calls, about {hours:.1f} h at {args.j} in parallel")
    print("config: physdec run <000.jpg> --gt-npz <pointcloud.npz> " + " ".join(FULLPHYS)
          + (" --extended-primitives" if args.extended else "") + f" --review-model {TEACHER_REVIEW_MODEL}")
    if todo and not args.yes:
        print("not starting without --yes")
        return 0
    with ThreadPoolExecutor(max_workers=args.j) as pool:
        for line in pool.map(lambda o: run_one(o, args.model, out_root, args.extended), objects):
            print(line, flush=True)
    done = sum((out_root / o["obj_id"] / "report.json").exists() for o in objects)
    print(f"{done}/{len(objects)} finished in {out_root}")
    return 0 if done == len(objects) else 1


if __name__ == "__main__":
    raise SystemExit(main())
