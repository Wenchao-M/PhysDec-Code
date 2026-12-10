#!/usr/bin/env python3
"""Grade finished results on the VLM rubric through the Message Batches API (half price).

Each result is graded as the self-evolution evaluator grades a candidate
(``evaluator.rubric_review``): its pose fitted to the photos' outlines, drawn in
its materials through each photo's camera, ``--samples`` independent grades,
the mean overall counting and the first usable grade's criteria kept.

A condition is ``NAME=DIR[,DIR...][@rN]``. A directory holds served results
(``<key>.json``, as serve_batch.py writes them) or teacher runs
(``<key>/report.json``); several are searched in order, and ``@rN`` grades
round N of a teacher run instead of the delivered round.

It runs in rounds, as serve_batch.py does: every grade is replayed from the
stored replies, and one that does not parse is asked again, with vlm_eval's
retry note, in the next batch. Grades land in ``<out>/<NAME>/<key>.json``.

A gpt-* ``--model`` grades through OpenAI's Batch API (``--reasoning-effort low`` for its lightest reasoning).

Usage:
    python scripts/rubric_batch.py --manifest data/evolve/test_sf585.json \\
        --cond evolved=runs/evolved loop=runs/loop base=runs/loop@r0 \\
        --out runs/rubric                                 # plan, no calls
    ... --yes                                             # submit, wait, repeat until done
    ... --yes --live                                      # the same, no batches (2x cost)
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from serve_batch import MAX_ATTEMPTS, Run, describe, spend  # noqa: E402
from teacher_batch import Deferred, Seq, post_live, seq_client  # noqa: E402

# Every request carries five images, so a round is large; one 79 MB upload broke off
# mid-way (SSL bad record MAC) where the 20-30 MB teacher batches never have.
UPLOAD_BYTES = 25 * 2**20


def parse_cond(spec: str) -> dict:
    name, _, rest = spec.partition("=")
    if not name or not rest:
        raise SystemExit(f"--cond wants NAME=DIR[,DIR...][@rN], not {spec!r}")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):  # it goes into the batch custom_id
        raise SystemExit(f"condition names take letters, digits, _ and - only, not {name!r}")
    dirs, _, rnd = rest.partition("@")
    if rnd and not (rnd.startswith("r") and rnd[1:].isdigit()):
        raise SystemExit(f"round must be @rN, not @{rnd}")
    return {"name": name, "dirs": [str(Path(d)) for d in dirs.split(",")], "round": int(rnd[1:]) if rnd else None}


def rkey(name: str, key: str, k) -> str:
    """One grade's key among the replies and in batch custom_ids (letters, digits, _ and - only)."""
    return f"{name}__{key}__s{k}"


def load(cond: dict, obj: dict):
    """(primitives, camera, source) of ``obj`` under ``cond``; None when it has no usable result."""
    from physdec.superquadric import PrimitiveSet

    key = obj["key"]
    for d in map(Path, cond["dirs"]):
        served = d / f"{key}.json"
        if served.exists():
            r = json.loads(served.read_text())
            if "error" in r or cond["round"] is not None:
                return None
            camera = (r.get("analysis") or {}).get("camera")
            if camera is None:  # a result without the analysed camera: the photo's known camera
                from physdec.prompts import known_camera

                known = known_camera(ROOT / obj["views"][0])
                camera = known[0] if known else None
            return (PrimitiveSet.from_dict({"category": r.get("category"), "primitives": r["primitives"]}),
                    camera, str(served))
        report = d / key / "report.json"
        if report.exists():
            rep = json.loads(report.read_text())
            idx = rep["best_round"] if cond["round"] is None else cond["round"]
            rd = d / key / "rounds" / f"round_{idx}.json"
            if not rd.exists():
                return None
            camera = (rep.get("analysis") or {}).get("camera")
            if rep.get("camera_source") == "cameras.npz":
                # the measured camera, which the run copied, but of photo 1: a single-view run saw another render
                from physdec.prompts import known_camera

                camera = known_camera(ROOT / obj["views"][0])[0]
            return PrimitiveSet.from_dict(json.loads(rd.read_text())), camera, f"{d / key} round {idx}"
    return None


def prepare(cond: dict, obj: dict, out: str) -> dict | None:
    """The pose and the picture the judge sees, cached under ``<out>/prep/``. Runs in a worker."""
    p = Path(out) / "prep" / cond["name"] / f"{obj['key']}.pkl"
    if p.exists():
        return pickle.loads(p.read_bytes())
    from physdec import vlm_eval
    from physdec.agent import _clean_camera
    from physdec.evolve.evaluator import silhouette_views
    from physdec.imaging import best_pose_iou_multi

    got = load(cond, obj)
    if got is None:
        return None
    ps, raw_camera, source = got
    camera = _clean_camera(raw_camera)
    images = [ROOT / v for v in obj["views"]]
    iou, az, el, _ = best_pose_iou_multi(silhouette_views(images), ps)
    pose = {"azimuth_deg": float(az), "elevation_deg": float(el)}
    views = vlm_eval.views_for(ps, images, pose, camera.get("azimuth_deg"))
    prep = {"ps": ps, "camera": camera, "views": views, "pose": pose, "silhouette_iou": float(iou),
            "source": source, "sheet": vlm_eval.candidate_sheet(ps, camera, views) if views else None}
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(pickle.dumps(prep))
    return prep


def replay(name: str, key: str, k: int, obj: dict, out: str, model: str, effort: str | None = None) -> dict:
    """Grade sample ``k`` as far as its stored replies go. Runs in a worker."""
    from physdec import vlm_eval
    from physdec.imaging import load_image

    prep = pickle.loads((Path(out) / "prep" / name / f"{key}.pkl").read_bytes())
    run = Run(Path(out))
    seq = Seq(run.replies(rkey(name, key, k)))
    photos = [load_image(ROOT / v) for v in obj["views"]]
    try:
        g = vlm_eval.grade(photos, (prep["ps"], prep["camera"], prep["views"]), seq_client(model, seq, effort),
                           sample=k, sheet=prep["sheet"])
    except Deferred as d:
        return {"status": "deferred", "call": d.call, "payload": d.payload}
    return {"status": "done", "grade": g}


def finish(name: str, key: str, prep: dict, grades: list[dict]) -> dict:
    from physdec.vlm_eval import RUBRIC_WEIGHTS

    good = [g for g in grades if g.get("available")]
    out = {"available": bool(good), "source": prep["source"], "camera": prep["camera"], "pose": prep["pose"],
           "silhouette_iou": prep["silhouette_iou"], "errors": [g.get("error", "") for g in grades if not g.get("available")]}
    if good:
        out.update({"overall": sum(g["overall"] for g in good) / len(good), "samples": [g["overall"] for g in good],
                    "orientation": good[0]["orientation"], "major_parts": good[0]["major_parts"],
                    **{c: good[0][c] for c in RUBRIC_WEIGHTS}})
    return out


def next_round(run: Run, conds: list[dict], objs: list[dict], args, pool) -> tuple[list[dict], dict]:
    """Write every grade its replies complete; return the requests the rest need next."""
    tally = {"done": 0, "no_result": 0, "in_flight": 0, "gave_up": 0}
    in_flight = run.in_flight()
    todo = [(c, o) for c in conds for o in objs if not (run.out / c["name"] / f"{o['key']}.json").exists()]
    tally["done"] = len(conds) * len(objs) - len(todo)
    preps = dict(zip([(c["name"], o["key"]) for c, o in todo],
                     pool.map(prepare, [c for c, _ in todo], [o for _, o in todo], [str(run.out)] * len(todo))))
    jobs = {}
    for (name, key), prep in preps.items():
        if prep is None:
            tally["no_result"] += 1
            continue
        if any(cid.startswith(rkey(name, key, "")) for cid in in_flight):
            tally["in_flight"] += 1
            continue
        obj = next(o for o in objs if o["key"] == key)
        for k in range(1, args.samples + 1):
            jobs[(name, key, k)] = pool.submit(replay, name, key, k, obj, str(run.out), args.model,
                                               args.reasoning_effort)
    requests, grades = [], {}
    for (name, key, k), fut in jobs.items():
        try:
            r = fut.result()
        except Exception:  # the worker died, not the run: tried again next round
            print(f"  {name}/{key} s{k}: replay failed\n{traceback.format_exc()}", flush=True)
            continue
        rk = rkey(name, key, k)
        if r["status"] == "deferred":
            fails = len(run.failures(rk, r["call"]))
            if fails < MAX_ATTEMPTS:
                requests.append({"custom_id": f"{rk}-c{r['call']}-a{fails + 1}", "params": r["payload"],
                                 "_where": [rk, r["call"]]})
                continue
            r = {"grade": {"available": False, "error": f"request failed {fails} times"}}
            tally["gave_up"] += 1
        grades.setdefault((name, key), {})[k] = r["grade"]
    for (name, key), got in grades.items():
        if len(got) == args.samples:  # every sample answered or given up
            dest = run.out / name / f"{key}.json"
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps(finish(name, key, preps[(name, key)], [got[k] for k in sorted(got)]),
                                       indent=1, default=float))
            tally["done"] += 1
    return requests, tally


def report(run: Run, conds: list[dict], objs: list[dict]) -> None:
    for c in conds:
        rows = [json.loads(p.read_text()) for o in objs if (p := run.out / c["name"] / f"{o['key']}.json").exists()]
        good = [r["overall"] for r in rows if r.get("available")]
        mean = f"{sum(good) / len(good):.1f}" if good else "-"
        print(f"  {c['name']:<14} {len(good)}/{len(objs)} graded, mean overall {mean}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(ROOT / "data" / "evolve" / "test_sf585.json"))
    ap.add_argument("--cond", nargs="+", required=True, help="NAME=DIR[,DIR...][@rN]")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=None, help="default: HOLDOUT_JUDGE_MODEL; a gpt-* model is served by OpenAI")
    ap.add_argument("--reasoning-effort", default=None, help="a gpt-* judge's reasoning_effort (default: its own)")
    ap.add_argument("--samples", type=int, default=None, help="grades per result, averaged; default AB_RUBRIC_SAMPLES")
    ap.add_argument("-j", type=int, default=6, help="worker processes")
    ap.add_argument("--yes", action="store_true", help="submit batches (costs money)")
    ap.add_argument("--no-wait", action="store_true", help="submit one round and exit")
    ap.add_argument("--live", action="store_true",
                    help="with --yes: answer each round through the Messages API at standard rates, not by batch")
    ap.add_argument("--poll", type=float, default=60.0, help="seconds between status checks")
    args = ap.parse_args()
    from physdec.evolve.config import AB_RUBRIC_SAMPLES, HOLDOUT_JUDGE_MODEL

    args.model = args.model or HOLDOUT_JUDGE_MODEL
    args.samples = args.samples or AB_RUBRIC_SAMPLES
    conds = [parse_cond(s) for s in args.cond]
    objs = json.loads(Path(args.manifest).read_text())["objects"]
    run = Run(Path(args.out))
    run.out.mkdir(parents=True, exist_ok=True)
    cfg_path = run.out / "config.json"  # conditions graded by earlier invocations are kept
    old = json.loads(cfg_path.read_text()).get("conditions", []) if cfg_path.exists() else []
    merged = {c["name"]: c for c in old + conds}
    cfg_path.write_text(json.dumps({"manifest": args.manifest, "model": args.model, "samples": args.samples,
                                    "reasoning_effort": args.reasoning_effort, "conditions": list(merged.values())},
                                   indent=1))
    print(f"{len(conds)} conditions x {len(objs)} objects, {args.samples} {args.model} grades each -> {run.out}",
          flush=True)

    round_no = 0
    with ProcessPoolExecutor(max_workers=args.j) as pool:
        while True:
            if args.yes and run.in_flight():
                run.collect(wait=not args.no_wait, poll=args.poll)
                if run.in_flight():
                    print("batches still running; rerun to collect")
                    return 0
            requests, tally = next_round(run, conds, objs, args, pool)
            print(f"round {round_no}: {tally}", flush=True)
            if not requests:
                break
            print("  next: " + describe(requests), flush=True)
            if not args.yes:
                print("not submitting anything without --yes")
                return 0
            if args.live:
                post_live(run, requests)
            else:
                run.submit(requests, max_bytes=UPLOAD_BYTES)
            round_no += 1
            if args.no_wait and not args.live:
                print("submitted; rerun (without --no-wait to block) to collect")
                return 0
    report(run, conds, objs)
    print("spend: " + spend(run, args.model))
    if (run.out / "live_calls.json").exists():
        n = len(json.loads((run.out / "live_calls.json").read_text()))
        print(f"  {n} of these replies were answered live, at twice the batch rate (live_calls.json)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
