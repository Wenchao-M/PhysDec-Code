#!/usr/bin/env python3
"""PhysDec-Loop on a manifest of objects (``physdec run --gt-npz ...``) through the Message Batches API (half price).

In the code the loop is called the *teacher*: its corrections are what self-evolution learns from.

The loop is a chain of dependent calls -- analyse, propose, then per refinement
round a critique, with the VLM reviewer grading every round in between -- and
each needs the local scoring of the reply before it. So it runs as
``serve_batch.py`` does: every object's next call goes into one batch, and
when the replies are back the call after is found by replaying
``PrimitiveAgent.run`` itself with clients that answer from the stored replies
and stop at the first call they have none for. The task model and the reviewer
share one call numbering per object, so a reply is found by its place in the
run whichever model wrote it; each batch holds one model.

A replay redoes the local work of every round before the one it stops at --
pose search, Chamfer alignment, drop test, renders -- so that work is cached
per object under ``<out>/memo/`` by the primitives it was done for, and a
replay only computes the new round. Replays run in parallel processes.

The configuration is the round-2 teacher (``teacher_runs.py --extended``):
four views, Chamfer feedback against the true surface, the error map, the
physics image, materials, extended primitives, three refinement rounds; plus
the photo's camera from cameras.npz and the VLM review (two grades a round).
Each object's run lands in ``<out>/<key>/`` exactly as ``physdec run`` writes it,
with ``transcript.jsonl`` and ``review_transcript.jsonl``.

The ground truth this reads makes it a diagnostic: on test objects its results
are for comparison only and must never feed a library or an evolution round.

Usage:
    python scripts/teacher_batch.py --keys sf_chair_12          # plan, no calls
    python scripts/teacher_batch.py --keys sf_chair_12 --yes    # submit, wait, repeat until done
    python scripts/teacher_batch.py --keys sf_chair_12 --yes --live  # the same, no batches (2x cost)
    python scripts/teacher_batch.py --manifest data/evolve/test_sf585.json --out runs/loop --yes
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from physdec.llm import AnthropicClient, Transcript  # noqa: E402
from serve_batch import MAX_ATTEMPTS, Deferred, Run, describe, spend, vendor  # noqa: E402

MESSAGES_URL = "https://api.anthropic.com/v1/messages"
EXTRA_VIEWS = 3
REFINE_ROUNDS = 3
# Critique turns carry the whole conversation's images; uploads past ~30 MB have broken off
# mid-way (SSL bad record MAC), so a round goes up in batches of at most this.
UPLOAD_BYTES = 25 * 2**20


# -- replay clients ------------------------------------------------------------------------------


class Seq:
    """One object's stored replies and the running call number, shared by its clients."""

    def __init__(self, replies: dict[int, dict]):
        self.replies, self.n = replies, 0


class _Seq:
    """The HTTP post replaced: the k-th call of the run, by whichever client sharing
    ``seq``, is answered from ``seq.replies[k]``, and the first unanswered one raises
    Deferred carrying the payload it would have posted."""

    def _post(self, url: str, payload: dict) -> dict:
        self.seq.n += 1
        if self.seq.n in self.seq.replies:
            return self.seq.replies[self.seq.n]
        raise Deferred(self.seq.n, payload)


class SeqClient(_Seq, AnthropicClient):
    """AnthropicClient answered from ``seq`` (see _Seq)."""

    def __init__(self, model: str, seq: Seq):
        super().__init__(model=model, api_key="")
        self.seq = seq


# -- the local work, cached ------------------------------------------------------------------------

_MEMO: dict = {"dir": None}


def _plain(x):
    """A JSON-able stand-in for ``x``, for hashing."""
    import numpy as np

    from physdec.superquadric import PrimitiveSet

    if isinstance(x, PrimitiveSet):
        return x.to_dict()
    if isinstance(x, np.ndarray):
        return hashlib.sha1(np.ascontiguousarray(x).tobytes()).hexdigest() + str(x.shape)
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, tuple) and hasattr(x, "_fields"):  # PhotoView
        return list(x)
    raise TypeError(f"cannot hash {type(x).__name__}")


def _key(name: str, parts) -> Path:
    h = hashlib.sha1(json.dumps(parts, sort_keys=True, default=_plain).encode()).hexdigest()[:24]
    return _MEMO["dir"] / f"{name}-{h}.pkl"


def _cached(name: str, fn, key_of):
    def wrapped(*a, **kw):
        if _MEMO["dir"] is None:
            return fn(*a, **kw)
        p = _key(name, key_of(*a, **kw))
        if p.exists():
            return pickle.loads(p.read_bytes())
        out = fn(*a, **kw)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(pickle.dumps(out))
        return out

    return wrapped


def _install_memo() -> None:
    """Cache, per object, every piece of a round's local work that a replay would redo.
    Keyed by the primitives and whatever else the function reads; ``_score``'s one
    side effect, the Chamfer alignment it leaves on the agent, is cached with it."""
    from physdec import agent as A
    from physdec import vlm_eval as V

    orig_score = A.PrimitiveAgent._score

    def score_with_xform(self, ps, views, target_mask, camera=None, extra_views=(), expect_standing=True,
                         gt_points=None, support=None):
        score, metrics = orig_score(self, ps, views, target_mask, camera, extra_views, expect_standing, gt_points,
                                    support)
        return score, metrics, self._gt_xform

    # the support only where it picks a test, so a standing object keeps the keys it had
    # before the support checks joined the loop
    cached_score = _cached("score", score_with_xform,
                           lambda self, ps, views, target_mask, camera=None, extra_views=(), expect_standing=True,
                           gt_points=None, support=None: [ps, camera, expect_standing, gt_points is not None]
                           + ([] if expect_standing else [support]))

    def score(self, *a, **kw):
        s, metrics, self._gt_xform = cached_score(self, *a, **kw)
        return s, metrics

    A.PrimitiveAgent._score = score
    A.PrimitiveAgent._views_for = _cached("views", A.PrimitiveAgent._views_for,
                                          lambda self, ps, camera: [ps, camera])
    A.physics_sheet = _cached("physics_sheet", A.physics_sheet, lambda ps, *a, **kw: [ps])
    A.chamfer_error_sheet = _cached("error_sheet", A.chamfer_error_sheet,
                                    lambda ps, gt, xform, *a, **kw: [ps, xform])
    V.views_for = _cached("review_views", V.views_for,
                          lambda ps, photos, pose, guess: [ps, [str(p) for p in photos], pose, guess])
    V.candidate_sheet = _cached("review_sheet", V.candidate_sheet,
                                lambda ps, camera, views=None, tile=384: [ps, camera, views or [], tile])


# -- one object ------------------------------------------------------------------------------------


def replay(key: str, obj: dict, out_root: str, opts: dict) -> dict:
    """Run one object's teacher loop as far as its stored replies go.
    Returns {"status": "done" | "deferred" | "error", ...}; runs in a worker process."""
    from physdec.agent import PrimitiveAgent
    from physdec.imaging import choy_companion_views

    out_root = Path(out_root)
    run = Run(out_root)
    out = out_root / key
    _MEMO["dir"] = out_root / "memo" / key
    seq = Seq(run.replies(key))
    task = SeqClient(opts["model"], seq)
    task.transcript = Transcript(out_root / "parts" / f"{key}.transcript.jsonl")
    review = SeqClient(opts["review_model"], seq)
    review.transcript = Transcript(out_root / "parts" / f"{key}.review_transcript.jsonl")
    log_path = out_root / "logs" / f"{key}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log:
        agent = PrimitiveAgent(task, refine_rounds=REFINE_ROUNDS, physics_image=True, gt_error_image=True,
                               extended_primitives=True, known_camera=opts["known_camera"], review_client=review,
                               review_samples=opts["review_samples"], iou_feedback=False,
                               assets_dir=ROOT / ".physdec_assets", logger=lambda m: log.write(m + "\n"))
        try:
            image = ROOT / obj["image"]
            extra = choy_companion_views(image, opts["extra_views"])
            agent.run(image, out, extra_views=extra, gt_npz=ROOT / obj["npz"])
        except Deferred as d:
            return {"status": "deferred", "call": d.call, "payload": d.payload}
        except Exception as exc:  # an unusable reply is a result, as in serve_batch.py
            log.write(traceback.format_exc())
            (out / "error.json").parent.mkdir(parents=True, exist_ok=True)
            (out / "error.json").write_text(json.dumps({"error": f"{type(exc).__name__}: {exc}"}, indent=1))
            return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
    for name in ("transcript.jsonl", "review_transcript.jsonl"):
        part = out_root / "parts" / f"{key}.{name}"
        if part.exists():
            part.replace(out / name)
    return {"status": "done", "calls": seq.n}


def next_round(run: Run, objs: list[dict], opts: dict, pool: ProcessPoolExecutor) -> tuple[list[dict], dict]:
    """Finish every object its replies complete; return the requests the rest need next."""
    tally = {"done": 0, "errors": 0, "in_flight": 0, "gave_up": 0}
    in_flight = run.in_flight()
    todo = []
    for obj in objs:
        key = obj["key"]
        if (run.out / key / "report.json").exists():
            tally["done"] += 1
        elif (run.out / key / "error.json").exists():
            tally["errors"] += 1
        elif any(cid.startswith(f"{key}-c") for cid in in_flight):
            tally["in_flight"] += 1
        else:
            todo.append(obj)
    futures = {o["key"]: pool.submit(replay, o["key"], o, str(run.out), opts) for o in todo}
    requests = []
    for key, fut in futures.items():
        try:
            r = fut.result()
        except Exception as exc:  # the worker died, not the run: tried again next round
            print(f"  {key}: replay failed -- {type(exc).__name__}: {exc}", flush=True)
            tally["errors"] += 1
            continue
        if r["status"] == "deferred":
            fails = len(run.failures(key, r["call"]))
            if fails >= MAX_ATTEMPTS:
                tally["gave_up"] += 1
                continue
            requests.append({"custom_id": f"{key}-c{r['call']}-a{fails + 1}", "params": r["payload"],
                             "_where": [key, r["call"]]})
        else:
            tally["done" if r["status"] == "done" else "errors"] += 1
            print(f"  {key}: {r['status']}" + (f" after {r['calls']} calls" if r["status"] == "done"
                                                else f" -- {r['error'][:200]}"), flush=True)
    return requests, tally


def post_live(run: Run, requests: list[dict]) -> None:
    """Answer this round's requests through the Messages API at standard rates instead
    of by batch, storing each reply where a collected batch would; for a slow batch
    queue. The calls answered so are listed in ``<out>/live_calls.json``."""
    from concurrent.futures import ThreadPoolExecutor

    from serve_batch import _request

    live_path = run.out / "live_calls.json"
    live = json.loads(live_path.read_text()) if live_path.exists() else []

    def one(r):
        return r["_where"], _request("POST", MESSAGES_URL, json=r["params"]).json()

    with ThreadPoolExecutor(max_workers=8) as ex:
        for (key, call), reply in ex.map(one, requests):
            d = run.replies_dir / key
            d.mkdir(parents=True, exist_ok=True)
            (d / f"call_{call}.json").write_text(json.dumps(reply))
            live.append([key, call])
    live_path.write_text(json.dumps(live))
    print(f"  answered {len(requests)} requests live", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(ROOT / "data" / "evolve" / "test_sf585.json"))
    ap.add_argument("--keys", nargs="*", help="only these objects of the manifest")
    ap.add_argument("--limit", type=int, default=None, help="only the first N objects")
    ap.add_argument("--out", default=str(ROOT / "runs" / "loop"))
    ap.add_argument("--model", default=None, help="the task model, a Claude model (default: TASK_MODEL)")
    ap.add_argument("--review-model", default=None, help="the VLM reviewer, a Claude model (default: TEACHER_REVIEW_MODEL)")
    ap.add_argument("--review-samples", type=int, default=None,
                    help="review grades per round, averaged; default TEACHER_REVIEW_SAMPLES")
    ap.add_argument("--known-camera", action=argparse.BooleanOptionalAction, default=True,
                    help="give the model the photo's camera from cameras.npz (default on)")
    ap.add_argument("-j", type=int, default=6, help="replays in parallel")
    ap.add_argument("--yes", action="store_true", help="submit batches (costs money)")
    ap.add_argument("--no-wait", action="store_true", help="submit one round and exit")
    ap.add_argument("--live", action="store_true",
                    help="with --yes: send requests one by one at standard rates, not by batch (twice the cost)")
    ap.add_argument("--poll", type=float, default=60.0, help="seconds between status checks")
    args = ap.parse_args()
    from physdec.evolve.config import TASK_MODEL, TEACHER_REVIEW_MODEL, TEACHER_REVIEW_SAMPLES

    args.model = args.model or TASK_MODEL
    args.review_model = args.review_model or TEACHER_REVIEW_MODEL
    for m in (args.model, args.review_model):
        if vendor(m) != "anthropic":
            raise SystemExit(f"{m}: teacher_batch.py runs Claude models only")
    opts = {"model": args.model, "known_camera": args.known_camera, "review_model": args.review_model,
            "review_samples": args.review_samples or TEACHER_REVIEW_SAMPLES, "extra_views": EXTRA_VIEWS}

    objs = json.loads(Path(args.manifest).read_text())["objects"]
    if args.keys:
        missing = set(args.keys) - {o["key"] for o in objs}
        if missing:
            raise SystemExit(f"not in the manifest: {sorted(missing)}")
        objs = [o for o in objs if o["key"] in args.keys]
    objs = objs[: args.limit] if args.limit else objs
    run = Run(Path(args.out))
    run.out.mkdir(parents=True, exist_ok=True)
    (run.out / "config.json").write_text(json.dumps(
        {**opts, "manifest": args.manifest, "refine_rounds": REFINE_ROUNDS,
         "flags": "--gt-npz --gt-error-image --physics-image --extended-primitives"},
        indent=1))
    print(f"{len(objs)} objects from {args.manifest}; {opts} -> {run.out}", flush=True)

    round_no = 0
    with ProcessPoolExecutor(max_workers=args.j, initializer=_install_memo) as pool:
        while True:
            if args.yes and run.in_flight():
                run.collect(wait=not args.no_wait, poll=args.poll)
                if run.in_flight():
                    print("batches still running; rerun to collect")
                    return 0
            requests, tally = next_round(run, objs, opts, pool)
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
    print(f"done: {tally['done']} finished, {tally['errors']} failed, "
          f"{tally['gave_up']} gave up after {MAX_ATTEMPTS} failed attempts -> {run.out}")
    print("spend: " + spend(run, args.model))
    if (run.out / "live_calls.json").exists():
        n = len(json.loads((run.out / "live_calls.json").read_text()))
        print(f"  {n} of these replies were answered live, at twice the batch rate (live_calls.json)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
