#!/usr/bin/env python3
"""PhysDec-Evolved ("serving") on a manifest of objects, through Anthropic's Message Batches API (half price).

``Run`` here also drives OpenAI's Batch API for ``gpt-*`` models (teacher_batch.py, rubric_batch.py):
one batch per model, sent to whichever vendor serves it, the replies stored alike.

Serving is two dependent calls -- analyse, then propose with what the library
retrieves for that analysis -- so the run goes in rounds: every object's next
call goes into one batch, and when the replies are back the round after is found
by replaying ``serve()`` itself with a client that answers from the stored
replies and stops at the first call it has no reply for. The requests are
therefore exactly what ``physdec serve`` sends (the same ``AnthropicClient``
payload, thinking budget and JSON repair turns) and the post-processing is the
same code; a JSON repair is just one more round.

Resumable: replies are kept per object and call under ``<out>/replies/`` and the
batches in flight in ``<out>/batches.json``; a rerun collects what is in flight
before it submits anything. Writes ``<out>/<key>.json``
(``ServeResult.to_dict()`` plus the batch ids) and ``<key>.transcript.jsonl``.
No scoring.

Usage:
    python scripts/serve_batch.py                  # plan: what the next round would send, no calls
    python scripts/serve_batch.py --yes            # submit, wait, repeat until every object is served
    python scripts/serve_batch.py --yes --no-wait  # submit one round and exit; rerun to collect
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from physdec.llm import AnthropicClient, Transcript  # noqa: E402

BATCHES_URL = "https://api.anthropic.com/v1/messages/batches"
OPENAI = "https://api.openai.com/v1"
MAX_BATCH_BYTES = 200 * 2**20  # the API takes 256 MB per batch (OpenAI: 200 MB per input file)
MAX_ATTEMPTS = 3  # an errored / expired request is resubmitted this many times in all
# USD per million tokens (input, output) at standard rates, platform.claude.com pricing as of
# 2026-10-20; the Batch API charges half. Only for the printed cost estimate.
# gpt-6.1-sol: OpenAI's launch post as of 2026-11-03 ($0.10 cached input), Batch half price too.
PRICES = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "gpt-6.1-sol": (2.0, 10.0)}
CACHED_SHARE = {"gpt-6.1-sol": 0.05}  # cached input as a share of the input price


def vendor(model: str) -> str:
    return "openai" if model.startswith("gpt-") else "anthropic"


class Deferred(BaseException):
    """The call ``serve()`` is about to make has no reply yet. A BaseException so
    that nothing inside ``serve()`` that catches Exception can swallow it."""

    def __init__(self, call: int, payload: dict):
        super().__init__(f"call {call} has no reply yet")
        self.call, self.payload = call, payload


class ReplayClient(AnthropicClient):
    """AnthropicClient with the HTTP post replaced: call k is answered from
    ``replies[k]`` (a Messages API response), and the first unanswered call
    raises Deferred carrying the exact payload it would have posted."""

    def __init__(self, model: str, replies: dict[int, dict]):
        super().__init__(model=model, api_key="")
        self.replies = replies

    def _post(self, url: str, payload: dict) -> dict:
        if self._calls in self.replies:  # ask() counts the call before posting it
            return self.replies[self._calls]
        raise Deferred(self._calls, payload)


def _headers(who: str = "anthropic") -> dict[str, str]:
    if who == "openai":
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise SystemExit("set OPENAI_API_KEY")
        return {"authorization": f"Bearer {key}"}
    key = os.environ.get("PHYSDEC_LLM_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise SystemExit("set ANTHROPIC_API_KEY (or PHYSDEC_LLM_API_KEY)")
    h = {"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
    if os.environ.get("ANTHROPIC_WORKSPACE_ID"):  # a user key not scoped to a workspace needs one
        h["anthropic-workspace-id"] = os.environ["ANTHROPIC_WORKSPACE_ID"]
    return h


def _request(method: str, url: str, who: str = "anthropic", **kw):
    import httpx

    for attempt in range(6):
        try:
            resp = httpx.request(method, url, headers=_headers(who), timeout=600.0, **kw)
        except httpx.TransportError as exc:
            err = str(exc)
        else:
            if resp.status_code < 400:
                return resp
            err = f"HTTP {resp.status_code}: {resp.text[:400]}"
            if resp.status_code not in (429, 500, 502, 503, 504, 529):
                raise SystemExit(f"{method} {url}: {err}")
        time.sleep(min(2**attempt, 30))
    raise SystemExit(f"{method} {url} failed: {err}")


class Run:
    """One output directory: replies, batches in flight, results."""

    def __init__(self, out: Path):
        self.out = out
        self.replies_dir = out / "replies"
        self.state_path = out / "batches.json"
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {"batches": []}

    def save(self) -> None:
        self.out.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1))
        tmp.replace(self.state_path)

    def replies(self, key: str) -> dict[int, dict]:
        d = self.replies_dir / key
        return {int(p.stem.split("_")[1]): json.loads(p.read_text()) for p in d.glob("call_*.json")} if d.exists() else {}

    def failures(self, key: str, call: int) -> list[dict]:
        p = self.replies_dir / key / f"failed_{call}.json"
        return json.loads(p.read_text()) if p.exists() else []

    def in_flight(self) -> set[str]:
        return {cid for b in self.state["batches"] if not b.get("collected") for cid in b["custom_ids"]}

    # -- the API ---------------------------------------------------------------------------------

    def submit(self, requests: list[dict], max_bytes: int = MAX_BATCH_BYTES) -> list[str]:
        chunks = []
        for model in sorted({r["params"]["model"] for r in requests}):  # one model per batch
            chunk, size = [], 0
            for r in (r for r in requests if r["params"]["model"] == model):
                n = len(json.dumps(r))
                if chunk and size + n > max_bytes:
                    chunks.append(chunk)
                    chunk, size = [], 0
                chunk.append(r)
                size += n
            chunks += [chunk] if chunk else []
        ids = []
        for chunk in chunks:
            who = vendor(chunk[0]["params"]["model"])
            if who == "openai":  # a JSONL file of /v1/chat/completions requests, then a batch over it
                lines = "\n".join(json.dumps({"custom_id": r["custom_id"], "method": "POST",
                                              "url": "/v1/chat/completions", "body": r["params"]}) for r in chunk)
                f = _request("POST", f"{OPENAI}/files", who, data={"purpose": "batch"},
                             files={"file": ("batch.jsonl", lines.encode(), "application/jsonl")}).json()
                b = _request("POST", f"{OPENAI}/batches", who, json={"input_file_id": f["id"], "completion_window": "24h",
                                                                   "endpoint": "/v1/chat/completions"}).json()
            else:
                body = {"requests": [{"custom_id": r["custom_id"], "params": r["params"]} for r in chunk]}
                b = _request("POST", BATCHES_URL, json=body).json()
            self.state["batches"].append({"id": b["id"], "vendor": who, "submitted": time.strftime("%Y-%m-%d %H:%M:%S"),
                                          "custom_ids": [r["custom_id"] for r in chunk],
                                          "map": {r["custom_id"]: r["_where"] for r in chunk}})
            self.save()
            ids.append(b["id"])
            print(f"  submitted {b['id']}: {len(chunk)} requests", flush=True)
        return ids

    def _store(self, b: dict, cid: str, reply: dict | None, failure: dict | None) -> bool:
        key, call = b["map"][cid]
        d = self.replies_dir / key
        d.mkdir(parents=True, exist_ok=True)
        if reply is not None:
            (d / f"call_{call}.json").write_text(json.dumps(reply))
            return True
        # errored / expired / canceled: resubmitted next round, up to MAX_ATTEMPTS
        fails = self.failures(key, call) + [{"batch": b["id"], **failure}]
        (d / f"failed_{call}.json").write_text(json.dumps(fails, indent=1))
        return False

    def _collect_openai(self, b: dict, wait: bool, poll: float) -> bool:
        """One OpenAI batch: its replies stored once it is over. False while it runs (and not ``wait``)."""
        while True:
            info = _request("GET", f"{OPENAI}/batches/{b['id']}", "openai").json()
            counts = info.get("request_counts", {})
            if info["status"] in ("completed", "failed", "expired", "cancelled"):
                break
            print(f"  {b['id']}: {info['status']} {counts}", flush=True)
            if not wait:
                return False
            time.sleep(poll)
        seen, n_ok = set(), 0
        for fid in (info.get("output_file_id"), info.get("error_file_id")):
            if not fid:
                continue
            for line in _request("GET", f"{OPENAI}/files/{fid}/content", "openai").text.splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                seen.add(r["custom_id"])
                resp = r.get("response") or {}
                ok = resp.get("status_code") == 200
                n_ok += self._store(b, r["custom_id"], resp["body"] if ok else None,
                                    None if ok else {"type": "errored", "error": r.get("error") or resp.get("body")})
        for cid in set(b["custom_ids"]) - seen:  # a failed or expired batch answers nothing for these
            self._store(b, cid, None, {"type": info["status"], "error": info.get("errors")})
        b["collected"], b["counts"] = True, counts
        self.save()
        print(f"  collected {b['id']}: {n_ok}/{len(b['custom_ids'])} succeeded {counts}", flush=True)
        return True

    def collect(self, wait: bool, poll: float) -> None:
        for b in self.state["batches"]:
            if b.get("collected"):
                continue
            if b.get("vendor") == "openai":
                if not self._collect_openai(b, wait, poll):
                    return
                continue
            while True:
                info = _request("GET", f"{BATCHES_URL}/{b['id']}").json()
                counts = info.get("request_counts", {})
                if info["processing_status"] == "ended":
                    break
                print(f"  {b['id']}: {info['processing_status']} {counts}", flush=True)
                if not wait:
                    return
                time.sleep(poll)
            n_ok = 0
            for line in _request("GET", info["results_url"]).text.splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                ok = r["result"]["type"] == "succeeded"
                n_ok += self._store(b, r["custom_id"], r["result"]["message"] if ok else None,
                                    None if ok else r["result"])
            b["collected"] = True
            b["counts"] = counts
            self.save()
            print(f"  collected {b['id']}: {n_ok}/{len(b['custom_ids'])} succeeded {counts}", flush=True)


def load_inputs(args):
    from physdec.evolve.library import Library

    export = json.loads(Path(args.components).read_text())
    components = export.get("components", export)
    variant = args.variant or export.get("variant", "serving")
    lib = args.library or export.get("library", "none")
    library = None
    if lib != "none":
        d = next((p for p in (Path(lib), ROOT / lib, ROOT / "library" / lib) if (p / "meta.json").exists()), None)
        if d is None:
            raise SystemExit(f"no library snapshot {lib!r}")
        library = Library.load(d)
    objs = json.loads(Path(args.manifest).read_text())["objects"]
    return objs, components, variant, library


def replay(run: Run, obj: dict, components, variant, library, args):
    """Serve one object as far as its stored replies go: its result, or Deferred."""
    from physdec.evolve.serve import ServeConfig, serve

    key = obj["key"]
    client = ReplayClient(args.model, run.replies(key))
    part = run.out / f"{key}.transcript.jsonl.part"
    client.transcript = Transcript(part)
    cfg = ServeConfig(model=args.model, variant=variant, max_primitives=args.max_primitives,
                      known_camera=args.known_camera)
    try:
        res = serve([ROOT / v for v in obj["views"]], components, library, cfg, client=client)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    part.replace(run.out / f"{key}.transcript.jsonl")
    return res


def next_round(run: Run, objs, components, variant, library, args) -> tuple[list[dict], dict]:
    """Write every object that its replies complete; return the requests the rest need next."""
    requests, tally = [], {"done": 0, "errors": 0, "in_flight": 0, "gave_up": 0}
    in_flight = run.in_flight()
    for obj in objs:
        key = obj["key"]
        dest = run.out / f"{key}.json"
        if dest.exists():
            tally["errors" if "error" in json.loads(dest.read_text()) else "done"] += 1
            continue
        if any(cid.startswith(f"{key}-c") for cid in in_flight):
            tally["in_flight"] += 1
            continue
        try:
            res = replay(run, obj, components, variant, library, args)
        except Deferred as d:
            if len(run.failures(key, d.call)) >= MAX_ATTEMPTS:
                tally["gave_up"] += 1
                continue
            cid = f"{key}-c{d.call}-a{len(run.failures(key, d.call)) + 1}"
            requests.append({"custom_id": cid, "params": d.payload, "_where": [key, d.call]})
            continue
        except Exception as exc:  # an unusable reply is a result: it is written as an error
            dest.write_text(json.dumps({"error": str(exc)}, indent=1))
            tally["errors"] += 1
            continue
        out = res.to_dict()
        out["seconds"] = None  # replay time, not the model's; the batches' timestamps are in batches.json
        out["batches"] = [b["id"] for b in run.state["batches"]
                          if any(cid.startswith(f"{key}-c") for cid in b["custom_ids"])]
        dest.write_text(json.dumps(out, indent=1))
        tally["done"] += 1
    return requests, tally


def spend(run: Run, model: str) -> str:
    """Tokens and cost of every reply stored in this output directory, at batch rates,
    per model (a reply names its own; ``model`` covers one that does not)."""
    from collections import defaultdict

    tally = defaultdict(lambda: [0, 0, 0, 0])  # replies, input, output, cache tokens
    for p in run.replies_dir.glob("*/call_*.json"):
        r = json.loads(p.read_text())
        u, row = r.get("usage", {}), tally[r.get("model") or model]
        row[0] += 1
        if "prompt_tokens" in u:  # OpenAI: cached input is part of prompt_tokens, reasoning of completion_tokens
            cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            row[1] += u["prompt_tokens"] - cached
            row[2] += u.get("completion_tokens", 0)
            row[3] += cached
            continue
        row[1] += u.get("input_tokens", 0)
        row[2] += u.get("output_tokens", 0)
        row[3] += u.get("cache_creation_input_tokens", 0) + u.get("cache_read_input_tokens", 0)
    lines = []
    for m, (n, tin, tout, cached) in sorted(tally.items()):
        line = f"{m}: {n} replies, {tin:,} input + {tout:,} output tokens"
        share = next((v for k, v in CACHED_SHARE.items() if m.startswith(k)), None)
        if cached:
            line += f" (+ {cached:,} cached input tokens" + (")" if share else ", priced separately)")
        price = next((v for k, v in PRICES.items() if m.startswith(k)), None)
        if price:
            usd = (tin * price[0] + cached * price[0] * (share or 0) + tout * price[1]) / 2e6
            line += f" = ${usd:.3f} at batch rates"
        lines.append(line)
    return "; ".join(lines) or "no replies"


def describe(requests: list[dict]) -> str:
    """Request count per call number, bytes, and a rough input-token estimate."""
    from collections import Counter

    calls = Counter(r["_where"][1] for r in requests)
    size = sum(len(json.dumps(r)) for r in requests)
    blocks = [(r, c) for r in requests for m in r["params"]["messages"]
              for c in (m["content"] if isinstance(m["content"], list) else [{"type": "text", "text": m["content"]}])]
    images = sum(1 for _, c in blocks if c["type"] in ("image", "image_url"))
    chars = sum(len(r["params"].get("system", "")) for r in requests) + sum(len(c.get("text", "")) for _, c in blocks)
    # A 384x384 image is about 197 tokens (w*h/750); text about 4 characters a token.
    tokens = images * 197 + chars / 4
    return (f"{len(requests)} requests (by call number: {dict(sorted(calls.items()))}), "
            f"{size / 2**20:.1f} MB, {images} images, about {tokens / 1e6:.2f}M input tokens")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(ROOT / "data" / "evolve" / "test_sf585.json"))
    ap.add_argument("--components", default=str(ROOT / "prompts" / "evolved" / "8cab1224ae2a.json"))
    ap.add_argument("--variant", default=None, help="default: the export's")
    ap.add_argument("--library", default=None, help="dir, hash or 'none'; default: the export's")
    ap.add_argument("--model", default=None, help="default: TASK_MODEL")
    ap.add_argument("--max-primitives", type=int, default=14)
    ap.add_argument("--out", default=str(ROOT / "runs" / "evolved"))
    ap.add_argument("--limit", type=int, default=None, help="only the first N objects of the manifest")
    ap.add_argument("--known-camera", action=argparse.BooleanOptionalAction, default=True,
                    help="give the model the first photo's camera from cameras.npz (serve.known_camera; default on)")
    ap.add_argument("--yes", action="store_true", help="submit batches (costs money)")
    ap.add_argument("--no-wait", action="store_true", help="submit one round and exit")
    ap.add_argument("--poll", type=float, default=60.0, help="seconds between status checks")
    args = ap.parse_args()
    if args.model is None:
        from physdec.evolve.config import TASK_MODEL

        args.model = TASK_MODEL

    objs, components, variant, library = load_inputs(args)
    objs = objs[: args.limit] if args.limit else objs
    run = Run(Path(args.out))
    run.out.mkdir(parents=True, exist_ok=True)
    print(f"{len(objs)} objects from {args.manifest}; {args.model}, {variant}, "
          f"library {library.hash if library else 'none'} -> {run.out}", flush=True)

    round_no = 0
    while True:
        if args.yes and run.in_flight():
            run.collect(wait=not args.no_wait, poll=args.poll)
            if run.in_flight():
                print("batches still running; rerun to collect")
                return 0
        requests, tally = next_round(run, objs, components, variant, library, args)
        print(f"round {round_no}: {tally}", flush=True)
        if not requests:
            break
        print("  next: " + describe(requests), flush=True)
        if not args.yes:
            print("not submitting anything without --yes")
            return 0
        run.submit(requests)
        round_no += 1
        if args.no_wait:
            print("submitted; rerun (without --no-wait to block) to collect")
            return 0
    print(f"done: {tally['done']} served, {tally['errors']} unusable replies, "
          f"{tally['gave_up']} gave up after {MAX_ATTEMPTS} failed attempts -> {run.out}")
    print("spend: " + spend(run, args.model))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
