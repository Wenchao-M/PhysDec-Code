#!/usr/bin/env python3
"""Support labels for the extra test objects, through the Message Batches API (half price).

The question is the one the evolution set's labels were proposed with
(``splits.vlm_support``: the four views, not the category). The answer decides
which physical test an object gets in evaluation (``support_checks``), nothing
else: these are test objects, and no label here feeds a library or a round.

Labels land in ``data/evolve/labels_sf_extra.csv`` with the model's confidence
and reason and ``human_checked`` 0. The rows worth a look -- low confidence, or
an answer the evolution set never gave for that category -- are listed in
``data/evolve/support_review_sf_extra.md``; a corrected row gets
``human_checked`` 1 (a person checked it) or ``claude`` (corrected by Claude Opus 5.5 from
the four photos) and is never overwritten. ``ceiling_hung`` is a
correction-only label (pendant lamps, chandeliers): the question asked here does not offer it.

Usage:
    python scripts/label_support_batch.py            # plan, no calls
    python scripts/label_support_batch.py --yes      # submit, wait, repeat until done
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from serve_batch import MAX_ATTEMPTS, Run, describe, spend  # noqa: E402
from teacher_batch import Deferred, Seq, SeqClient  # noqa: E402

LABELS = ROOT / "data" / "evolve" / "labels_sf_extra.csv"
REVIEW = ROOT / "data" / "evolve" / "support_review_sf_extra.md"
COLUMNS = ["key", "obj_id", "category", "support", "confidence", "reason", "model", "human_checked"]


def replay(run: Run, obj: dict, model: str) -> dict:
    from physdec.evolve.splits import vlm_support

    try:
        return {"status": "done", "label": vlm_support(SeqClient(model, Seq(run.replies(obj["key"]))),
                                                       [ROOT / v for v in obj["views"]])}
    except Deferred as d:
        return {"status": "deferred", "call": d.call, "payload": d.payload}


def usual_supports() -> dict[str, set[str]]:
    """Every support the evolution set's labels give each category."""
    seen = defaultdict(set)
    with (ROOT / "data" / "evolve" / "labels.csv").open() as fh:
        for r in csv.DictReader(fh):
            if r["support"]:
                seen[r["category"]].add(r["support"])
    return seen


def write(objs: list[dict], labels: dict[str, dict], model: str, threshold: float) -> list[dict]:
    old = {}
    if LABELS.exists():
        with LABELS.open() as fh:
            old = {r["key"]: r for r in csv.DictReader(fh)}
    keys = {o["key"] for o in objs}
    rows = [r for k, r in old.items() if k not in keys]   # other manifests' labels stay
    for o in objs:
        if old.get(o["key"], {}).get("human_checked", "0") != "0":
            rows.append(old[o["key"]])
            continue
        lab = labels.get(o["key"])
        if lab is None:
            continue
        rows.append({"key": o["key"], "obj_id": o["obj_id"], "category": o["category"],
                     "support": lab["vlm_support"], "confidence": f"{lab['confidence']:.2f}",
                     "reason": lab["reason"], "model": model, "human_checked": "0"})
    with LABELS.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    usual = usual_supports()
    review = []
    for r in rows:
        if r["human_checked"] != "0":
            continue
        why = []
        if not r["support"]:
            why.append("no answer")
        elif r["support"] not in usual.get(r["category"], set()):
            why.append(f"no {r['category']} in the evolution set is {r['support']}")
        if r["support"] and float(r["confidence"]) < threshold:
            why.append(f"confidence {float(r['confidence']):.2f}")
        if why:
            review.append({**r, "why": "; ".join(why)})
    lines = [f"# Support labels to check: ShapeNet test objects ({model})", "",
             f"{len(rows)} objects labelled; {len(review)} listed here. To correct one, edit `support` in "
             f"`{LABELS.relative_to(ROOT)}` and set `human_checked` to 1.", "",
             "| key | category | label | confidence | why listed | model's reason |", "|---|---|---|---|---|---|"]
    lines += [f"| {r['key']} | {r['category']} | {r['support'] or '–'} | {r['confidence']} | {r['why']} | "
              f"{r['reason'].replace('|', '/')} |" for r in review]
    REVIEW.write_text("\n".join(lines) + "\n")
    return review


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(ROOT / "data" / "evolve" / "test_sf_extra.json"))
    ap.add_argument("--model", default="claude-sonnet-5-5")
    ap.add_argument("--out", default=str(ROOT / "runs" / "evolve" / "support_sf_extra"))
    ap.add_argument("--review-below", type=float, default=0.8, help="list answers less confident than this")
    ap.add_argument("--yes", action="store_true", help="submit batches (costs money)")
    ap.add_argument("--poll", type=float, default=60.0)
    args = ap.parse_args()
    objs = json.loads(Path(args.manifest).read_text())["objects"]
    run = Run(Path(args.out))
    run.out.mkdir(parents=True, exist_ok=True)
    print(f"{len(objs)} objects, {args.model} -> {LABELS.relative_to(ROOT)}", flush=True)

    labels: dict[str, dict] = {}
    round_no = 0
    while True:
        if args.yes and run.in_flight():
            run.collect(wait=True, poll=args.poll)
        requests, gave_up = [], 0
        in_flight = run.in_flight()
        for o in objs:
            if o["key"] in labels or any(cid.startswith(o["key"] + "-") for cid in in_flight):
                continue
            r = replay(run, o, args.model)
            if r["status"] == "done":
                labels[o["key"]] = r["label"]
                continue
            fails = len(run.failures(o["key"], r["call"]))
            if fails >= MAX_ATTEMPTS:
                labels[o["key"]] = {"vlm_support": "", "confidence": 0.0, "reason": f"request failed {fails} times"}
                gave_up += 1
                continue
            requests.append({"custom_id": f"{o['key']}-c{r['call']}-a{fails + 1}", "params": r["payload"],
                             "_where": [o["key"], r["call"]]})
        print(f"round {round_no}: {len(labels)} labelled, {gave_up} given up", flush=True)
        if not requests:
            break
        print("  next: " + describe(requests), flush=True)
        if not args.yes:
            print("not submitting anything without --yes")
            return 0
        run.submit(requests)
        round_no += 1

    review = write(objs, labels, args.model, args.review_below)
    print("labels: " + ", ".join(f"{k} {v}" for k, v in Counter(lab["vlm_support"] or "none"
                                                                 for lab in labels.values()).most_common()))
    print(f"to review: {len(review)} -> {REVIEW.relative_to(ROOT)}")
    print("spend: " + spend(run, args.model))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
