#!/usr/bin/env python3
"""Chamfer distance and physical check of decompositions as the paper reports them (no model calls).

Each part's pose and per-axis size are refined against the 4096 reference points (Adam, lr 0.01, cosine schedule,
300 steps, symmetric Chamfer-L1, in the similarity-aligned frame). Shape exponents, tapers, bends and materials
stay as the model wrote them, so each part moves, turns and stretches as a rigid template. The refined set is
scored with the evaluation protocol (``protocol_sf.evaluate``: similarity alignment and a per-axis fit) and the
support-specific physical check with the object's support label. The unrefined set is scored the same way,
beside it, and both land in ``<out>/<cond>/<key>.json`` (``before`` / ``after``).

A refinement that changes whether an object is physically clean is discarded at table time (``scored``): the
unrefined result is scored instead, so a result's Chamfer distance and physical verdict describe the same
primitives. This is evaluation only, never feedback.

A condition is ``NAME=DIR[,DIR...][@rN]``. A directory holds PhysDec-Evolved results (``<key>.json``, as
serve_batch.py writes them) or PhysDec-Loop runs (``<key>/primitives.json``, as teacher_batch.py and
``physdec run`` write them); several are searched in order, and ``@rN`` takes round N of a loop run instead of
the delivered round (``@r0`` is the base predictor: the original prompt, no feedback).

Usage:
    python scripts/refine_eval.py --manifest data/evolve/test_sf585.json \\
        --cond loop=runs/loop evolved=runs/evolved base=runs/loop@r0 --out runs/refine      # refine and score, cached
    python scripts/refine_eval.py --manifest data/evolve/test_sf585.json --cond loop=runs/loop --out runs/refine --table
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

LABELS = ROOT / "data/evolve/labels_sf_extra.csv"


def parse_cond(spec: str) -> tuple[str, dict]:
    """``NAME=DIR[,DIR...][@rN]`` -> (NAME, {"dirs": [...], "round": N or None})."""
    name, _, rest = spec.partition("=")
    if not name or not rest:
        raise SystemExit(f"--cond wants NAME=DIR[,DIR...][@rN], not {spec!r}")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise SystemExit(f"condition names take letters, digits, _ and - only, not {name!r}")
    dirs, _, rnd = rest.partition("@")
    if rnd and not re.fullmatch(r"r\d+", rnd):
        raise SystemExit(f"a round is @rN, not @{rnd}")
    return name, {"dirs": [str(Path(d).resolve()) for d in dirs.split(",") if d],
                  "round": int(rnd[1:]) if rnd else None}


def source(src: dict, key: str) -> Path:
    """The decomposition file of ``key`` in the first of the condition's directories that has one."""
    tried = []
    for d in map(Path, src["dirs"]):
        if src["round"] is not None:
            cands = [d / key / "rounds" / f"round_{src['round']}.json"]
        else:
            cands = [d / key / "primitives.json", d / f"{key}.json"]
        for p in cands:
            if p.exists():
                return p
            tried.append(p)
    raise FileNotFoundError(f"no decomposition of {key}; looked for {', '.join(map(str, tried))}")


def axis_angle(v):
    import torch
    th = torch.linalg.norm(v) + 1e-12
    k = v / th
    K = torch.zeros(3, 3, dtype=v.dtype)
    K[0, 1], K[0, 2], K[1, 0], K[1, 2], K[2, 0], K[2, 1] = -k[2], k[1], k[2], -k[0], -k[1], k[0]
    return torch.eye(3, dtype=v.dtype) + torch.sin(th) * K + (1 - torch.cos(th)) * K @ K


def refine(task):
    """Refine and score one object (cached in ``<out>/<cond>/<key>.json``)."""
    cond, src, o, label, out, steps, physics_only = task
    dest = Path(out) / cond / f"{o['key']}.json"
    if dest.exists() and physics_only:  # after a label correction: the same primitives, judged again
        from physdec.benchmark_metrics import physical_metrics
        from physdec.superquadric import PrimitiveSet

        r = json.loads(dest.read_text())
        sets = {"before": json.loads(source(src, o["key"]).read_text())["primitives"], "after": r["primitives"]}
        for side, prims in sets.items():
            pm = physical_metrics(PrimitiveSet.from_dict({"primitives": prims}), support=label["support"],
                                  category=label["category"])
            r[side].update(clean=bool(pm["connected_pieces"] == 1 and pm["support_ok"] is not False),
                           pieces=pm["connected_pieces"], reason=pm["support_reason"])
        dest.write_text(json.dumps(r, indent=1))
        return r
    if dest.exists():
        return json.loads(dest.read_text())
    import torch
    torch.set_num_threads(2)
    from physdec.benchmark_metrics import physical_metrics
    from physdec.chamfer import align_similarity, sample_primitives_labelled
    from physdec.evolve import protocol_sf
    from physdec.superquadric import PrimitiveSet, matrix_to_euler

    obj_dir = (ROOT / o["npz"]).parent
    ps = PrimitiveSet.from_dict({"primitives": json.loads(source(src, o["key"]).read_text())["primitives"]})
    gt = protocol_sf.gt_points(obj_dir)[0]
    pred, lab = sample_primitives_labelled(ps, 8192, 0)
    X = align_similarity(pred, gt)
    s = float(np.cbrt(np.linalg.det(X[:3, :3]))); Rg = X[:3, :3] / s; Tg = X[:3, 3]
    prims = ps.primitives
    tmpl, sizes, Rs, ts, owner = [], [], [], [], []
    for i, p in enumerate(prims):
        pts = pred[lab == i]
        if len(pts) == 0:
            continue
        R, t, sz = np.asarray(p.R), np.asarray(p.t), np.asarray(p.size)
        tmpl.append(((pts - t) @ R) / sz); owner.append(i)
        sizes.append(sz); Rs.append(R); ts.append(t)
    dt = torch.float64
    U = [torch.tensor(u, dtype=dt) for u in tmpl]
    SZ, RR, TT = (torch.tensor(np.array(a), dtype=dt) for a in (sizes, Rs, ts))
    G = torch.tensor(gt, dtype=dt)
    sRg, Tg_t = torch.tensor(s * Rg, dtype=dt), torch.tensor(Tg, dtype=dt)
    n = len(U)
    ls = torch.zeros(n, 3, dtype=dt, requires_grad=True)
    rv = torch.full((n, 3), 1e-6, dtype=dt, requires_grad=True)
    dx = torch.zeros(n, 3, dtype=dt, requires_grad=True)
    opt = torch.optim.Adam([ls, rv, dx], lr=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)

    def world():
        parts = []
        for j in range(n):
            local = U[j] * (SZ[j] * torch.exp(ls[j]))
            w = local @ (axis_angle(rv[j]) @ RR[j]).T + TT[j] + dx[j]
            parts.append(w)
        return torch.cat(parts) @ sRg.T + Tg_t

    def loss_fn():
        P = world()
        D = torch.cdist(P, G)
        return 0.5 * (D.min(1).values.mean() + D.min(0).values.mean())

    first = None
    for _ in range(steps):
        opt.zero_grad()
        loss = loss_fn()
        if first is None:
            first = float(loss.detach())
        loss.backward()
        opt.step(); sched.step()
    final = float(loss_fn())

    new = list(prims)
    for j, i in enumerate(owner):
        p = prims[i]
        k = np.exp(ls[j].detach().numpy())
        Rn = axis_angle(rv[j].detach()).numpy() @ Rs[j]
        kw = dict(size=tuple(np.asarray(p.size) * k), rotation_deg=matrix_to_euler(Rn),
                  position=tuple(ts[j] + dx[j].detach().numpy()))
        if p.kind == "tube" and p.spine is not None:
            kw["spine"] = tuple(tuple(float(v) for v in np.asarray(row) * k) for row in p.spine)
        new[i] = replace(p, **kw)
    fitted = PrimitiveSet(primitives=new, category=ps.category)

    def score(q):
        cd = protocol_sf.evaluate(q, obj_dir, fit="axis_scale", iou=False)["chamfer_l1"]
        pm = physical_metrics(q, support=label["support"], category=label["category"])
        return (cd, bool(pm["connected_pieces"] == 1 and pm["support_ok"] is not False), pm["connected_pieces"],
                pm["support_reason"])

    b, a = score(ps), score(fitted)
    r = {"key": o["key"], "cond": cond, "loss_first": first * 100, "loss_final": final * 100,
         "before": {"cd": b[0], "clean": b[1], "pieces": b[2], "reason": b[3]},
         "after": {"cd": a[0], "clean": a[1], "pieces": a[2], "reason": a[3]},
         "max_scale_change": float(np.abs(ls.detach().numpy()).max()),
         "max_move": float(np.linalg.norm(dx.detach().numpy(), axis=1).max()),
         "primitives": fitted.to_dict()["primitives"]}
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(r, indent=1))
    return r


def scored(r: dict) -> tuple[float, bool, bool]:
    """(Chamfer, clean, refinement discarded) as Tables 1 and 2 count it: the refinement is discarded when it
    changes whether the object is physically clean, in either direction."""
    if r["before"]["clean"] != r["after"]["clean"]:
        return r["before"]["cd"], r["before"]["clean"], True
    return r["after"]["cd"], r["after"]["clean"], False


def table(out: Path, keys: list[str], conds: list[str]) -> None:
    for c in conds:
        rows = [scored(json.loads((out / c / f"{k}.json").read_text())) for k in keys]
        cd = np.array([x for x, _, _ in rows])
        n_clean = sum(y for _, y, _ in rows)
        print(f"{c:12s} CD {cd.mean():.3f}  clean {n_clean}/{len(keys)} ({100 * n_clean / len(keys):.1f}%)  "
              f"refinement discarded {sum(z for _, _, z in rows)}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--manifest", required=True, nargs="+", help="one or more; their objects are pooled")
    ap.add_argument("--cond", nargs="+", required=True, metavar="NAME=DIR[,DIR...][@rN]")
    ap.add_argument("--out", required=True, help="records land in <out>/<NAME>/<key>.json")
    ap.add_argument("--labels", default=str(LABELS), help="support labels (key, category, support)")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("-j", type=int, default=3)
    ap.add_argument("--table", action="store_true", help="print the summary from the cached records")
    ap.add_argument("--physics-only", action="store_true",
                    help="re-judge the cached records' physical check (after a label correction)")
    args = ap.parse_args()
    objs = [o for m in args.manifest for o in json.loads(Path(m).read_text())["objects"]]
    conds = dict(parse_cond(s) for s in args.cond)
    if args.table:
        table(Path(args.out), [o["key"] for o in objs], list(conds))
        return 0
    labels = {r["key"]: r for r in csv.DictReader(open(args.labels))}
    tasks = [(c, src, o, labels[o["key"]], args.out, args.steps, args.physics_only)
             for c, src in conds.items() for o in objs]
    with ProcessPoolExecutor(args.j) as pool:
        for r in pool.map(refine, tasks):
            print(f"{r['cond']:12s} {r['key']:20s} CD {r['before']['cd']:.3f} -> {r['after']['cd']:.3f}  "
                  f"clean {r['before']['clean']} -> {r['after']['clean']} ({r['after']['reason']})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
