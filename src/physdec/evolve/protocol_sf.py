"""The SuperFlex / SuperDec object-level evaluation, for a decomposition of ours.

SuperFlex (``superflex/utils/evaluation.py``, ``data/prepare_shapenet.py``) scores
a prediction against 4096 ground-truth points farthest-point sampled from the
ONet ``pointcloud.npz``, with 4096 points area-sampled from the predicted mesh:

    completeness = mean over GT points of the distance to the nearest prediction
    accuracy     = mean over predicted points of the distance to the nearest GT
    chamfer-L1   = 0.5 * (completeness + accuracy)            (reported x 100)
    chamfer-L2   = 0.5 * (completeness^2 + accuracy^2)        (reported x 100)
    F-score      = harmonic mean of precision and recall at 1% (and 1.5%, 2%)
    IoU          = occupancy of the union of primitives against ``points.npz``

Their input is the point cloud itself, so prediction and ground truth share a
frame. Ours comes from photographs in a frame of its own, so it is first placed
by the benchmark's similarity alignment (``chamfer.align_similarity``, rotation,
uniform scale, translation) onto those same 4096 points -- the one step their
protocol does not have, and it can only lower our Chamfer.

Their FPS (torch_geometric) starts from a random point; ours starts from the
first, so the 4096 points are deterministic. Cached as ``pointcloud_4096.npz``
beside the source, the file name they use.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial import KDTree

from ..superquadric import PrimitiveSet

N_POINTS = 4096
FSCORE_THRESHOLDS = (0.01, 0.015, 0.02)


def farthest_points(points: np.ndarray, k: int = N_POINTS, start: int = 0) -> np.ndarray:
    """Indices of ``k`` points chosen by farthest-point sampling."""
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    if n <= k:
        return np.arange(n)
    chosen = np.empty(k, dtype=np.int64)
    chosen[0] = start
    dist = np.sum((pts - pts[start]) ** 2, axis=1)
    for i in range(1, k):
        chosen[i] = int(np.argmax(dist))
        dist = np.minimum(dist, np.sum((pts - pts[chosen[i]]) ** 2, axis=1))
    return chosen


def gt_points(obj_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """The 4096 farthest-point-sampled GT points and normals, cached beside the source."""
    obj_dir = Path(obj_dir)
    cache = obj_dir / "pointcloud_4096.npz"
    if cache.exists():
        d = np.load(cache)
        return d["points"].astype(np.float64), d["normals"].astype(np.float64)
    src = np.load(obj_dir / "pointcloud.npz")
    pts, nrm = src["points"].astype(np.float64), src["normals"].astype(np.float64)
    idx = farthest_points(pts)
    np.savez(cache, points=pts[idx].astype(np.float32), normals=nrm[idx].astype(np.float32))
    return pts[idx], nrm[idx]


def occupancy(obj_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """ONet's IoU points and their occupancy (stored bit-packed)."""
    d = np.load(Path(obj_dir) / "points.npz")
    pts = d["points"].astype(np.float64)
    occ = np.unpackbits(d["occupancies"])[: len(pts)].astype(bool)
    return pts, occ


def inside(ps: PrimitiveSet, pts: np.ndarray, chunk: int = 20000) -> np.ndarray:
    """Whether each point lies in the union of the primitives (rings expanded)."""
    out = np.zeros(len(pts), dtype=bool)
    for i in range(0, len(pts), chunk):
        block = pts[i:i + chunk]
        hit = np.zeros(len(block), dtype=bool)
        for p in ps.primitives:
            hit |= p.inside_outside(block) <= 1.0
        out[i:i + chunk] = hit
    return out


def fscores(completeness: np.ndarray, accuracy: np.ndarray) -> dict[str, float]:
    out = {}
    for t in FSCORE_THRESHOLDS:
        recall, precision = float(np.mean(completeness < t)), float(np.mean(accuracy < t))
        out[f"f_score@{t * 100:g}%"] = 2 * precision * recall / (precision + recall + 1e-6)
    return out


def sample_mesh(verts: np.ndarray, faces: np.ndarray, n: int = N_POINTS, seed: int = 0) -> np.ndarray:
    """``n`` points uniform over the area of a triangle mesh."""
    V, F = np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    rng = np.random.default_rng(seed)
    tri = rng.choice(len(F), n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1.0
    u[flip], v[flip] = 1.0 - u[flip], 1.0 - v[flip]
    return a[tri] + u[:, None] * (b - a)[tri] + v[:, None] * (c - a)[tri]


FITS = ("similarity", "axis_scale")


def _aligned_chamfer(pred: np.ndarray, gt: np.ndarray, seed: int, fit: str = "similarity") -> tuple[dict, np.ndarray]:
    """``fit``: "similarity" (rotation, one scale, translation) or "axis_scale",
    which adds a scale per axis of the prediction (``chamfer.align_axis_scale``)."""
    from ..chamfer import align_axis_scale, align_similarity, apply

    if fit not in FITS:
        raise ValueError(f"fit must be one of {FITS}, not {fit!r}")
    xform = align_similarity(pred, gt, seed=seed)
    if fit == "axis_scale":
        xform = align_axis_scale(pred, gt, xform, seed=seed)
    return _chamfer(apply(xform, pred), gt), xform


def _chamfer(placed: np.ndarray, gt: np.ndarray) -> dict:
    comp = KDTree(placed).query(gt)[0]
    acc = KDTree(gt).query(placed)[0]
    return {"chamfer_l1": 100 * 0.5 * (comp.mean() + acc.mean()),
            "chamfer_l2": 100 * 0.5 * ((comp ** 2).mean() + (acc ** 2).mean()),
            "completeness": 100 * comp.mean(), "accuracy": 100 * acc.mean(), **fscores(comp, acc)}


def evaluate_mesh(verts: np.ndarray, faces: np.ndarray, obj_dir: Path, seed: int = 0, fit: str = "similarity") -> dict:
    """:func:`evaluate`'s Chamfer and F-scores for a method that delivers a mesh in
    any frame, after the same similarity alignment. No IoU: a union of closed
    parts is not one closed surface to test points against."""
    gt, _ = gt_points(obj_dir)
    m, xform = _aligned_chamfer(sample_mesh(verts, faces, N_POINTS, seed), gt, seed, fit)
    m["xform"] = xform.tolist()
    return {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in m.items()}


def evaluate_placed(ps: PrimitiveSet, obj_dir: Path, xform: np.ndarray, seed: int = 0, iou: bool = True) -> dict:
    """:func:`evaluate`'s metrics for ``ps`` placed by a given ``xform`` -- found
    without the GT, as for a partial input -- rather than by fitting it to the GT."""
    from ..chamfer import apply, sample_primitives

    xform = np.asarray(xform, dtype=np.float64)
    gt, _ = gt_points(obj_dir)
    m = _chamfer(apply(xform, sample_primitives(ps, N_POINTS, seed=seed)), gt)
    m.update({"n_primitives": ps.n_written, "n_primitives_expanded": len(ps), "fit": "given"})
    if iou and (Path(obj_dir) / "points.npz").exists():
        pts, occ = occupancy(obj_dir)
        mine = inside(ps, apply(np.linalg.inv(xform), pts))
        union = np.logical_or(mine, occ).sum()
        m["iou"] = float(np.logical_and(mine, occ).sum() / union) if union else 0.0
    m["xform"] = xform.tolist()
    return {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in m.items()}


def evaluate(ps: PrimitiveSet, obj_dir: Path, seed: int = 0, iou: bool = True, fit: str = "similarity") -> dict:
    """Every SuperFlex metric for ``ps`` against the object in ``obj_dir``, after the
    alignment ``fit`` names (see ``_aligned_chamfer``)."""
    from ..chamfer import apply, sample_primitives

    gt, _ = gt_points(obj_dir)
    pred = sample_primitives(ps, N_POINTS, seed=seed)
    m, xform = _aligned_chamfer(pred, gt, seed, fit)
    m.update({"n_primitives": ps.n_written, "n_primitives_expanded": len(ps), "fit": fit})
    if iou and (Path(obj_dir) / "points.npz").exists():
        pts, occ = occupancy(obj_dir)
        inv = np.linalg.inv(xform)
        mine = inside(ps, apply(inv, pts))
        union = np.logical_or(mine, occ).sum()
        m["iou"] = float(np.logical_and(mine, occ).sum() / union) if union else 0.0
    m["xform"] = xform.tolist()
    return {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in m.items()}
