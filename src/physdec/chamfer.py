"""Chamfer evaluation against ShapeNet ground truth, in SuperDec's convention.

SuperDec reports L1 and L2 Chamfer distances (Table 1), and the numbers are only
comparable if the metric is computed the same way, so this module follows their
``superdec/utils/evaluation.py`` exactly:

    completeness = mean over GT points of the distance to the nearest prediction
    accuracy     = mean over predicted points of the distance to the nearest GT
    chamfer-L1   = 0.5 * (completeness + accuracy)
    chamfer-L2   = 0.5 * (completeness^2 + accuracy^2)      <- squared distances

with 4096 points on each side, the prediction area-sampled from the primitive
mesh. Their published values are scaled by 10^2, which `as_reported` applies.

The frame matters as much as the formula. Their evaluator calls
``denormalize_points`` before scoring, so the distances live in the coordinate
system of the raw ``pointcloud.npz`` -- the Occupancy Networks frame, where the
mesh's longest bounding-box side is about 1. Everything here stays in that frame.

The one place we cannot follow them is pose. SuperDec consumes the ground-truth
point cloud, so its output is aligned by construction; we work from a single
image and invent our own object frame, in which no rotation or absolute scale is
observable. `align_similarity` therefore fits a rotation, a uniform scale and a
translation before scoring. That is a real concession and it is worth saying
plainly: we are handing our method an alignment that theirs never needed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import KDTree
from scipy.spatial.transform import Rotation

from .superquadric import PrimitiveSet

N_EVAL_POINTS = 4096


def sample_mesh_surface(
    verts: np.ndarray, faces: np.ndarray, n: int, rng: np.random.Generator
) -> np.ndarray:
    """Area-weighted uniform samples over a triangle soup.

    This is what ``trimesh.Trimesh.sample`` does, and matching it matters:
    `PrimitiveSet.sample_surface` draws a fixed count per primitive, which would
    give a thumbnail-sized bolt as much weight as the body it is attached to and
    quietly flatter any decomposition that spends primitives on small parts.

    Interior faces are kept rather than booleaned away, which is also what
    SuperDec does -- it samples a concatenation of per-primitive meshes. Overlap
    is thus charged to both methods on the same terms.
    """
    if len(faces) == 0:
        return np.zeros((0, 3))
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    total = areas.sum()
    if total <= 0:
        return np.zeros((0, 3))
    idx = rng.choice(len(faces), size=n, p=areas / total)
    # sqrt(u) folds the unit square onto the triangle without bunching at a corner
    u, v = rng.random(n), rng.random(n)
    su = np.sqrt(u)
    w = np.stack([1.0 - su, su * (1.0 - v), su * v], axis=1)
    return w[:, 0:1] * a[idx] + w[:, 1:2] * b[idx] + w[:, 2:3] * c[idx]


def sample_primitives(ps: PrimitiveSet, n: int = N_EVAL_POINTS, seed: int = 0) -> np.ndarray:
    """Area-weighted surface samples from a decomposition, at eval tessellation."""
    verts, faces, _ = ps.mesh(48, 96)
    return sample_mesh_surface(verts, faces, n, np.random.default_rng(seed))


def sample_primitives_labelled(
    ps: PrimitiveSet, n: int = N_EVAL_POINTS, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Same samples, plus which primitive each one came from.

    The label is what makes the error actionable. "Chamfer 3.4" is not something
    a model can act on; "the samples from `backrest` sit 0.09 off the surface"
    is, and it needs the per-face primitive index that `sample_primitives`
    throws away.
    """
    verts, faces, face_prim = ps.mesh(48, 96)
    rng = np.random.default_rng(seed)
    if len(faces) == 0:
        return np.zeros((0, 3)), np.zeros(0, dtype=int)
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    total = areas.sum()
    if total <= 0:
        return np.zeros((0, 3)), np.zeros(0, dtype=int)
    idx = rng.choice(len(faces), size=n, p=areas / total)
    u, v = rng.random(n), rng.random(n)
    su = np.sqrt(u)
    w = np.stack([1.0 - su, su * (1.0 - v), su * v], axis=1)
    pts = w[:, 0:1] * a[idx] + w[:, 1:2] * b[idx] + w[:, 2:3] * c[idx]
    return pts, face_prim[idx]


@dataclass(frozen=True)
class ChamferResult:
    completeness: float  # GT -> prediction, mean distance
    accuracy: float  # prediction -> GT, mean distance
    chamfer_l1: float
    chamfer_l2: float

    def as_reported(self) -> tuple[float, float]:
        """(L1, L2) scaled by 10^2, the units of SuperDec's tables."""
        return self.chamfer_l1 * 100.0, self.chamfer_l2 * 100.0


def chamfer(pred: np.ndarray, gt: np.ndarray) -> ChamferResult:
    """Bidirectional Chamfer, following ConvONet's `get_outdict`."""
    completeness, _ = KDTree(pred).query(gt)
    accuracy, _ = KDTree(gt).query(pred)
    return ChamferResult(
        completeness=float(completeness.mean()),
        accuracy=float(accuracy.mean()),
        chamfer_l1=float(0.5 * (completeness.mean() + accuracy.mean())),
        chamfer_l2=float(0.5 * ((completeness**2).mean() + (accuracy**2).mean())),
    )


def _canonical(pts: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """Centre a cloud and divide by its RMS radius.

    SuperDec's own ``normalize_points`` divides by ``2 * max|x|``, but that is
    the half-side of the *axis-aligned* box and therefore changes when the cloud
    rotates. Normalising both clouds that way and then searching over rotation is
    self-inconsistent: the correct rotation no longer makes the two scales agree.
    On the known-answer test it left a 20% scale error and a cost three times the
    floor. The RMS radius is rotation-invariant, so it survives the search.
    """
    t = pts.mean(0)
    c = pts - t
    s = float(np.sqrt((c**2).sum(axis=1).mean()))
    return c / (s if s > 0 else 1.0), (s if s > 0 else 1.0), t


def _bidirectional(pred: np.ndarray, pred_tree: KDTree, gt: np.ndarray, gt_tree: KDTree) -> float:
    """Chamfer-L1, the cost the alignment is actually judged on.

    Scoring one direction only is not a weaker version of this, it is a broken
    one: ``pred -> gt`` alone is minimised by shrinking the prediction onto a
    single point of the target surface, which is precisely what an earlier
    version of this function did -- it recovered a scale of 0.12 on a
    known-answer test and ranked a sphere above a correct bounding box.
    """
    return 0.5 * (float(gt_tree.query(pred)[0].mean()) + float(pred_tree.query(gt)[0].mean()))


def align_similarity(
    pred: np.ndarray,
    gt: np.ndarray,
    n_coarse: int = 600,
    coarse_points: int = 1024,
    n_refine: int = 8,
    icp_iters: int = 30,
    seed: int = 0,
) -> np.ndarray:
    """Best-fit rotation, uniform scale and translation taking `pred` onto `gt`.

    Scale and translation come from putting both clouds through the same
    canonical normalisation, so only rotation is searched. A single ICP run would
    be worse than useless: our object frame has no agreed relationship to
    ShapeNet's canonical axes, so the initial rotation can be a full 180 degrees
    out, and ICP would converge to a mirrored local minimum and report it as the
    score. The coarse sweep is what stops the metric from measuring our frame
    convention instead of our geometry.
    """
    rng = np.random.default_rng(seed)
    pn, p_s, p_t = _canonical(pred)
    gn, g_s, g_t = _canonical(gt)

    ps = pn[rng.choice(len(pn), min(coarse_points, len(pn)), replace=False)]
    gs = gn[rng.choice(len(gn), min(coarse_points, len(gn)), replace=False)]
    gs_tree = KDTree(gs)

    rots = np.concatenate([np.eye(3)[None], Rotation.random(n_coarse, rng=seed).as_matrix()])
    scored = [(_bidirectional(ps @ R.T, KDTree(ps @ R.T), gs, gs_tree), R) for R in rots]
    scored.sort(key=lambda x: x[0])

    gt_tree = KDTree(gn)

    def cost_of(R: np.ndarray, s: float) -> float:
        q = (pn @ R.T) * s
        return _bidirectional(q, KDTree(q), gn, gt_tree)

    def best_scale(R: np.ndarray, s: float) -> tuple[float, float]:
        """Refine scale against the two-way cost by shrinking bracket search.

        Scale gets its own line search rather than coming from Umeyama because
        Umeyama solves it on one-directional correspondences, which is the
        degenerate direction. The two-way cost has no such minimum: shrinking the
        prediction may drive `pred -> gt` down but sends `gt -> pred` up.
        """
        span = 0.35
        for _ in range(6):
            cand = s * np.exp(np.linspace(-span, span, 9))
            costs = [cost_of(R, float(c)) for c in cand]
            s = float(cand[int(np.argmin(costs))])
            span /= 3.0
        return s, cost_of(R, s)

    best_cost, best_R, best_s = np.inf, np.eye(3), 1.0
    for _, R0 in scored[:n_refine]:
        R, s = R0, 1.0
        cost = cost_of(R, s)
        for _ in range(icp_iters):
            target = gn[gt_tree.query((pn @ R.T) * s)[1]] / s
            u, _, vt = np.linalg.svd((pn - pn.mean(0)).T @ (target - target.mean(0)))
            d = np.sign(np.linalg.det(vt.T @ u.T))
            R_new = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
            new_cost = cost_of(R_new, s)
            # Only accept a step that improves the two-way cost. Without this
            # guard ICP is free to wander downhill on one direction alone.
            if new_cost >= cost - 1e-9:
                break
            R, cost = R_new, new_cost
        s, cost = best_scale(R, s)
        if cost < best_cost:
            best_cost, best_R, best_s = cost, R, s

    # Compose: undo pred's normalisation, rotate and rescale, then apply gt's.
    scale = best_s * g_s / p_s
    m = np.eye(4)
    m[:3, :3] = scale * best_R
    m[:3, 3] = g_t - scale * (best_R @ p_t)
    return m


AXIS_SCALE_LIMIT = 2.0  # each axis may stretch or shrink this much against the uniform scale


def align_axis_scale(
    pred: np.ndarray, gt: np.ndarray, xform: np.ndarray | None = None, seed: int = 0, iters: int = 60
) -> np.ndarray:
    """Refine an alignment with a separate scale along each of the prediction's own axes.

    ``align_similarity`` allows one scale; this adds a stretch per object axis
    (x' = R diag(k) x + t), started from the similarity fit. A method that is
    handed the point cloud fits its proportions to it for free; this gives a
    photo-based prediction the same chance at evaluation time.

    Symmetric ICP: each iteration pairs every predicted point with its nearest
    true point and every true point with its nearest predicted one, then solves
    rotation and translation (Kabsch) and the three scales (one least-squares
    ratio per axis) in turn. A step is kept only if it lowers the two-way
    Chamfer-L1, the cost being reported. Each axis stays within
    AXIS_SCALE_LIMIT of the uniform scale, so it cannot flatten an object into
    whatever fits.
    """
    xform = align_similarity(pred, gt, seed=seed) if xform is None else np.asarray(xform, dtype=np.float64)
    M, t = xform[:3, :3], xform[:3, 3]
    s0 = float(np.cbrt(abs(np.linalg.det(M))))
    R, k = M / s0, np.full(3, s0)
    c = pred.mean(0)
    x = pred - c  # the prediction about its own centre
    t = t + M @ c  # so that y = R diag(k) x + t
    gt_tree = KDTree(gt)

    def place(R, k, t):
        return (x * k) @ R.T + t

    def cost(R, k, t):
        q = place(R, k, t)
        return _bidirectional(q, KDTree(q), gt, gt_tree)

    best = cost(R, k, t)
    for _ in range(iters):
        q = place(R, k, t)
        to_gt = gt[gt_tree.query(q)[1]]  # predicted point -> nearest true point
        from_gt = KDTree(q).query(gt)[1]  # true point -> nearest predicted point
        src = np.concatenate([x, x[from_gt]])
        dst = np.concatenate([to_gt, gt])
        # rotation and translation for the current scales
        u = src * k
        mu, md = u.mean(0), dst.mean(0)
        a, _, bt = np.linalg.svd((u - mu).T @ (dst - md))
        d = np.sign(np.linalg.det(bt.T @ a.T))
        R_new = bt.T @ np.diag([1.0, 1.0, d]) @ a.T
        t_new = md - R_new @ mu
        # the scales for that rotation: in the object's frame, one ratio per axis
        z = (dst - t_new) @ R_new
        k_new = (src * z).sum(0) / np.maximum((src * src).sum(0), 1e-12)
        k_new = np.clip(k_new, s0 / AXIS_SCALE_LIMIT, s0 * AXIS_SCALE_LIMIT)
        t_new = md - R_new @ (src * k_new).mean(0)
        new = cost(R_new, k_new, t_new)
        if new >= best - 1e-9:
            break
        R, k, t, best = R_new, k_new, t_new, new

    m = np.eye(4)
    m[:3, :3] = R * k  # R @ diag(k)
    m[:3, 3] = t - m[:3, :3] @ c
    return m


def apply(xform: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ xform[:3, :3].T + xform[:3, 3]


def load_gt(npz_path, n: int = N_EVAL_POINTS, seed: int = 0) -> np.ndarray:
    """Ground-truth surface points in the frame SuperDec scores in.

    Stored as float16 to keep 100k points small; that quantises to about 5e-4
    near the surface, which would be a tenth of SuperDec's own L1 if it were left
    in, so it is widened to float64 immediately.
    """
    data = np.load(npz_path)
    pts = data["points"].astype(np.float64)
    rng = np.random.default_rng(seed)
    return pts[rng.choice(len(pts), min(n, len(pts)), replace=False)]


def evaluate(
    ps: PrimitiveSet, npz_path, n: int = N_EVAL_POINTS, seed: int = 0
) -> tuple[ChamferResult, np.ndarray]:
    """Chamfer of a decomposition against ShapeNet GT, after similarity alignment."""
    gt = load_gt(npz_path, n, seed)
    pred = sample_primitives(ps, n, seed)
    if len(pred) == 0:
        raise ValueError("decomposition produced no surface to sample")
    xform = align_similarity(pred, gt, seed=seed)
    return chamfer(apply(xform, pred), gt), xform


def feedback(
    ps: PrimitiveSet,
    gt: np.ndarray,
    n: int = N_EVAL_POINTS,
    seed: int = 0,
    coarse: int = 200,
    return_xform: bool = False,
):
    """Chamfer broken down into something a model can act on.

    The scalar is useless as feedback -- "L1 3.4" names nothing to change. The
    two halves already say more, because they fail for opposite reasons:
    completeness is ground truth we did not cover, accuracy is surface we put
    where the object is not. This attributes both.

    Everything is reported in the *model's own* canonical frame. The alignment
    that makes the comparison possible is undone before describing where the
    error sits, because "you are missing surface toward +X" is only actionable
    if +X means what the model thinks it means.

    ``coarse`` is lowered from the evaluation default: this runs every round,
    and the pose only has to be good enough to localise error, not to produce a
    publishable number.
    """
    pred, label = sample_primitives_labelled(ps, n, seed)
    if len(pred) == 0:
        raise ValueError("decomposition produced no surface to sample")
    xform = align_similarity(pred, gt, n_coarse=coarse, seed=seed)
    aligned = apply(xform, pred)
    res = chamfer(aligned, gt)

    names = [p.name or f"part{i}" for i, p in enumerate(ps.primitives)]
    gt_tree, pred_tree = KDTree(gt), KDTree(aligned)

    # accuracy, per part: how far this part's own surface sits from the object
    d_pred = gt_tree.query(aligned)[0]
    per_part = []
    for i, name in enumerate(names):
        m = label == i
        if m.any():
            per_part.append((name, float(d_pred[m].mean()) * 100.0))
    per_part.sort(key=lambda kv: -kv[1])

    # completeness: ground truth nothing covers. Describe where it is, in the
    # model's frame, by mapping the missed points back through the alignment.
    d_gt = pred_tree.query(gt)[0]
    thresh = max(float(np.quantile(d_gt, 0.9)), 1e-6)
    missed = gt[d_gt >= thresh]
    gap = {}
    if len(missed) > 8:
        inv = np.linalg.inv(xform)
        local = apply(inv, missed)
        centre = (pred.min(0) + pred.max(0)) / 2
        extent = np.maximum(pred.max(0) - pred.min(0), 1e-9)
        rel = (local.mean(0) - centre) / extent           # -0.5 .. +0.5
        axis = int(np.argmax(np.abs(rel)))
        gap = {
            "worst_10pct_distance": round(float(d_gt[d_gt >= thresh].mean()) * 100.0, 3),
            "toward": ("-" if rel[axis] < 0 else "+") + "XYZ"[axis],
            "offset_from_centre": [round(float(v), 2) for v in rel],
            "nearest_part": names[int(label[pred_tree.query(missed.mean(0)[None])[1][0]])]
            if len(names) else "",
        }

    l1, l2 = res.as_reported()
    out = {
        "chamfer_l1": round(l1, 3),
        "chamfer_l2": round(l2, 4),
        "completeness": round(res.completeness * 100.0, 3),
        "accuracy": round(res.accuracy * 100.0, 3),
        "worst_placed_parts": [{"name": nm, "accuracy": round(v, 3)}
                               for nm, v in per_part[:5]],
        "uncovered_surface": gap,
        "note": (
            "Measured against the object's true 3D surface, in units of 1e-2 "
            "with the object about 1 across; lower is better. completeness is "
            "true surface you did NOT cover -- something is missing or too "
            "small. accuracy is surface you placed where the object is not -- "
            "something is too big or in the wrong spot. They fail for opposite "
            "reasons, so read whichever is larger. worst_placed_parts ranks "
            "your parts by their own accuracy. uncovered_surface says which "
            "way, in YOUR canonical frame, the missing material lies."
        ),
    }
    # The alignment costs most of this function's runtime, so hand it back
    # rather than making a caller that also wants to draw the error pay twice.
    return (out, xform) if return_xform else out
