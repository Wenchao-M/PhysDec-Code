"""Known-answer checks for the Chamfer metric and its pose search.

The metric is the only thing that can adjudicate whether a decomposition is
good, so a silently wrong one is worse than none at all -- an earlier version
scored alignment on a single direction, which is minimised by shrinking the
prediction to a speck, and it duly ranked a sphere above a correct bounding box.
These tests exist to make that class of failure loud.
"""

from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from physdec.chamfer import (
    align_similarity,
    apply,
    chamfer,
    load_gt,
    sample_mesh_surface,
    sample_primitives,
)
from physdec.superquadric import PrimitiveSet, Superquadric

GT = next(Path("data/ShapeNet").glob("*/*/pointcloud.npz"), None)
needs_gt = pytest.mark.skipif(GT is None, reason="ShapeNet subset not downloaded")


def _sphere(r=0.5, **kw):
    return Superquadric(name="s", size=(r, r, r), shape=(1.0, 1.0),
                        rotation_deg=(0, 0, 0), position=(0, 0, 0), **kw)


def test_chamfer_of_a_cloud_against_itself_is_zero():
    pts = np.random.default_rng(0).normal(size=(500, 3))
    r = chamfer(pts, pts)
    assert r.chamfer_l1 == pytest.approx(0.0, abs=1e-12)
    assert r.chamfer_l2 == pytest.approx(0.0, abs=1e-12)


def test_l2_is_the_mean_squared_distance_not_the_squared_mean():
    """SuperDec's L2 averages squared distances; the two differ whenever the
    distance distribution has any spread, and confusing them would misplace us
    against their table by a factor that varies per object."""
    gt = np.zeros((1, 3))
    pred = np.array([[1.0, 0, 0], [3.0, 0, 0]])
    r = chamfer(pred, gt)
    # accuracy distances are 1 and 3; completeness is 1 (nearest pred point).
    assert r.chamfer_l1 == pytest.approx(0.5 * (1.0 + 2.0))
    assert r.chamfer_l2 == pytest.approx(0.5 * (1.0 + 5.0))  # not 0.5*(1+4)


def test_area_weighting_beats_per_primitive_counts_on_lopsided_meshes():
    """A big and a tiny primitive should not receive the same point budget."""
    ps = PrimitiveSet(primitives=[
        Superquadric(name="big", size=(1.0, 1.0, 1.0), shape=(1.0, 1.0),
                     rotation_deg=(0, 0, 0), position=(0, 0, 0)),
        Superquadric(name="tiny", size=(0.02, 0.02, 0.02), shape=(1.0, 1.0),
                     rotation_deg=(0, 0, 0), position=(5.0, 0, 0)),
    ])
    pts = sample_primitives(ps, 4000)
    near_tiny = (np.linalg.norm(pts - np.array([5.0, 0, 0]), axis=1) < 0.5).sum()
    # areas go as r^2, so the tiny one deserves well under 1% of the points.
    assert near_tiny < 0.01 * len(pts)


def test_sampling_covers_a_sphere_uniformly():
    verts, faces, _ = PrimitiveSet(primitives=[_sphere()]).mesh(48, 96)
    pts = sample_mesh_surface(verts, faces, 8000, np.random.default_rng(0))
    assert np.linalg.norm(pts, axis=1) == pytest.approx(0.5, abs=0.02)
    # each octant should hold roughly an eighth of the samples
    counts = np.bincount(((pts > 0) @ np.array([1, 2, 4])), minlength=8)
    assert counts.min() > 0.7 * len(pts) / 8


def test_alignment_is_not_minimised_by_collapsing_the_prediction():
    """The regression that motivated this file.

    A one-directional cost is minimised by shrinking the source onto the target
    surface, so a tiny sphere would beat a correct one. The two-way cost must
    prefer the correct scale.
    """
    rng = np.random.default_rng(0)
    gt = sample_primitives(PrimitiveSet(primitives=[_sphere(0.5)]), 3000)
    good = sample_primitives(PrimitiveSet(primitives=[_sphere(0.5)]), 3000, seed=1)
    speck = good * 0.02 + gt[rng.integers(len(gt))]
    assert chamfer(good, gt).chamfer_l1 < chamfer(speck, gt).chamfer_l1


@needs_gt
def test_pose_search_recovers_a_known_rotation_and_scale():
    gt = load_gt(GT, 3000, seed=1)
    other = load_gt(GT, 3000, seed=2)
    r = Rotation.random(1, rng=3).as_matrix()[0]
    moved = (other @ r.T) * 0.63 + np.array([0.4, -0.2, 0.15])

    xform = align_similarity(moved, gt, n_coarse=300)
    recovered = float(np.linalg.norm(xform[:3, :3][:, 0]))
    assert recovered == pytest.approx(1.0 / 0.63, rel=0.05)

    aligned = chamfer(apply(xform, moved), gt).chamfer_l1
    floor = chamfer(other, gt).chamfer_l1
    # Two independent samples of one surface set the floor; recovering a pose
    # cannot beat it, and should land within a whisker of it.
    assert aligned < 2.0 * floor + 1e-4


def test_a_wrong_shape_scores_far_worse_than_a_matching_one():
    """Deliberately synthetic rather than run against a ShapeNet object.

    The first version of this test asserted a 2x margin on whichever object the
    glob happened to find, and failed on a display -- correctly, because a
    monitor is a panel plus a stand and *no* single primitive fits it, so the
    sphere was only 1.3x worse. A known target keeps the assertion about the
    metric rather than about the object.
    """
    target = Superquadric(name="t", size=(0.6, 0.12, 0.1), shape=(0.4, 0.4),
                          rotation_deg=(0, 0, 0), position=(0, 0, 0))
    gt = sample_primitives(PrimitiveSet(primitives=[target]), 2500, seed=5)

    def score(ps, seed):
        pred = sample_primitives(ps, 2500, seed=seed)
        return chamfer(apply(align_similarity(pred, gt, n_coarse=120), pred), gt).chamfer_l1

    matching = score(PrimitiveSet(primitives=[target]), 6)
    blob = score(PrimitiveSet(primitives=[_sphere(0.3)]), 7)
    assert matching < 0.25 * blob


@needs_gt
def test_evaluating_a_decomposition_against_real_ground_truth_runs_end_to_end():
    from physdec.chamfer import evaluate

    gt = load_gt(GT, 2000, seed=0)
    lo, hi = gt.min(0), gt.max(0)
    ps = PrimitiveSet(primitives=[Superquadric(
        name="f", size=tuple((hi - lo) / 2), shape=(0.5, 0.5),
        rotation_deg=(0, 0, 0), position=tuple((lo + hi) / 2))])
    result, xform = evaluate(ps, GT, n=2000)

    assert np.isfinite([result.chamfer_l1, result.chamfer_l2]).all()
    assert result.chamfer_l1 > 0
    # L2 averages squared distances, so on sub-unit shapes it must be the smaller
    assert result.chamfer_l2 < result.chamfer_l1
    assert xform.shape == (4, 4)


def test_axis_scale_fit_recovers_a_stretch_the_similarity_fit_cannot():
    """A cloud stretched differently along each axis, then turned and moved: one
    scale leaves a gap, a scale per axis closes it and finds the stretch."""
    from scipy.spatial import KDTree
    from scipy.spatial.transform import Rotation

    from physdec.chamfer import _bidirectional, align_axis_scale, align_similarity, apply

    rng = np.random.default_rng(0)
    pts = rng.uniform(-1, 1, (4096, 3)) * [0.6, 0.3, 0.15]
    R = Rotation.from_euler("xyz", [20, -35, 60], degrees=True).as_matrix()
    gt = (pts * [1.0, 1.6, 0.7]) @ R.T * 1.3 + [0.2, -0.1, 0.4]

    def cd(xform):
        q = apply(xform, pts)
        return _bidirectional(q, KDTree(q), gt, KDTree(gt))

    similar = align_similarity(pts, gt)
    stretched = align_axis_scale(pts, gt, similar)
    assert cd(similar) > 0.03
    assert cd(stretched) < 1e-6
    np.testing.assert_allclose(np.linalg.norm(stretched[:3, :3], axis=0) / 1.3, [1.0, 1.6, 0.7], atol=1e-3)


def test_axis_scale_fit_never_scores_worse_than_where_it_started():
    from scipy.spatial import KDTree

    from physdec.chamfer import _bidirectional, align_axis_scale, align_similarity, apply

    rng = np.random.default_rng(1)
    pred = rng.normal(size=(2048, 3)) * [0.5, 0.2, 0.1]
    gt = rng.normal(size=(2048, 3)) * [0.3, 0.3, 0.3]
    similar = align_similarity(pred, gt)
    stretched = align_axis_scale(pred, gt, similar)

    def cd(xform):
        q = apply(xform, pred)
        return _bidirectional(q, KDTree(q), gt, KDTree(gt))

    assert cd(stretched) <= cd(similar) + 1e-12
