"""The SuperFlex evaluation protocol on our decompositions."""

import numpy as np

from physdec.evolve import protocol_sf as P
from physdec.superquadric import PrimitiveSet

BOX = PrimitiveSet.from_dict({"primitives": [
    {"name": "box", "size": [0.4, 0.2, 0.1], "shape": [0.1, 0.1], "position": [0, 0, 0]}]})


def box_surface(n, rng):
    """Points on the surface of the box [-0.4, 0.4] x [-0.2, 0.2] x [-0.1, 0.1], by area."""
    half = np.array([0.4, 0.2, 0.1])
    faces = [(a, s) for a in range(3) for s in (-1, 1)]
    area = np.array([4 * np.prod(np.delete(half, a)) for a, _ in faces])
    pick = rng.choice(len(faces), n, p=area / area.sum())
    pts = rng.uniform(-half, half, (n, 3))
    for k, (a, s) in enumerate(faces):
        pts[pick == k, a] = s * half[a]
    return pts


def test_farthest_points_are_spread_and_deterministic():
    rng = np.random.default_rng(0)
    pts = np.concatenate([rng.normal(0, 0.01, (900, 3)), rng.normal(1, 0.01, (100, 3))])
    idx = P.farthest_points(pts, 10)
    assert len(set(idx)) == 10 and (idx == P.farthest_points(pts, 10)).all()
    assert (idx >= 900).sum() >= 1, "the far cluster is reached despite holding a tenth of the points"


def test_fscore_is_one_when_every_point_is_within_the_threshold():
    near = np.full(100, 0.005)
    assert P.fscores(near, near)["f_score@1%"] > 0.999
    assert P.fscores(np.full(100, 0.05), near)["f_score@1%"] < 1e-3


def test_the_right_box_beats_a_wrong_one_on_every_metric(tmp_path):
    rng = np.random.default_rng(1)
    pts = box_surface(100_000, rng)
    np.savez(tmp_path / "pointcloud.npz", points=pts.astype(np.float16), normals=np.zeros_like(pts).astype(np.float16))
    q = rng.uniform(-0.55, 0.55, (20_000, 3))
    occ = (np.abs(q) <= [0.4, 0.2, 0.1]).all(axis=1)
    np.savez(tmp_path / "points.npz", points=q.astype(np.float16), occupancies=np.packbits(occ))
    right = P.evaluate(BOX, tmp_path)
    wrong = P.evaluate(PrimitiveSet.from_dict({"primitives": [
        {"name": "ball", "size": [0.3, 0.3, 0.3], "shape": [1.0, 1.0], "position": [0, 0, 0]}]}), tmp_path)
    # 4096 points a side are about 1% apart on this box, so even an exact match
    # stops near F = 0.7 at the 1% threshold, as in SuperFlex's own numbers.
    assert right["chamfer_l1"] < 1.0 and right["iou"] > 0.9 and right["f_score@1%"] > 0.6
    assert wrong["chamfer_l1"] > 2 * right["chamfer_l1"] and wrong["iou"] < right["iou"]
    assert wrong["f_score@1%"] < right["f_score@1%"]
    assert (tmp_path / "pointcloud_4096.npz").exists() and right["n_primitives"] == 1


def box_mesh(half=(0.4, 0.2, 0.1)):
    """The box above as 12 triangles."""
    h = np.array(half)
    verts = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=float) * h
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return verts, np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))])


def test_a_mesh_is_sampled_on_its_surface_and_scored_after_alignment(tmp_path):
    verts, faces = box_mesh()
    pts = P.sample_mesh(verts, faces, 2000, seed=0)
    assert np.allclose(np.abs(pts / [0.4, 0.2, 0.1]).max(axis=1), 1.0), "every point on a face"
    assert abs(np.mean(np.abs(pts[:, 0]) > 0.399) - 0.08 / 0.56) < 0.03, "faces hit in proportion to area"
    gt = box_surface(4096, np.random.default_rng(1))
    np.savez(tmp_path / "pointcloud_4096.npz", points=gt, normals=np.zeros_like(gt))
    in_place = P.evaluate_mesh(verts, faces, tmp_path)
    moved = P.evaluate_mesh(verts * 1.7 + [0.3, -0.2, 0.5], faces, tmp_path)  # any frame: the alignment undoes it
    assert in_place["chamfer_l1"] < 1.0, "4096 vs 4096 points on this box cannot get much below 0.8"
    assert abs(moved["chamfer_l1"] - in_place["chamfer_l1"]) < 0.1
    wrong = P.evaluate_mesh(*box_mesh((0.2, 0.2, 0.2)), tmp_path)
    assert wrong["chamfer_l1"] > 2 * in_place["chamfer_l1"]
