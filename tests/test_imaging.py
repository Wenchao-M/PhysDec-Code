"""Matting and the silhouette score that drives the refinement loop."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from physdec.imaging import aligned_iou, canonicalize_mask, estimate_silhouette


def _square(bg=255, fg=40, size=200, box=(50, 150)) -> Image.Image:
    arr = np.full((size, size, 3), bg, np.uint8)
    lo, hi = box
    arr[lo:hi, lo:hi] = fg
    return Image.fromarray(arr)


def test_matte_finds_a_solid_object_on_a_flat_background():
    mask = estimate_silhouette(_square())
    assert mask.mean() == pytest.approx(0.25, abs=0.01)
    assert mask[100, 100] and not mask[10, 10]


def test_background_coloured_region_enclosed_by_the_object_is_kept():
    """A white highlight inside the object must not punch a hole in the matte.

    This is why the matte uses border-connected components rather than a plain
    colour threshold.
    """
    arr = np.asarray(_square()).copy()
    arr[85:115, 85:115] = 255  # background-coloured patch, fully enclosed
    mask = estimate_silhouette(Image.fromarray(arr))
    assert mask[100, 100], "enclosed highlight was cut out of the object"
    assert mask.mean() == pytest.approx(0.25, abs=0.01)


def test_busy_background_makes_the_matte_inert_rather_than_wrong():
    rng = np.random.default_rng(0)
    noise = Image.fromarray(rng.integers(0, 255, (120, 120, 3), dtype=np.uint8))
    assert estimate_silhouette(noise).all(), "should give up, not guess"


def test_iou_ignores_scale_and_translation_but_not_aspect():
    small = np.zeros((200, 200), bool)
    small[90:110, 95:105] = True  # 2:1 tall box, off centre
    big = np.zeros((200, 200), bool)
    big[20:180, 60:140] = True  # same 2:1 ratio, much larger, centred
    assert aligned_iou(small, big) > 0.95

    wide = np.zeros((200, 200), bool)
    wide[80:120, 20:180] = True  # 1:4 the other way
    assert aligned_iou(small, wide) < 0.4


def test_canonicalize_handles_an_empty_mask():
    assert not canonicalize_mask(np.zeros((50, 50), bool)).any()
    assert aligned_iou(np.zeros((50, 50), bool), np.ones((50, 50), bool)) == 0.0


def test_coarse_pose_sweep_runs_on_a_cheaper_mesh_without_moving_the_answer():
    """The 72-render coarse sweep only has to rank poses, not measure them.

    Tessellation is 1% of a render and the rasteriser is the other 99%, so the
    way to make the pose search cheaper is fewer triangles, not fewer meshes.
    Dropping the coarse pass to a (10, 20) grid is 2.4x faster end to end and
    returned a bit-identical result on five of six real decompositions.
    """
    import json
    from pathlib import Path

    from physdec.imaging import best_pose_iou, estimate_silhouette, load_image
    from physdec.superquadric import PrimitiveSet

    run = Path("runs/sd/armchair__claude-opus-5/primitives.json")
    src = Path("data/superdec_inputs/armchair_input.png")
    if not run.exists() or not src.exists():
        pytest.skip("comparison run artefacts not present")

    ps = PrimitiveSet.from_dict(json.loads(run.read_text()))
    target = estimate_silhouette(load_image(str(src)))
    fine = best_pose_iou(target, ps, coarse_mesh=(18, 36))
    cheap = best_pose_iou(target, ps)
    assert cheap[0] == pytest.approx(fine[0], abs=0.02)
    assert cheap[1:] == fine[1:]
