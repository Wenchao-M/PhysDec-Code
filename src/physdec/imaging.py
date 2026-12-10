"""Image helpers: silhouette extraction, alignment-invariant IoU, contact sheets."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .render import RenderResult


LOAD_MAX_SIDE = 640


def load_image(path: str | Path, max_side: int = LOAD_MAX_SIDE) -> Image.Image:
    img = Image.open(path).convert("RGB")
    if max(img.size) > max_side:
        scale = max_side / max(img.size)
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    return img


def upscale_for_vision(img: Image.Image, min_side: int = 384) -> Image.Image:
    """ShapeNet renderings are 137x137; upscale so the model can see detail."""
    if min(img.size) >= min_side:
        return img
    scale = min_side / min(img.size)
    return img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)


def estimate_silhouette(img: Image.Image, tolerance: int = 26) -> np.ndarray:
    """Segment the object from a uniform background by flood-filling the border.

    ShapeNet renderings sit on flat white, so this is exact for them and a
    reasonable guess for studio-style photos. Returns an all-True mask when the
    background is not uniform, which makes the IoU term inert rather than wrong.
    """
    arr = np.asarray(img, dtype=np.int16)
    h, w = arr.shape[:2]
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
    bg = np.median(border, axis=0)
    if np.median(np.abs(border - bg).sum(axis=1)) > 3 * tolerance:
        return np.ones((h, w), dtype=bool)  # busy background: no reliable matte

    close_to_bg = np.abs(arr - bg).sum(axis=2) <= tolerance

    # Only background *connected to the image border* counts, so a white
    # highlight enclosed by the object stays part of the object rather than
    # punching a hole in the matte.
    from scipy import ndimage

    components, _ = ndimage.label(close_to_bg)
    border_labels = set(components[0]) | set(components[-1])
    border_labels |= set(components[:, 0]) | set(components[:, -1])
    border_labels.discard(0)
    mask = ~np.isin(components, list(border_labels))
    if mask.mean() > 0.98 or mask.mean() < 0.002:
        return np.ones((h, w), dtype=bool)
    return mask


def canonicalize_mask(mask: np.ndarray, size: int = 160) -> np.ndarray:
    """Crop a mask to its object, scale so the longest side fills ``size``, centre it.

    This removes the camera's unknown focal length and framing from the
    comparison while keeping aspect ratio, which is real shape information.
    """
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return np.zeros((size, size), dtype=bool)
    crop = mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    h, w = crop.shape
    scale = size / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    resized = np.asarray(
        Image.fromarray(crop.astype(np.uint8) * 255).resize((nw, nh), Image.BILINEAR)
    ) > 127
    out = np.zeros((size, size), dtype=bool)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    out[y0 : y0 + nh, x0 : x0 + nw] = resized
    return out


def aligned_iou(target: np.ndarray, pred: np.ndarray, size: int = 160) -> float:
    """Silhouette IoU after removing scale and translation from both masks."""
    a = canonicalize_mask(target, size)
    b = canonicalize_mask(pred, size)
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 0.0
    return float(np.logical_and(a, b).sum() / union)


def best_pose_iou(
    target: np.ndarray,
    ps,
    az_step: float = 20.0,
    elevations: Sequence[float] = (0.0, 12.0, 24.0, 36.0),
    coarse_res: int = 128,
    fine_res: int = 200,
    coarse_mesh: tuple[int, int] = (10, 20),
) -> tuple[float, float, float]:
    """Silhouette IoU maximised over viewing azimuth and elevation.

    Scoring in the pose the model itself guessed conflates two different
    things: how good the decomposition is, and how well the model read the
    camera. Those came apart badly in testing -- three near-identical chairs
    scored 0.63, 0.58 and 0.35 purely because their azimuth estimates were 15,
    35 and -40 degrees. Since the deliverable is a canonical-frame
    decomposition and the camera estimate is only ever used to draw a
    comparison view, the shape term should not pay for a bad guess.

    Returns ``(iou, azimuth_deg, elevation_deg)``. Coarse-to-fine: a full sweep
    at low resolution, then a local refinement at the scoring resolution.

    The coarse sweep is 72 of the 81 renders and only has to rank poses, not
    measure them, so it runs on a coarser tessellation than the fine pass. At
    ``(10, 20)`` it is three times faster and picked the identical pose on every
    object tried, with the coarse IoU moving by at most 0.013 -- and that value
    is discarded anyway, since only the fine sweep's number is returned.
    """
    from .render import render_views

    def sweep(
        cands: Sequence[tuple[float, float]], res: int, mesh: tuple[int, int] | None = None
    ) -> tuple[float, float, float]:
        kw = {"n_eta": mesh[0], "n_omega": mesh[1]} if mesh else {}
        views = render_views(ps, {f"{a}|{e}": (a, e) for a, e in cands}, resolution=res, **kw)
        best = max((aligned_iou(target, v.mask), k) for k, v in views.items())
        a, e = best[1].split("|")
        return best[0], float(a), float(e)

    coarse = [(a, e) for a in np.arange(-180.0, 180.0, az_step) for e in elevations]
    _, az, el = sweep(coarse, coarse_res, coarse_mesh)
    half = az_step / 2.0
    fine = [
        (az + da, el + de)
        for da in (-half, 0.0, half)
        for de in (-8.0, 0.0, 8.0)
    ]
    return sweep(fine, fine_res)


# ShapeNet / ONet's y-up frame into this renderer's z-up one, the mapping
# _choy_pose applies to the cameras: (x, y, z) -> (x, -z, y), a proper rotation.
SHAPENET_TO_RENDER = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])


def _choy_pose(world_mat: np.ndarray) -> tuple[float, float, float]:
    """``(azimuth, elevation, distance)`` of a Choy2016 camera in this renderer's convention."""
    centre = -world_mat[:3, :3].T @ world_mat[:3, 3]
    # The npz frame is y-up and this renderer is z-up: (x, y, z) -> (x, -z, y).
    x, y, z = centre
    dist = float(np.linalg.norm(centre))
    return math.degrees(math.atan2(-z, x)), math.degrees(math.asin(y / max(dist, 1e-9))), dist


def choy_camera(image_path: str | Path) -> tuple[float, float, float, float] | None:
    """``(azimuth, elevation, distance, fov_deg)`` of the camera behind one Choy2016 render.

    The cameras are in ShapeNet's own frame, where every model is centred with a
    bounding-box diagonal of about 1, so ``distance`` reads as multiples of the
    object's diagonal; the camera looks at the box centre with no roll. The
    azimuth is in ShapeNet's frame, so only differences between views carry over
    to a reconstruction. None for an ordinary photograph."""
    path = Path(image_path)
    cams = path.parent / "cameras.npz"
    if not cams.exists() or not path.stem.isdigit():
        return None
    data = np.load(cams)
    i = int(path.stem)
    if f"world_mat_{i}" not in data:
        return None
    k = data[f"camera_mat_{i}"]
    return (*_choy_pose(data[f"world_mat_{i}"]), 2.0 * math.degrees(math.atan(k[0, 2] / k[0, 0])))


def choy_companion_views(
    image_path: str | Path, limit: int = 1, among: Sequence[str | Path] | None = None
) -> list[tuple[Path, float, float]]:
    """Other renders of the same ShapeNet model, posed relative to this one.

    The Occupancy Networks renderings ship a ``cameras.npz`` of ``world_mat_i``
    extrinsics beside the images, so the geometry between views is known exactly
    and does not have to be estimated. Returns ``(path, d_azimuth, d_elevation)``
    in this renderer's convention, ready for :func:`best_pose_iou_multi`.
    The companions are the folder's other renders in name order, or ``among``
    in its order when given (renders in the same folder).

    Empty if the companion files are not there, which is the normal case for an
    ordinary photograph.
    """
    path = Path(image_path)
    cams = path.parent / "cameras.npz"
    if not cams.exists() or not path.stem.isdigit():
        return []

    def pose(i: int) -> tuple[float, float]:
        return _choy_pose(data[f"world_mat_{i}"])[:2]

    data = np.load(cams)
    primary = int(path.stem)
    if f"world_mat_{primary}" not in data:
        return []
    az0, el0 = pose(primary)
    out = []
    others = sorted(path.parent.glob("*" + path.suffix)) if among is None else [Path(p) for p in among]
    for other in others:
        if other.parent.resolve() != path.parent.resolve():
            raise ValueError(f"{other} is not beside {path}: its camera is not in that cameras.npz")
        i = int(other.stem) if other.stem.isdigit() else -1
        if i < 0 or i == primary or f"world_mat_{i}" not in data:
            continue
        az, el = pose(i)
        out.append((other, (az - az0 + 180.0) % 360.0 - 180.0, el - el0))
        if len(out) >= limit:
            break
    return out


def best_pose_iou_multi(
    views: Sequence[tuple[np.ndarray, float, float]],
    ps,
    az_step: float = 20.0,
    el_offsets: Sequence[float] = (0.0, 12.0, 24.0, 36.0),
    coarse_res: int = 128,
    fine_res: int = 200,
    coarse_mesh: tuple[int, int] = (10, 20),
) -> tuple[float, float, float, list[float]]:
    """Silhouette IoU against several photographs of known relative geometry.

    ``views`` is a sequence of ``(mask, azimuth_deg, elevation_deg)`` giving each
    camera's pose *relative to the primary view*, which is therefore ``(0, 0)``.
    Only one global rotation is searched, and every view is rendered at its own
    relative pose plus that same offset -- so with a single view at ``(0, 0)``
    this is exactly :func:`best_pose_iou`.

    Sharing the offset is the whole point. Given one silhouette the pose search
    is free to pick whichever viewpoint flatters the shape, so an object can be
    the wrong depth for nothing: a monitor reconstructed as a narrow column
    scored 0.862 because a column and a panel have the same outline edge on.
    A second view at a different angle has to be explained by the *same* object
    in the *same* orientation, which is what makes the depth cost something.

    Returns ``(mean_iou, delta_azimuth, delta_elevation, per_view_iou)``.
    """
    from .render import render_views

    def sweep(
        cands: Sequence[tuple[float, float]], res: int, mesh: tuple[int, int] | None = None
    ) -> tuple[float, float, float, list[float]]:
        kw = {"n_eta": mesh[0], "n_omega": mesh[1]} if mesh else {}
        # Every view of every candidate offset in one render call: the poses are
        # independent, and batching them keeps this the same shape of work as
        # the single-view sweep rather than one call per view.
        poses = {
            f"{i}|{da}|{de}": (az + da, el + de)
            for da, de in cands
            for i, (_, az, el) in enumerate(views)
        }
        rendered = render_views(ps, poses, resolution=res, **kw)
        best = (-1.0, 0.0, 0.0, [])
        for da, de in cands:
            per = [
                aligned_iou(mask, rendered[f"{i}|{da}|{de}"].mask)
                for i, (mask, _, _) in enumerate(views)
            ]
            mean = float(np.mean(per))
            if mean > best[0]:
                best = (mean, da, de, per)
        return best

    coarse = [(a, e) for a in np.arange(-180.0, 180.0, az_step) for e in el_offsets]
    _, da, de, _ = sweep(coarse, coarse_res, coarse_mesh)
    half = az_step / 2.0
    fine = [(da + x, de + y) for x in (-half, 0.0, half) for y in (-8.0, 0.0, 8.0)]
    return sweep(fine, fine_res)


def silhouette_overlay(target: np.ndarray, pred: np.ndarray, size: int = 160) -> Image.Image:
    """Red = photo only, blue = primitives only, grey = agreement."""
    a = canonicalize_mask(target, size)
    b = canonicalize_mask(pred, size)
    rgb = np.ones((size, size, 3))
    rgb[a & ~b] = (0.90, 0.30, 0.28)
    rgb[b & ~a] = (0.25, 0.45, 0.88)
    rgb[a & b] = (0.62, 0.62, 0.62)
    return Image.fromarray((rgb * 255).astype(np.uint8))


# -- composition -----------------------------------------------------------

_LABEL_H = 20


def _labelled(img: Image.Image, label: str, width: int) -> Image.Image:
    img = img.convert("RGB")
    if img.width != width:
        img = img.resize((width, round(img.height * width / img.width)), Image.LANCZOS)
    canvas = Image.new("RGB", (width, img.height + _LABEL_H), "white")
    canvas.paste(img, (0, _LABEL_H))
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 5), label, fill=(20, 20, 20))
    draw.line([(0, _LABEL_H - 1), (width, _LABEL_H - 1)], fill=(220, 220, 220))
    return canvas


def contact_sheet(
    panels: list[tuple[str, Image.Image]], tile: int = 240, cols: int | None = None
) -> Image.Image:
    """Grid of labelled panels, used as the visual feedback sent to the model."""
    if not panels:
        return Image.new("RGB", (tile, tile), "white")
    cols = cols or len(panels)
    rows = (len(panels) + cols - 1) // cols
    cells = [_labelled(img, label, tile) for label, img in panels]
    cell_h = max(c.height for c in cells)
    sheet = Image.new("RGB", (cols * tile, rows * cell_h), "white")
    for i, cell in enumerate(cells):
        sheet.paste(cell, ((i % cols) * tile, (i // cols) * cell_h))
    draw = ImageDraw.Draw(sheet)
    for c in range(1, cols):
        draw.line([(c * tile, 0), (c * tile, sheet.height)], fill=(225, 225, 225))
    for r in range(1, rows):
        draw.line([(0, r * cell_h), (sheet.width, r * cell_h)], fill=(225, 225, 225))
    return sheet


def views_sheet(views: dict[str, RenderResult], tile: int = 240) -> Image.Image:
    return contact_sheet([(name, r.to_pil()) for name, r in views.items()], tile=tile)
