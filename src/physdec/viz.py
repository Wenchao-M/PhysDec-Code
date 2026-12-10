"""Figures: the exponent reference sheet and the end-of-run summary montage."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import KDTree

from .imaging import contact_sheet, silhouette_overlay
from .render import Camera, rasterize, render
from .superquadric import PrimitiveSet, Superquadric

# Weighted toward the low end, where nearly every man-made part lives.
_GRID_E1 = (0.1, 0.25, 0.5, 1.0, 1.4)
_GRID_E2 = (0.1, 0.25, 0.5, 1.0, 1.4)

# The exponents only read correctly on isotropic blobs; real parts are plates,
# tubes and rods, so the sheet shows those explicitly with their parameters.
_ANISOTROPIC = [
    ("plate", (0.28, 0.20, 0.02), (0.1, 0.1), (0, 0, 0)),
    ("rod along local Z", (0.02, 0.02, 0.28), (0.1, 1.0), (0, 0, 0)),
    ("tube along object X", (0.04, 0.04, 0.30), (0.4, 1.0), (0, 90, 0)),
    ("plate swept 25 deg", (0.06, 0.26, 0.015), (0.15, 0.6), (0, 0, 25)),
    ("box", (0.20, 0.14, 0.26), (0.15, 0.15), (0, 0, 0)),
]

# The non-default families, shown next to the ellipsoid a model would otherwise
# reach for. Describing a hole in words does not stop a model approximating it
# with a solid box; seeing the two side by side does.
_FAMILIES = [
    ("ring", dict(kind="toroid", hole=3.0), (0.26, 0.26, 0.07), (1.0, 1.0), (0, 0, 0)),
    ("square ring", dict(kind="toroid", hole=2.5), (0.24, 0.24, 0.10), (0.3, 0.2), (0, 0, 0)),
    ("open tub", dict(kind="toroid", hole=1.6), (0.22, 0.16, 0.18), (0.4, 0.3), (0, 0, 0)),
    ("ring along object X", dict(kind="toroid", hole=3.0), (0.22, 0.22, 0.06), (1.0, 1.0), (0, 90, 0)),
    ("pedestal waist 0.35", dict(kind="hyperboloid1", waist=0.35), (0.18, 0.18, 0.26), (0.6, 1.0), (0, 0, 0)),
    ("solid, for contrast", {}, (0.24, 0.24, 0.09), (0.4, 1.0), (0, 0, 0)),
]


# Light grey through amber to dark red. Errors read as heat against a white
# page, and the light end stays visible rather than vanishing into the
# background the way a white-to-red ramp does.
_ERROR_RAMP = (
    (0.00, (214, 219, 226)),
    (0.35, (247, 200, 96)),
    (0.70, (231, 110, 42)),
    (1.00, (146, 20, 32)),
)


def error_colors(values: np.ndarray, vmax: float) -> np.ndarray:
    """Map per-point errors to RGB through `_ERROR_RAMP`, clipped at `vmax`.

    `vmax` is a parameter rather than taken from the data because these images
    are only worth looking at side by side, and a per-panel scale would repaint
    a worse decomposition in exactly the same colours as a better one.
    """
    t = np.clip(np.asarray(values, dtype=np.float64) / max(vmax, 1e-12), 0.0, 1.0)
    stops = np.array([s for s, _ in _ERROR_RAMP])
    cols = np.array([c for _, c in _ERROR_RAMP], dtype=np.float64)
    idx = np.clip(np.searchsorted(stops, t, side="right") - 1, 0, len(stops) - 2)
    span = stops[idx + 1] - stops[idx]
    frac = ((t - stops[idx]) / np.where(span > 0, span, 1.0))[:, None]
    return (cols[idx] * (1 - frac) + cols[idx + 1] * frac).astype(np.uint8)


CANONICAL_ERROR_VIEWS = (("front", 0.0, 8.0), ("left", 90.0, 8.0), ("top", 0.0, 82.0))

def chamfer_error_sheet(
    ps: PrimitiveSet,
    gt: np.ndarray,
    xform: np.ndarray,
    resolution: int = 230,
    tail: float = 0.70,
):
    """Where the 3D error lives, drawn in the model's own frame.

    The numbers can say "missing toward +Y". They cannot distinguish a panel
    that is short on one side from one that is uniformly a ring too small all
    the way round, and those want opposite fixes. The error is a spatial
    pattern, so show it as one.

    Grey is the surface we built. Points are ground truth coloured by distance
    to that surface, and only the worst ``tail`` of them is drawn -- plotting
    every point buries the grey shape, which is the reference the error has to
    be read against. Views are the canonical ones the model already reasons in.
    """
    from .chamfer import apply

    verts, faces, fprim = ps.mesh(20, 40)
    if len(verts) == 0 or len(gt) == 0:
        return None
    gt_local = apply(np.linalg.inv(xform), gt)
    d = KDTree(verts).query(gt_local)[0]

    allv = np.vstack([verts, gt_local])
    lo, hi = allv.min(0), allv.max(0)
    centre, span = (lo + hi) / 2, float((hi - lo).max())
    vmax = float(np.quantile(d, 0.97)) or 1e-6
    cols = error_colors(d, vmax)
    grey = np.tile(np.array([0.80, 0.81, 0.83]), (max(len(ps.primitives), 1), 1))
    cut = float(np.quantile(d, tail))

    pad, hdr, cap = 8, 30, 18
    n = len(CANONICAL_ERROR_VIEWS)
    sheet = Image.new("RGB", (n * resolution + (n + 1) * pad,
                              resolution + hdr + cap + pad), "white")
    sd = ImageDraw.Draw(sheet)
    sd.text((pad, 4), "3D error: grey is your surface, dots are the true surface "
                      "coloured by how far it sits from yours", fill=(60, 60, 60))
    sd.text((pad, 16), f"pale -> dark red is 0 -> {vmax:.3f}; only the worst "
                       f"{100 * (1 - tail):.0f}% of the truth is drawn",
            fill=(120, 120, 120))

    for i, (name, az, el) in enumerate(CANONICAL_ERROR_VIEWS):
        cam = Camera.from_spherical(az, el, distance=5.0, resolution=resolution,
                                    orthographic=True, target=tuple(centre),
                                    ortho_scale=0.60 * span)
        img = Image.fromarray(
            (rasterize(verts, faces, fprim, cam, grey).rgb * 255).astype("uint8"))
        dd = ImageDraw.Draw(img)
        uv, _ = cam.project(gt_local)
        sel = np.where(d >= cut)[0]
        for j in sel[np.argsort(d[sel])]:      # worst last, so they win overlaps
            u, v = uv[j]
            if 0 <= u < resolution and 0 <= v < resolution:
                r = 1 if d[j] < vmax * 0.5 else 2
                dd.ellipse([u - r, v - r, u + r, v + r],
                           fill=tuple(int(q) for q in cols[j]))
        x = pad + i * (resolution + pad)
        sheet.paste(img, (x, hdr))
        sd.text((x, hdr + resolution + 3), name, fill=(110, 110, 110))
    return sheet


def _collapse_frames(traj: list, n: int) -> list[int]:
    """Pick frame indices at equal *displacement* progress, not equal time.

    Equal time is the obvious choice and the wrong one: a decomposition that
    falls over is usually flat within the first second, so three of four frames
    would show the same settled heap. Sampling by how far the thing has moved
    spends the frames on the part where something is actually happening.
    """
    if len(traj) <= n:
        return list(range(len(traj)))
    d = np.asarray(traj, dtype=float)
    d = np.maximum.accumulate(d)                 # progress, never backwards
    total = d[-1]
    if total <= 1e-9:
        return [0, len(d) // 3, 2 * len(d) // 3, len(d) - 1][:n]
    want = np.linspace(0.0, 1.0, n) * total
    return [int(np.searchsorted(d, w)) for w in want]


def physics_sheet(ps: PrimitiveSet, resolution: int = 200, seconds: float = 3.0,
                  frames: int = 4):
    """Before and after being released, with the parts coloured by what failed.

    The numbers say a decomposition tilted 44 degrees; they cannot say why. The
    picture can: four legs bunched on one side with the seat overhanging, or a
    backrest hanging in space a visible distance from anything that could hold
    it. Red is a part the checks flagged, green is a part carrying the object on
    the floor, grey is legitimately in the air.

    Returns None if there is nothing wrong, so callers can attach it only when
    it would say something. The second panel needs MuJoCo; without it the first
    panel alone is still returned, since clearance and connectivity are geometry.
    """
    from .physics import (
        CONTACT_TOL, GROUND_TOL, PhysicsUnavailable, contact_components,
        convex_pieces, ground_clearance, simulate,
    )

    if not ps.primitives:
        return None
    labels, _, _ = contact_components(ps, CONTACT_TOL)
    clear, uneven = ground_clearance(ps)
    flagged = {n for n, _ in uneven}
    n_comp = int(labels.max()) + 1 if len(labels) else 1

    fell = False
    try:
        r = simulate(ps)
        fell = not r.plausible
    except PhysicsUnavailable:
        r = None
    if n_comp == 1 and not flagged and not fell:
        return None  # nothing to show

    main = int(np.argmax(np.bincount(labels)))
    cols = np.array([
        (0.87, 0.24, 0.22) if (int(labels[i]) != main or p.name in flagged)
        else ((0.45, 0.68, 0.50) if clear.get(p.name, 1.0) <= GROUND_TOL
              else (0.70, 0.72, 0.76))
        for i, p in enumerate(ps.primitives)
    ], dtype=float)

    verts, faces, fprim = ps.mesh(20, 40)
    floor = float(verts[:, 2].min())
    verts = verts - np.array([0.0, 0.0, floor])
    lo, hi = verts.min(0), verts.max(0)
    centre = (lo + hi) / 2
    cam = Camera.from_spherical(
        36.0, 13.0, distance=5.0, resolution=resolution, orthographic=True,
        target=tuple(centre), ortho_scale=0.64 * float((hi - lo).max()),
    )

    def shot(v):
        img = Image.fromarray((rasterize(v, faces, fprim, cam, cols).rgb * 255).astype("uint8"))
        d = ImageDraw.Draw(img)
        span = float((hi - lo)[:2].max()) * 1.25
        for s in (-1, 1):
            pts = np.vstack([[centre[0] - span, centre[1] + s * span * 0.5, 0.0],
                             [centre[0] + span, centre[1] + s * span * 0.5, 0.0]])
            (u0, v0), (u1, v1) = cam.project(pts)[0]
            d.line([(u0, v0), (u1, v1)], fill=(200, 206, 214), width=2)
        return img

    panels = [("t = 0, as you placed it", shot(verts))]
    if r is not None:
        traj = _trajectory(ps, labels, verts, seconds)
        if traj:
            moved, poses = traj
            for i in _collapse_frames(moved, frames)[1:]:
                panels.append((f"t = {i * 0.002 * _STRIDE:.2f}s", shot(poses[i])))

    pad, hdr = 8, 34
    w = len(panels) * resolution + (len(panels) + 1) * pad
    sheet = Image.new("RGB", (w, resolution + hdr + pad + 16), "white")
    d = ImageDraw.Draw(sheet)
    d.text((pad, 4), "released under gravity, left to right.   red = flagged by "
                     "the physics check   green = on the floor   grey = in the air",
           fill=(90, 90, 90))
    d.text((pad, 18), "frames are spaced by how far it has moved, not by time, so "
                      "they show the collapse rather than the aftermath",
           fill=(140, 140, 140))
    for i, (label, img) in enumerate(panels):
        x = pad + i * (resolution + pad)
        sheet.paste(img, (x, hdr))
        d.text((x, hdr + resolution + 3), label, fill=(60, 60, 60))
    return sheet


_STRIDE = 15  # simulation steps between recorded poses


def _trajectory(ps: PrimitiveSet, labels, verts0, seconds: float):
    """Record the whole collapse: (displacement per sample, posed vertices).

    The two-panel version only had the start and the end, which cannot
    distinguish one part falling and taking the rest with it from the whole
    assembly tipping at once -- and those want different fixes.
    """
    import mujoco

    from .physics import mujoco_xml

    xml, _ = mujoco_xml(ps, labels)
    try:
        model = mujoco.MjModel.from_xml_string(xml)
    except Exception:
        return None
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    spans, bids = [], []
    off = 0
    for k, p in enumerate(ps.primitives):
        n = len(p.mesh(20, 40)[0])
        spans.append((off, off + n))
        bids.append(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY,
                                      f"comp{int(labels[k])}"))
        off += n

    def pose():
        out = verts0.copy()
        for k, (a, b) in enumerate(spans):
            rot = data.xmat[bids[k]].reshape(3, 3)
            out[a:b] = verts0[a:b] @ rot.T + data.xpos[bids[k]]
        return out

    start = np.array([data.xpos[b].copy() for b in bids])
    poses, moved = [pose()], [0.0]
    for _ in range(int(seconds / 0.002) // _STRIDE):
        for _ in range(_STRIDE):
            mujoco.mj_step(model, data)
        now = np.array([data.xpos[b] for b in bids])
        moved.append(float(np.linalg.norm(now - start, axis=1).max()))
        poses.append(pose())
    return moved, poses


def shape_reference_sheet(cell: int = 118, cache: Path | None = None) -> Image.Image:
    """A rendered parameter lookup table, attached to the proposal prompt.

    Showing the model what the parameters actually look like in *our* renderer
    is more reliable than describing them in words. Two blocks: the [e1, e2]
    grid on an isotropic blob, and a row of realistically anisotropic parts
    with their full parameters printed, since that is the case models actually
    have to get right.
    """
    if cache is not None and cache.exists():
        return Image.open(cache).convert("RGB")

    pad_l, pad_t = 58, 40
    foot = 78
    cam = Camera.from_spherical(35, 22, orthographic=True, resolution=cell, ortho_scale=0.40)
    width = pad_l + cell * max(len(_GRID_E2), len(_FAMILIES))
    height = pad_t + cell * len(_GRID_E1) + (foot + cell) * 2
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)

    for i, e1 in enumerate(_GRID_E1):
        for j, e2 in enumerate(_GRID_E2):
            ps = PrimitiveSet(primitives=[Superquadric(size=(0.28, 0.28, 0.28), shape=(e1, e2))])
            sheet.paste(render(ps, cam, 22, 44).to_pil(), (pad_l + j * cell, pad_t + i * cell))
        draw.text((4, pad_t + i * cell + cell // 2 - 4), f"e1 = {e1:.2f}", fill=(20, 20, 20))
    for j, e2 in enumerate(_GRID_E2):
        draw.text((pad_l + j * cell + cell // 2 - 20, 24), f"e2 = {e2:.2f}", fill=(20, 20, 20))
    draw.text((4, 6), "shape exponents, on an equal-sided blob.  "
                     "viewed front-left-above; the primitive's local +Z is up the page.",
              fill=(20, 20, 20))

    y0 = pad_t + cell * len(_GRID_E1) + 8
    draw.line([(0, y0), (width, y0)], fill=(180, 180, 180))
    draw.text((4, y0 + 6), "the same parameters on realistically anisotropic parts, "
                           "all drawn at one scale", fill=(20, 20, 20))
    for k, (label, size, shape, rot) in enumerate(_ANISOTROPIC):
        ps = PrimitiveSet(
            primitives=[Superquadric(size=size, shape=shape, rotation_deg=rot)]
        )
        sheet.paste(render(ps, cam, 22, 44).to_pil(), (pad_l + k * cell, y0 + 22))
        lines = [
            label,
            "size " + ", ".join(f"{v:.3f}".rstrip("0") for v in size),
            "shape " + ", ".join(f"{v:.2f}" for v in shape),
        ]
        if any(rot):
            lines.append("rot " + ", ".join(str(int(v)) for v in rot))
        for line_i, line in enumerate(lines):
            draw.text((pad_l + k * cell + 3, y0 + 22 + cell + line_i * 12), line,
                      fill=(20, 20, 20))

    y1 = y0 + 22 + cell + foot - 12
    draw.line([(0, y1), (width, y1)], fill=(180, 180, 180))
    draw.text((4, y1 + 6), 'the optional "kind" families. omit "kind" for the '
                           "solid default on the right", fill=(20, 20, 20))
    for k, (label, extra, size, shape, rot) in enumerate(_FAMILIES):
        ps = PrimitiveSet(
            primitives=[Superquadric(size=size, shape=shape, rotation_deg=rot, **extra)]
        )
        sheet.paste(render(ps, cam, 26, 52).to_pil(), (pad_l + k * cell, y1 + 22))
        lines = [label]
        if extra:
            key = "hole" if extra["kind"] == "toroid" else "waist"
            lines.append(f'kind {extra["kind"]}')
            lines.append(f"{key} {extra[key]:g}, shape " + ", ".join(f"{v:.1f}" for v in shape))
        else:
            lines.append("no kind field")
            lines.append("shape " + ", ".join(f"{v:.1f}" for v in shape))
        if any(rot):
            lines.append("rot " + ", ".join(str(int(v)) for v in rot))
        for line_i, line in enumerate(lines):
            draw.text((pad_l + k * cell + 3, y1 + 22 + cell + line_i * 12), line,
                      fill=(20, 20, 20))

    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(cache)
    return sheet


def material_sheet(
    ps: PrimitiveSet, photo: Image.Image, camera: dict | None = None, tile: int = 300,
) -> Image.Image:
    """The input photo next to the decomposition drawn in its materials.

    The per-primitive colours the agent works from say which part is which; this
    says whether the result looks like the object -- and whether the materials
    the model chose are the ones in the photo.
    """
    from .textures import fit_camera, material_mesh, render_materials

    mesh = material_mesh(ps)
    panels: list[tuple[str, Image.Image]] = [("input photo", photo)]
    if camera is not None:
        cam = Camera.from_spherical(
            camera.get("azimuth_deg", 35.0), camera.get("elevation_deg", 15.0),
            resolution=tile, orthographic=False, roll_deg=camera.get("roll_deg", 0.0),
        )
        panels.append(("photo pose", render_materials(ps, cam, mesh=mesh)))
    for name, az, el in (("three-quarter", 35.0, 18.0), ("front", 0.0, 8.0),
                         ("left", 90.0, 8.0), ("back three-quarter", 215.0, 18.0)):
        panels.append((name, render_materials(ps, fit_camera(ps, az, el, tile), mesh=mesh)))
    sheet = contact_sheet(panels, tile=tile, cols=min(len(panels), 3))
    parts = sorted({(p.material or "none") for p in ps.primitives})
    footer = f"materials: {', '.join(parts)}"
    out = Image.new("RGB", (sheet.width, sheet.height + 22), "white")
    out.paste(sheet, (0, 0))
    ImageDraw.Draw(out).text((6, sheet.height + 5), footer, fill=(40, 40, 40))
    return out


def iteration_strip(
    photo: Image.Image,
    iterations: list[tuple[str, Image.Image]],
    tile: int = 200,
) -> Image.Image:
    """Photo followed by one panel per refinement round."""
    return contact_sheet([("input photo", photo), *iterations], tile=tile)


def summary_figure(
    photo: Image.Image,
    target_mask: np.ndarray,
    final_views: dict,
    final_mask: np.ndarray,
    metrics: dict,
    tile: int = 220,
) -> Image.Image:
    """Input, every canonical view of the result, and the silhouette agreement."""
    panels: list[tuple[str, Image.Image]] = [("input photo", photo)]
    panels += [(name, r.to_pil()) for name, r in final_views.items()]
    panels.append(
        (
            f"silhouette IoU {metrics.get('iou', 0):.3f}",
            silhouette_overlay(target_mask, final_mask),
        )
    )
    cols = min(len(panels), 4)
    sheet = contact_sheet(panels, tile=tile, cols=cols)

    footer_h = 26
    out = Image.new("RGB", (sheet.width, sheet.height + footer_h), "white")
    out.paste(sheet, (0, 0))
    draw = ImageDraw.Draw(out)
    caption = "   ".join(
        f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in metrics.items()
    )
    draw.text((6, sheet.height + 7), caption, fill=(20, 20, 20))
    return out
