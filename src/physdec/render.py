"""A small dependency-free rasteriser for superquadric decompositions.

The agent loop needs to *see* its own hypothesis, so we need renders. Pulling in
PyTorch3D or a GL context for this would be heavy and fragile on macOS, and the
geometry is tiny (a few thousand triangles), so a vectorised NumPy z-buffer
rasteriser is plenty.

Produces, per view: an RGB shaded image, a float depth buffer, and a boolean
silhouette. The silhouette is what drives the objective part of the agent's
feedback signal.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .superquadric import PrimitiveSet, default_palette

BACKGROUND = np.array([1.0, 1.0, 1.0])
_KEY_LIGHT = np.array([0.4, 0.5, 0.9])
_FILL_LIGHT = np.array([-0.6, -0.3, 0.2])

# Objects live normalised inside a sphere of radius 0.5 (SuperDec's convention),
# so a fixed frame slightly larger than that keeps every render in the agent
# loop directly comparable -- an auto-fitting camera would silently rescale
# between iterations and make the critique renders misleading.
CANONICAL_RADIUS = 0.5
DEFAULT_ORTHO_SCALE = 0.58
DEFAULT_FOV_DEG = 40.0
DEFAULT_DISTANCE = 1.8


@dataclass
class Camera:
    """Pinhole (or orthographic) camera looking at the origin."""

    position: np.ndarray
    target: np.ndarray
    up: np.ndarray
    fov_deg: float = DEFAULT_FOV_DEG
    width: int = 320
    height: int = 320
    orthographic: bool = False
    ortho_scale: float = DEFAULT_ORTHO_SCALE
    roll_deg: float = 0.0

    @classmethod
    def from_spherical(
        cls,
        azimuth_deg: float,
        elevation_deg: float,
        distance: float = DEFAULT_DISTANCE,
        fov_deg: float = DEFAULT_FOV_DEG,
        resolution: int = 320,
        orthographic: bool = False,
        target=(0.0, 0.0, 0.0),
        ortho_scale: float = DEFAULT_ORTHO_SCALE,
        roll_deg: float = 0.0,
    ) -> "Camera":
        """Place a camera on a sphere around the object.

        Azimuth is measured about the +Z (up) axis with 0 deg on the +X axis,
        which is the object's front; positive azimuth swings toward +Y (its
        left). Elevation is degrees above the horizon. Roll tilts the camera in
        its own image plane; positive roll turns the object clockwise on screen,
        which is what the Choy2016 ShapeNet renderings sample.
        """
        az = math.radians(azimuth_deg)
        el = math.radians(np.clip(elevation_deg, -89.5, 89.5))
        d = float(distance)
        pos = np.array(
            [d * math.cos(el) * math.cos(az), d * math.cos(el) * math.sin(az), d * math.sin(el)]
        ) + np.asarray(target, dtype=np.float64)
        return cls(
            position=pos,
            target=np.asarray(target, dtype=np.float64),
            up=np.array([0.0, 0.0, 1.0]),
            fov_deg=fov_deg,
            width=resolution,
            height=resolution,
            orthographic=orthographic,
            ortho_scale=ortho_scale,
            roll_deg=roll_deg,
        )

    def view_matrix(self) -> np.ndarray:
        forward = self.target - self.position
        n = np.linalg.norm(forward)
        forward = forward / n if n > 1e-9 else np.array([0.0, 0.0, -1.0])
        up = self.up
        if abs(float(np.dot(forward, up))) > 0.999:  # looking straight down/up
            up = np.array([1.0, 0.0, 0.0])
        right = np.cross(forward, up)
        right /= np.linalg.norm(right)
        true_up = np.cross(right, forward)
        if self.roll_deg:
            r = math.radians(self.roll_deg)
            right, true_up = (
                math.cos(r) * right + math.sin(r) * true_up,
                -math.sin(r) * right + math.cos(r) * true_up,
            )
        return np.stack([right, true_up, -forward], axis=0)

    def project(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World points -> (pixel xy, view-space depth). Depth is +ve in front."""
        cam = (np.asarray(pts, dtype=np.float64) - self.position) @ self.view_matrix().T
        depth = -cam[:, 2]
        # fov_deg and ortho_scale both describe the VERTICAL extent; the
        # horizontal one follows from the aspect ratio, so pixels stay square.
        aspect = self.width / self.height
        if self.orthographic:
            span = self.ortho_scale
            sx = cam[:, 0] / (span * aspect)
            sy = cam[:, 1] / span
        else:
            f = 1.0 / math.tan(math.radians(self.fov_deg) / 2.0)
            safe = np.where(np.abs(depth) < 1e-6, 1e-6, depth)
            sx = f * cam[:, 0] / (safe * aspect)
            sy = f * cam[:, 1] / safe
        px = (sx + 1.0) * 0.5 * self.width
        py = (1.0 - sy) * 0.5 * self.height
        return np.stack([px, py], axis=-1), depth


@dataclass
class RenderResult:
    rgb: np.ndarray  # (H, W, 3) float in [0, 1]
    depth: np.ndarray  # (H, W) float, +inf where empty
    prim_id: np.ndarray  # (H, W) int, -1 where empty
    # Only with ``gbuffer=True``: the face under each pixel and where in it,
    # which is what per-pixel shading needs to interpolate anything.
    face_id: np.ndarray | None = None  # (H, W) int, -1 where empty
    bary: np.ndarray | None = None  # (H, W, 3) perspective-correct weights

    @property
    def mask(self) -> np.ndarray:
        return self.prim_id >= 0

    def to_pil(self):
        from PIL import Image

        return Image.fromarray((np.clip(self.rgb, 0, 1) * 255).astype(np.uint8))


def rasterize(
    verts: np.ndarray,
    faces: np.ndarray,
    face_prim: np.ndarray,
    camera: Camera,
    colors: np.ndarray | None = None,
    gbuffer: bool = False,
) -> RenderResult:
    """Z-buffered triangle rasterisation with simple two-light diffuse shading."""
    H, W = camera.height, camera.width
    depth_buf = np.full((H, W), np.inf)
    prim_buf = np.full((H, W), -1, dtype=np.int64)
    rgb = np.tile(BACKGROUND, (H, W, 1))
    face_buf = np.full((H, W), -1, dtype=np.int64) if gbuffer else None
    bary_buf = np.zeros((H, W, 3)) if gbuffer else None
    if len(faces) == 0:
        return RenderResult(rgb, depth_buf, prim_buf, face_buf, bary_buf)

    if colors is None:
        colors = default_palette(int(face_prim.max()) + 1 if len(face_prim) else 1)

    screen, depth = camera.project(verts)
    tri = screen[faces]  # (F, 3, 2)
    tri_d = depth[faces]  # (F, 3)

    # Signed area in screen space: negative means the winding faces away.
    ax, ay = tri[:, 0, 0], tri[:, 0, 1]
    bx, by = tri[:, 1, 0], tri[:, 1, 1]
    cx, cy = tri[:, 2, 0], tri[:, 2, 1]
    area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)

    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    fnorm = np.cross(v1 - v0, v2 - v0)
    fn_len = np.linalg.norm(fnorm, axis=1, keepdims=True)
    fnorm = np.divide(fnorm, fn_len, out=np.zeros_like(fnorm), where=fn_len > 1e-12)

    visible = (
        (np.abs(area) > 1e-9)
        & (tri_d > 1e-6).all(axis=1)
        & (tri[:, :, 0].max(axis=1) >= 0)
        & (tri[:, :, 0].min(axis=1) < W)
        & (tri[:, :, 1].max(axis=1) >= 0)
        & (tri[:, :, 1].min(axis=1) < H)
        & (area < 0)  # backface cull; our meshes are closed and consistently wound
    )
    idx = np.flatnonzero(visible)
    if idx.size == 0:
        return RenderResult(rgb, depth_buf, prim_buf, face_buf, bary_buf)

    shade = _shade(fnorm[idx], colors[face_prim[idx]])

    x0 = np.clip(np.floor(tri[idx, :, 0].min(axis=1)).astype(int), 0, W - 1)
    x1 = np.clip(np.ceil(tri[idx, :, 0].max(axis=1)).astype(int) + 1, 0, W)
    y0 = np.clip(np.floor(tri[idx, :, 1].min(axis=1)).astype(int), 0, H - 1)
    y1 = np.clip(np.ceil(tri[idx, :, 1].max(axis=1)).astype(int) + 1, 0, H)

    for k, f in enumerate(idx):
        xs, xe, ys, ye = x0[k], x1[k], y0[k], y1[k]
        if xe <= xs or ye <= ys:
            continue
        px = np.arange(xs, xe) + 0.5
        py = np.arange(ys, ye) + 0.5
        gx, gy = np.meshgrid(px, py)

        pax, pay = tri[f, 0]
        pbx, pby = tri[f, 1]
        pcx, pcy = tri[f, 2]
        inv = 1.0 / area[f]
        w0 = ((pbx - gx) * (pcy - gy) - (pby - gy) * (pcx - gx)) * inv
        w1 = ((pcx - gx) * (pay - gy) - (pcy - gy) * (pax - gx)) * inv
        w2 = 1.0 - w0 - w1
        hit = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        if not hit.any():
            continue

        # Perspective-correct interpolation of 1/z, then invert.
        da, db, dc = tri_d[f]
        inv_z = w0 / da + w1 / db + w2 / dc
        with np.errstate(divide="ignore", invalid="ignore"):
            z = np.where(inv_z > 1e-12, 1.0 / inv_z, np.inf)

        sub_depth = depth_buf[ys:ye, xs:xe]
        write = hit & (z < sub_depth)
        if not write.any():
            continue
        sub_depth[write] = z[write]
        prim_buf[ys:ye, xs:xe][write] = face_prim[f]
        rgb[ys:ye, xs:xe][write] = shade[k]
        if gbuffer:
            b = np.stack([w0, w1, w2], axis=-1)[write]
            if not camera.orthographic:
                # Screen-space weights are affine only under a parallel
                # projection; a pinhole camera needs them divided by depth.
                b = b / np.array([da, db, dc])
                b = b / b.sum(axis=-1, keepdims=True)
            face_buf[ys:ye, xs:xe][write] = f
            bary_buf[ys:ye, xs:xe][write] = b

    return RenderResult(rgb, depth_buf, prim_buf, face_buf, bary_buf)


def _shade(normals: np.ndarray, base: np.ndarray) -> np.ndarray:
    key = _KEY_LIGHT / np.linalg.norm(_KEY_LIGHT)
    fill = _FILL_LIGHT / np.linalg.norm(_FILL_LIGHT)
    lam = np.abs(normals @ key) * 0.72 + np.abs(normals @ fill) * 0.2 + 0.22
    return np.clip(base * lam[:, None], 0.0, 1.0)


def render(
    ps: PrimitiveSet,
    camera: Camera,
    n_eta: int = 18,
    n_omega: int = 36,
    colors: np.ndarray | None = None,
) -> RenderResult:
    verts, faces, face_prim = ps.mesh(n_eta, n_omega)
    if colors is None:
        colors = default_palette(max(len(ps), 1))
    return rasterize(verts, faces, face_prim, camera, colors)


# -- standard view sets ----------------------------------------------------

CANONICAL_VIEWS: dict[str, tuple[float, float]] = {
    "front": (0.0, 0.0),
    "left": (90.0, 0.0),
    "top": (0.0, 89.0),
    "three-quarter": (35.0, 20.0),
}


def render_views(
    ps: PrimitiveSet,
    views: dict[str, tuple[float, float]] | None = None,
    resolution: int = 260,
    distance: float = DEFAULT_DISTANCE,
    fov_deg: float = DEFAULT_FOV_DEG,
    orthographic: bool = True,
    n_eta: int = 18,
    n_omega: int = 36,
    ortho_scale: float = DEFAULT_ORTHO_SCALE,
) -> dict[str, RenderResult]:
    views = views or CANONICAL_VIEWS
    colors = default_palette(max(len(ps), 1))
    out: dict[str, RenderResult] = {}
    for name, (az, el) in views.items():
        cam = Camera.from_spherical(
            az, el, distance=distance, fov_deg=fov_deg,
            resolution=resolution, orthographic=orthographic, ortho_scale=ortho_scale,
        )
        out[name] = render(ps, cam, n_eta, n_omega, colors)
    return out


def silhouette_iou(a: np.ndarray, b: np.ndarray) -> float:
    """IoU of two boolean masks; 0 when both are empty."""
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 0.0
    return float(np.logical_and(a, b).sum() / union)
