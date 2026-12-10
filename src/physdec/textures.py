"""Material appearance: procedural textures and a lit render of a decomposition.

The agent's renders give every primitive its own flat colour, because the model
has to tell parts apart. That is the right picture for the model and the wrong
one for a person judging whether the result looks like the object. This draws
the same geometry as it would look made of what the agent said it is made of --
grain running along a wooden leg, brushed metal that picks up the sky, a woven
cushion, a veined stone base -- under a key light that throws a shadow on the
floor.

Everything is procedural, so there are no image assets, and every texture is
evaluated in its primitive's own frame and in metres. That is what makes them
behave: grain follows a leg however it is rotated, a pattern stays attached to
its part while the drop test tips it over, and a weave is the same size on a
sofa as on a footstool.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np
from PIL import Image

from .materials import Form, Material, lookup
from .render import Camera, rasterize
from .superquadric import PrimitiveSet


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


# Parts with no material are drawn in this, so a decomposition without any --
# SuperDec's, or a run from before materials -- still renders comparably.
CLAY = Material("clay", (Form("solid", 1000, ""),), (0.80, 0.80, 0.80), "plastic", 0.25, 24, 0.0)

KEY_DIR = _unit((0.35, -0.55, 0.76))  # toward the light: front-right, above
FILL_DIR = _unit((-0.55, 0.55, 0.30))
KEY_RGB = np.array([1.00, 0.96, 0.90]) * 1.05
FILL_RGB = np.array([0.60, 0.68, 0.82]) * 0.28
SKY = np.array([0.80, 0.86, 0.96])
BOUNCE = np.array([0.46, 0.44, 0.41])
ZENITH = np.array([0.50, 0.62, 0.86])
HORIZON = np.array([1.00, 1.00, 1.00])
FLOOR = np.array([0.30, 0.29, 0.27])


# -- noise -------------------------------------------------------------------


def _hash(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray) -> np.ndarray:
    h = (ix * 374761393 + iy * 668265263 + iz * 1442695041) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    h = h ^ (h >> 16)
    return (h & 0xFFFFFF) / float(0xFFFFFF)


def value_noise(p: np.ndarray) -> np.ndarray:
    """Smooth lattice noise in [0, 1] at points ``p`` of shape (N, 3)."""
    base = np.floor(p)
    f = p - base
    i = base.astype(np.int64)
    u = f * f * (3.0 - 2.0 * f)
    out = np.zeros(len(p))
    for dx in (0, 1):
        wx = u[:, 0] if dx else 1.0 - u[:, 0]
        for dy in (0, 1):
            wy = u[:, 1] if dy else 1.0 - u[:, 1]
            for dz in (0, 1):
                wz = u[:, 2] if dz else 1.0 - u[:, 2]
                out += wx * wy * wz * _hash(i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz)
    return out


def fbm(p: np.ndarray, octaves: int = 4) -> np.ndarray:
    """Fractal sum of :func:`value_noise`, still in [0, 1]."""
    total, amp, norm = np.zeros(len(p)), 1.0, 0.0
    for k in range(octaves):
        # A per-octave offset keeps the lattices from lining up at the origin.
        total += amp * value_noise(p * (2.0 ** k) + 17.31 * k)
        norm += amp
        amp *= 0.5
    return total / norm


def _band(period_m: float, pixel_m: float, min_px: float = 3.0) -> tuple[float, float]:
    """A texture period that the image can actually show, and how much to show.

    Real wood rings are millimetres apart, which at a few hundred pixels per
    object is well below one pixel and would alias into noise. The period is
    stretched to a few pixels and its contrast lowered by as much, which is what
    a mip-map would do and keeps a small render from looking like static.
    """
    eff = max(period_m, min_px * pixel_m)
    return eff, math.sqrt(period_m / eff)


# -- patterns ----------------------------------------------------------------
# Each returns a multiplicative (N, 3) modulation of the base colour with a
# mean near 1, so a colour read off the photo tints the pattern rather than
# replacing it.


def _grain_axes(L: np.ndarray, axis: np.ndarray):
    idx = np.arange(len(L))
    return L[idx, axis], L[idx, (axis + 1) % 3], L[idx, (axis + 2) % 3]


def _wood(L, axis, pixel_m):
    along, u, v = _grain_axes(L, axis)
    ring_p, ring_a = _band(0.007, pixel_m)
    warp = fbm(np.stack([along / 0.30, u / 0.04, v / 0.04], -1), 3)
    t = np.sqrt(u * u + v * v) / ring_p + 2.2 * warp
    ring = (0.5 + 0.5 * np.cos(2 * np.pi * t)) ** 2.5
    fib_p, fib_a = _band(0.0012, pixel_m)
    fibre = fbm(np.stack([along / (fib_p * 40), u / fib_p, v / fib_p], -1), 2)
    m = 1.04 - 0.30 * ring_a * ring + 0.12 * fib_a * (fibre - 0.5) + 0.14 * (warp - 0.5)
    hue = (0.07 * ring_a * ring)[:, None] * np.array([0.0, 0.35, 1.0])
    return m[:, None] - hue


def _brushed(L, axis, pixel_m):
    along, u, v = _grain_axes(L, axis)
    p, a = _band(0.0008, pixel_m)
    streak = fbm(np.stack([along / 0.25, u / p, v / p], -1), 2)
    blotch = fbm(L / 0.2, 2)
    m = 1.0 + 0.10 * a * (streak - 0.5) + 0.05 * (blotch - 0.5)
    return np.repeat(m[:, None], 3, axis=1)


def _marble(L, pixel_m):
    p, a = _band(0.12, pixel_m)
    turb = fbm(L / 0.16, 5)
    s = L @ _unit((0.55, 0.35, 0.76)) / p
    veins = np.abs(np.sin(np.pi * (s + 4.0 * turb)))
    vein = 1.0 - np.clip(veins / 0.18, 0.0, 1.0)
    mottle = fbm(L / 0.035, 3) - 0.5
    m = 1.02 - 0.32 * a * vein ** 1.5 + 0.07 * mottle
    tint = (0.10 * a * vein)[:, None] * np.array([1.0, 0.6, 0.0])
    return m[:, None] - tint


def _weave(L, Ln, pixel_m, period):
    """Basket weave, projected from three planes and blended by the normal.

    A single projection chosen by the dominant normal leaves a hard seam
    wherever a round cushion turns from facing up to facing forward.
    """
    p, a = _band(period, pixel_m)
    w = np.abs(Ln) ** 4
    w /= w.sum(axis=1, keepdims=True) + 1e-12
    thread = np.zeros(len(L))
    for ax in range(3):
        s, t = L[:, (ax + 1) % 3] / p, L[:, (ax + 2) % 3] / p
        over = (np.floor(s) + np.floor(t)) % 2 == 0
        across = np.where(over, t, s)
        thread += w[:, ax] * np.sin(np.pi * (across - np.floor(across))) ** 0.6
    slub = fbm(L / 0.05, 3) - 0.5
    m = 0.90 + 0.16 * a * thread + 0.10 * slub
    return np.repeat(m[:, None], 3, axis=1)


def _leather(L, pixel_m):
    p, a = _band(0.003, pixel_m)
    pebble = fbm(L / p, 3)
    broad = fbm(L / 0.15, 2)
    m = 0.98 + 0.18 * a * (pebble - 0.5) + 0.12 * (broad - 0.5)
    return np.repeat(m[:, None], 3, axis=1)


def _fine(L, pixel_m, period, amount):
    p, a = _band(period, pixel_m)
    m = 1.0 + amount * a * (fbm(L / p, 3) - 0.5) + 0.03 * (fbm(L / 0.1, 2) - 0.5)
    return np.repeat(m[:, None], 3, axis=1)


def _pattern(name: str, L, Ln, axis, pixel_m) -> np.ndarray:
    if name == "wood":
        return _wood(L, axis, pixel_m)
    if name == "brushed":
        return _brushed(L, axis, pixel_m)
    if name == "marble":
        return _marble(L, pixel_m)
    if name == "weave":
        return _weave(L, Ln, pixel_m, 0.004)
    if name == "leather":
        return _leather(L, pixel_m)
    if name == "rubber":
        return _fine(L, pixel_m, 0.004, 0.10)
    if name == "paper":
        return _fine(L, pixel_m, 0.0015, 0.10)
    if name == "glass":
        return np.ones((len(L), 3))
    return _fine(L, pixel_m, 0.05, 0.03)  # plastic, ceramic, clay


# -- mesh --------------------------------------------------------------------


@dataclass
class MaterialMesh:
    """Everything the shader needs per vertex, built once per decomposition."""

    verts: np.ndarray  # (V, 3) rest pose, object frame
    normals: np.ndarray  # (V, 3)
    faces: np.ndarray  # (F, 3)
    face_prim: np.ndarray  # (F,)
    vert_prim: np.ndarray  # (V,)
    local: np.ndarray  # (V, 3) position in the primitive's own frame, metres
    local_n: np.ndarray  # (V, 3) normal in the primitive's own frame
    materials: list[Material]
    albedo: np.ndarray  # (P, 3) linear
    grain: np.ndarray  # (P,) the local axis a grain or brushing runs along
    metres_per_unit: float


def material_mesh(ps: PrimitiveSet, n_eta: int = 24, n_omega: int = 48) -> MaterialMesh:
    # Texture sizes are in metres; the frame is normalised, so take the
    # object's largest dimension as one metre -- close enough for grain.
    lo, hi = ps.bounds()
    mpu = 1.0 / max(float((hi - lo).max()), 1e-9)
    vs, ns, fs, fp, vp, ls, lns = [], [], [], [], [], [], []
    offset = 0
    for k, p in enumerate(ps.primitives):
        v, f = p.mesh(n_eta, n_omega)
        _, nrm = p.surface_grid(n_eta, n_omega)
        n = nrm.reshape(-1, 3)
        if len(v) > len(n):
            # Hub vertices capping a truncated family; they sit on the axis,
            # so the direction out from the centre is the cap's normal.
            n = np.vstack([n, v[len(n):] - p.t])
        length = np.linalg.norm(n, axis=1)
        bad = length < 1e-9
        n[bad] = v[bad] - p.t
        n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        R = p.R
        vs.append(v)
        ns.append(n)
        fs.append(f + offset)
        fp.append(np.full(len(f), k))
        vp.append(np.full(len(v), k))
        ls.append((v - p.t) @ R * mpu)
        lns.append(n @ R)
        offset += len(v)
    mats = [lookup(p.material) or CLAY for p in ps.primitives]
    srgb = np.array([p.color or m.color for p, m in zip(ps.primitives, mats)], dtype=float)
    if not vs:
        z3, zi = np.zeros((0, 3)), np.zeros(0, dtype=np.int64)
        return MaterialMesh(z3, z3, np.zeros((0, 3), dtype=np.int64), zi, zi, z3, z3,
                            [], np.zeros((0, 3)), zi, mpu)
    return MaterialMesh(
        verts=np.concatenate(vs),
        normals=np.concatenate(ns),
        faces=np.concatenate(fs),
        face_prim=np.concatenate(fp),
        vert_prim=np.concatenate(vp),
        local=np.concatenate(ls),
        local_n=np.concatenate(lns),
        materials=mats,
        albedo=srgb ** 2.2,
        grain=np.array([int(np.argmax(p.size)) for p in ps.primitives]),
        metres_per_unit=mpu,
    )


def plain_mesh(verts: np.ndarray, faces: np.ndarray, material: Material = CLAY) -> MaterialMesh:
    """A bare triangle mesh as one part in one untextured material, with
    area-weighted vertex normals."""
    V = np.asarray(verts, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    lo, hi = V.min(0), V.max(0)
    mpu = 1.0 / max(float((hi - lo).max()), 1e-9)
    return MaterialMesh(verts=V, normals=N, faces=F, face_prim=np.zeros(len(F), dtype=np.int64),
                        vert_prim=np.zeros(len(V), dtype=np.int64), local=(V - (lo + hi) / 2.0) * mpu, local_n=N,
                        materials=[material], albedo=np.array([material.color], dtype=float) ** 2.2,
                        grain=np.zeros(1, dtype=np.int64), metres_per_unit=mpu)


# -- lighting ----------------------------------------------------------------


def camera_rays(camera: Camera) -> tuple[np.ndarray, np.ndarray]:
    """Per-pixel ray origins and unit directions, (H, W, 3) each."""
    H, W = camera.height, camera.width
    right, up, back = camera.view_matrix()
    forward = -back
    sx = (np.arange(W) + 0.5) / W * 2.0 - 1.0
    sy = 1.0 - (np.arange(H) + 0.5) / H * 2.0
    SX, SY = np.meshgrid(sx, sy)
    aspect = W / H
    if camera.orthographic:
        span = camera.ortho_scale
        origin = (camera.position + (SX * span * aspect)[..., None] * right
                  + (SY * span)[..., None] * up)
        direction = np.broadcast_to(forward, origin.shape).copy()
    else:
        f = 1.0 / math.tan(math.radians(camera.fov_deg) / 2.0)
        direction = ((SX * aspect / f)[..., None] * right
                     + (SY / f)[..., None] * up + forward)
        direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
        origin = np.broadcast_to(camera.position, direction.shape).copy()
    return origin, direction


def _environment(d: np.ndarray) -> np.ndarray:
    """What a mirror sees in direction ``d``: sky, a bright horizon, a floor,
    and a soft highlight where the key light is. Metals are mostly this."""
    z = d[:, 2:3]
    up = np.sqrt(np.clip(z, 0.0, 1.0))
    down = np.sqrt(np.clip(-z, 0.0, 1.0))
    env = np.where(z > 0, HORIZON * (1 - up) + ZENITH * up,
                   HORIZON * 0.8 * (1 - down) + FLOOR * down)
    glint = np.clip(d @ KEY_DIR, 0.0, 1.0) ** 48
    return env + 2.5 * glint[:, None]


class _ShadowMap:
    """Depth from the key light, for shadows on the object and on the floor."""

    def __init__(self, verts, faces, face_prim, floor: float, resolution: int = 768):
        lo, hi = verts.min(0), verts.max(0)
        centre = (lo + hi) / 2.0
        centre[2] = (floor + hi[2]) / 2.0
        radius = float(np.linalg.norm(hi - lo)) / 2.0
        # Wide enough to hold the shadow the object throws across the floor,
        # which reaches well past the object for a light this far from zenith.
        self.cam = Camera(position=centre + KEY_DIR * radius * 6.0, target=centre,
                          up=np.array([0.0, 0.0, 1.0]), width=resolution,
                          height=resolution, orthographic=True,
                          ortho_scale=radius * 2.2)
        ones = np.ones((int(face_prim.max()) + 1 if len(face_prim) else 1, 3))
        self.depth = rasterize(verts, faces, face_prim, self.cam, ones).depth
        self.texel = 2.0 * self.cam.ortho_scale / resolution

    def lit(self, pts: np.ndarray, ndl: np.ndarray | None = None) -> np.ndarray:
        """Fraction of a 3x3 neighbourhood that sees the light, per point."""
        if len(pts) == 0:
            return np.zeros(0)
        uv, d = self.cam.project(pts)
        res = self.depth.shape[0]
        slope = 1.0 if ndl is None else 1.0 - np.clip(ndl, 0.0, 1.0)
        bias = self.texel * (1.5 + 3.0 * slope)
        out = np.zeros(len(pts))
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                x = np.floor(uv[:, 0]).astype(int) + dx
                y = np.floor(uv[:, 1]).astype(int) + dy
                inside = (x >= 0) & (x < res) & (y >= 0) & (y < res)
                stored = np.full(len(pts), np.inf)
                stored[inside] = self.depth[y[inside], x[inside]]
                out += (d - bias <= stored)
        return out / 9.0


def _tonemap(c: np.ndarray) -> np.ndarray:
    knee = 0.8
    c = np.where(c < knee, c, knee + (1 - knee) * (1 - np.exp(-(c - knee) / (1 - knee))))
    return np.clip(c, 0.0, 1.0) ** (1 / 2.2)


def render_materials(
    ps: PrimitiveSet,
    camera: Camera,
    *,
    mesh: MaterialMesh | None = None,
    poses: Sequence[tuple[np.ndarray, np.ndarray]] | None = None,
    floor_z: float | None = None,
    supersample: int = 2,
    shadows: bool = True,
) -> Image.Image:
    """Draw ``ps`` in its materials. ``poses`` moves each primitive rigidly,
    ``(R, t)`` applied to its rest vertices, so a drop test can be animated
    with the textures staying on their parts."""
    mesh = mesh or material_mesh(ps)
    ss = max(1, int(supersample))
    cam = replace(camera, width=camera.width * ss, height=camera.height * ss)
    H, W = cam.height, cam.width
    canvas = np.ones((H, W, 3))
    if len(mesh.faces) == 0:
        return Image.fromarray((canvas * 255).astype(np.uint8)).resize(
            (camera.width, camera.height))

    V, N = mesh.verts, mesh.normals
    if poses is not None:
        V, N = V.copy(), N.copy()
        for k, (R, t) in enumerate(poses):
            sel = mesh.vert_prim == k
            V[sel] = V[sel] @ np.asarray(R).T + np.asarray(t)
            N[sel] = N[sel] @ np.asarray(R).T
    floor = float(V[:, 2].min()) if floor_z is None else float(floor_z)
    ones = np.ones((len(mesh.materials), 3))
    g = rasterize(V, mesh.faces, mesh.face_prim, cam, ones, gbuffer=True)
    shadow = _ShadowMap(V, mesh.faces, mesh.face_prim, floor) if shadows else None

    origin, direction = camera_rays(cam)
    lo, hi = V.min(0), V.max(0)
    centre, radius = (lo + hi) / 2.0, float(np.linalg.norm(hi - lo)) / 2.0

    # The floor: white, darkened only where the object shadows it, and the
    # shadow fades with distance so the frame edge does not cut it off hard.
    empty = g.face_id < 0
    if shadow is not None:
        dz = direction[..., 2]
        hits = empty & (dz < -1e-6)
        t = (floor - origin[..., 2][hits]) / dz[hits]
        gp = origin[hits] + t[:, None] * direction[hits]
        dist = np.linalg.norm(gp[:, :2] - centre[:2], axis=1) / max(radius, 1e-9)
        fade = np.exp(-(dist / 1.6) ** 2)
        dark = (1.0 - shadow.lit(gp)) * fade
        canvas[hits] = (1.0 - 0.42 * dark)[:, None]

    m = ~empty
    fid = g.face_id[m]
    b = g.bary[m]
    tri = mesh.faces[fid]
    prim = mesh.face_prim[fid]
    P = np.einsum("mi,mij->mj", b, V[tri])
    Nw = np.einsum("mi,mij->mj", b, N[tri])
    Nw /= np.maximum(np.linalg.norm(Nw, axis=1, keepdims=True), 1e-12)
    L = np.einsum("mi,mij->mj", b, mesh.local[tri])
    Ln = np.einsum("mi,mij->mj", b, mesh.local_n[tri])
    Ln /= np.maximum(np.linalg.norm(Ln, axis=1, keepdims=True), 1e-12)

    view = (-direction[m]) if not cam.orthographic else np.broadcast_to(
        -direction[0, 0], P.shape)
    facing = np.sum(Nw * view, axis=1) < 0
    Nw[facing] = -Nw[facing]

    world_per_px = (2.0 * cam.ortho_scale / H if cam.orthographic else
                    2.0 * float(np.linalg.norm(cam.position - cam.target))
                    * math.tan(math.radians(cam.fov_deg) / 2.0) / H)
    pixel_m = world_per_px * mesh.metres_per_unit

    albedo = mesh.albedo[prim].copy()
    patterns = np.array([mat.pattern for mat in mesh.materials])
    for name in set(patterns.tolist()):
        sel = patterns[prim] == name
        albedo[sel] *= _pattern(name, L[sel], Ln[sel], mesh.grain[prim[sel]], pixel_m)
    albedo = np.clip(albedo, 0.0, 1.0)

    ks = np.array([mat.specular for mat in mesh.materials])[prim]
    shin = np.array([mat.shininess for mat in mesh.materials])[prim]
    metal = np.array([mat.metallic for mat in mesh.materials])[prim][:, None]
    cloth = np.isin(patterns[prim], ("weave",))[:, None]

    ndl = np.clip(Nw @ KEY_DIR, 0.0, 1.0)
    lit = shadow.lit(P, ndl) if shadow is not None else np.ones(len(P))
    key = (ndl * lit)[:, None]
    fill = np.clip(Nw @ FILL_DIR, 0.0, 1.0)[:, None]
    hemi = BOUNCE + (SKY - BOUNCE) * (0.5 + 0.5 * Nw[:, 2:3])
    ndv = np.clip(np.sum(Nw * view, axis=1), 0.0, 1.0)[:, None]
    half = view + KEY_DIR
    half /= np.linalg.norm(half, axis=1, keepdims=True)
    ndh = np.clip(np.sum(Nw * half, axis=1), 0.0, 1.0)
    highlight = (ndh ** shin * (shin + 8) / (8 * np.pi) * ks)[:, None] * key * KEY_RGB
    refl = 2.0 * np.sum(Nw * view, axis=1, keepdims=True) * Nw - view
    env = _environment(refl)
    fresnel = 0.04 + 0.96 * (1.0 - ndv) ** 5

    diffuse = albedo * (key * KEY_RGB + fill * FILL_RGB + 0.42 * hemi)
    sheen = cloth * albedo * 0.35 * (1.0 - ndv) ** 3
    dielectric = diffuse + sheen + ks[:, None] * fresnel * env * 0.8 + np.minimum(highlight, 3.0)
    # A metal has no diffuse term: its colour is the environment tinted by it.
    shadowed_env = env * (0.55 + 0.45 * lit[:, None])
    metallic = albedo * (0.12 * diffuse + 0.88 * shadowed_env) + np.minimum(highlight, 3.0) * albedo
    colour = dielectric * (1.0 - metal) + metallic * metal
    # The floor is already in display terms; only the lit object is tone mapped,
    # so the page stays white instead of settling at the curve's 0.96.
    canvas[m] = _tonemap(colour)

    out = canvas
    if ss > 1:
        out = out.reshape(camera.height, ss, camera.width, ss, 3).mean(axis=(1, 3))
    return Image.fromarray((out * 255).round().astype(np.uint8))


def fit_camera(
    ps: PrimitiveSet, azimuth_deg: float = 35.0, elevation_deg: float = 18.0,
    resolution: int = 320, margin: float = 0.62,
) -> Camera:
    """An orthographic camera framing ``ps`` and the floor just under it."""
    lo, hi = ps.bounds()
    centre = (lo + hi) / 2.0
    return Camera.from_spherical(
        azimuth_deg, elevation_deg, distance=5.0, resolution=resolution,
        orthographic=True, target=tuple(centre),
        ortho_scale=margin * float(np.linalg.norm(hi - lo)),
    )
