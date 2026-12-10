"""Superquadric primitives (Barr 1981), parameterised as in SuperDec.

A superquadric in canonical pose is five numbers -- semi-axes ``(sx, sy, sz)``
and shape exponents ``(e1, e2)`` -- plus six for pose, giving the 11 parameters
SuperDec predicts per primitive. The implicit inside-outside function is

    f(x) = ((x/sx)^(2/e2) + (y/sy)^(2/e2))^(e2/e1) + (z/sz)^(2/e1)

and the radial distance from a point to the surface is

    d_r = |x| * |1 - f(x)^(-e1/2)| .

``e1`` controls the north-south profile and ``e2`` the east-west cross-section:
both near 0.1 gives a box, both 1.0 gives an ellipsoid, ``e1`` small with
``e2`` 1.0 gives a cylinder.

Barr defines four superquadric families, not one, and ``kind`` selects among
them. SuperDec only uses the first; the others are here because a
superellipsoid cannot express a hole, and a hole is exactly what the
single-image pipeline was missing on open shapes like a boat hull:

``ellipsoid``
    Barr's superellipsoid. The default and the only family SuperDec predicts.
``toroid``
    Supertoroid. One extra parameter ``hole`` (Barr's alpha) opens a ring
    through the middle. ``hole = 1`` closes the hole to a point; larger values
    widen it. This is the family for anything genuinely hollow.
``hyperboloid1``
    Superhyperboloid of one sheet -- a waisted shape, narrow in the middle and
    flared at both ends. ``waist`` is the ratio of the middle radius to the end
    radius. Useful for pedestals, stems and hourglass profiles.
``hyperboloid2``
    Superhyperboloid of two sheets -- two disjoint flared caps facing away from
    each other along Z. Rarely the right description of a single object part;
    included for completeness.

Barr's hyperboloids are unbounded, so both are truncated here. Every family is
normalised so that ``size`` keeps one consistent meaning: the half-extent of
the primitive's axis-aligned bounding box in its own frame. That invariant is
what the prompts, the overlap penalty and the scene layout all assume.

Two extensions, both off by default so that every earlier result is unchanged:

* Barr's global deformations. ``taper`` narrows or widens the part linearly
  along its ``deform_axis``, and ``bend_deg`` curves that axis into a circular
  arc toward ``bend_dir_deg``. ``size`` is then the undeformed half-extent, so
  a tapered or bent part's bounding box is no longer exactly ``+-size``.
* ``tube``: a superellipse profile (half-axes ``size[0]``, ``size[1]``,
  exponent ``shape[1]``) swept along a cubic Bezier ``spine`` of four control
  points in the primitive's own frame, scaled linearly end to end by
  ``taper[0]``. ``size[2]`` is derived: half the chord from first to last point.

A radial array -- ``"repeat": {"count": n, "center": [x, y]}`` on one written
part -- is n copies spaced evenly about the vertical axis through (x, y). The
set holds every copy as an ordinary primitive, so geometry, rendering and
physics need nothing new; each copy's ``array`` records ``(group, k, n, cx,
cy)``, and :meth:`PrimitiveSet.to_dict` writes a complete ring back as the one
part the model wrote.

The canonical object frame used throughout this project is **Z-up**, with +X
pointing out the front of the object and +Y to its left, and the object
normalised into a unit-diameter sphere centred at the origin (the same
normalisation SuperDec applies before inference).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from .materials import canonical as canonical_material
from .materials import canonical_form, color_hex, parse_color, resolved_form

# Degenerate exponents blow up the powers below; SuperDec clamps similarly.
EPS_MIN, EPS_MAX = 0.1, 1.9
SIZE_MIN, SIZE_MAX = 1e-3, 2.0

KINDS = ("ellipsoid", "toroid", "hyperboloid1", "hyperboloid2", "tube")
TAPER_MAX = 0.9
BEND_MAX_DEG = 180.0
AXES = {"x": 0, "y": 1, "z": 2}
# hole = 1 pinches the ring shut at the axis; below that a supertoroid folds
# through itself and stops being a surface, so 1 is the floor rather than 0.
HOLE_MIN, HOLE_MAX = 1.0, 8.0
# waist is the middle radius over the end radius. At 1 a hyperboloid degenerates
# into a cylinder and its z-normalisation divides by zero.
WAIST_MIN, WAIST_MAX = 0.05, 0.95
REPEAT_MAX = 48


def scaled_spine(p: "Superquadric", k: float):
    """A tube's spine scaled with the rest of it (``None`` for other families)."""
    return None if p.spine is None else tuple(tuple(v * k for v in row) for row in p.spine)


def _spow(base: np.ndarray, exponent: float) -> np.ndarray:
    """Signed power: ``sign(b) * |b|**e``, the standard superquadric helper."""
    return np.sign(base) * (np.abs(base) ** exponent)


def _sec(theta: np.ndarray) -> np.ndarray:
    """``1 / cos`` keeping the sign, with the magnitude bounded.

    Clamping ``cos`` to a positive floor instead would be a silent disaster on
    the two-sheet hyperboloid, whose second sheet lives where cosine is
    negative: the secant flips to +1e9 and the sheet is flung to infinity.
    """
    c = np.cos(theta)
    return np.sign(c) / np.maximum(np.abs(c), 1e-9)


def euler_to_matrix(rx: float, ry: float, rz: float, degrees: bool = True) -> np.ndarray:
    """Intrinsic X-Y-Z Euler angles to a rotation matrix (R = Rz @ Ry @ Rx)."""
    if degrees:
        rx, ry, rz = math.radians(rx), math.radians(ry), math.radians(rz)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    return np.array(
        [
            [cy * cz, cz * sx * sy - cx * sz, cx * cz * sy + sx * sz],
            [cy * sz, cx * cz + sx * sy * sz, -cz * sx + cx * sy * sz],
            [-sy, cy * sx, cx * cy],
        ],
        dtype=np.float64,
    )


def matrix_to_euler(R: np.ndarray, degrees: bool = True) -> tuple[float, float, float]:
    """Inverse of :func:`euler_to_matrix` (gimbal-locked case picks rz = 0)."""
    sy = -R[2, 0]
    sy = float(np.clip(sy, -1.0, 1.0))
    ry = math.asin(sy)
    if abs(sy) < 1.0 - 1e-7:
        rx = math.atan2(R[2, 1], R[2, 2])
        rz = math.atan2(R[1, 0], R[0, 0])
    else:
        rx = math.atan2(-R[1, 2], R[1, 1])
        rz = 0.0
    if degrees:
        return math.degrees(rx), math.degrees(ry), math.degrees(rz)
    return rx, ry, rz


@dataclass
class Superquadric:
    """One superquadric: 11 geometric parameters plus bookkeeping."""

    size: tuple[float, float, float] = (0.2, 0.2, 0.2)
    shape: tuple[float, float] = (0.5, 0.5)  # (e1, e2)
    rotation_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    name: str = "part"
    # SuperDec's per-primitive existence probability; we keep it so a proposal
    # can express uncertainty and so downstream code can prune.
    existence: float = 1.0
    # Which of Barr's four families this primitive belongs to, plus the one
    # extra parameter each non-ellipsoid family needs. Defaults keep an
    # ellipsoid-only caller, and every pre-existing saved run, working unchanged.
    kind: str = "ellipsoid"
    hole: float = 2.0
    waist: float = 0.5
    # What the part is made of and how -- solid, tube or shell; see
    # materials.py. No material keeps the old uniform density, which is what
    # every run before materials existed assumed.
    material: str | None = None
    form: str | None = None
    color: tuple[float, float, float] | None = None
    # Global deformations (Barr 1984) and the tube family; see the module
    # docstring. The defaults are the identity, so nothing earlier changes.
    taper: tuple[float, float] = (0.0, 0.0)
    bend_deg: float = 0.0
    bend_dir_deg: float = 0.0
    deform_axis: str = "z"
    spine: tuple | None = None  # tube only: four control points, own frame
    array: tuple | None = None  # radial array membership: (group, k, n, cx, cy)

    def __post_init__(self) -> None:
        if self.array is not None:
            g, k, n, cx, cy = self.array
            self.array = (str(g), int(k), int(n), float(cx), float(cy))
        self.size = tuple(float(np.clip(v, SIZE_MIN, SIZE_MAX)) for v in self.size)  # type: ignore[assignment]
        self.shape = tuple(float(np.clip(v, EPS_MIN, EPS_MAX)) for v in self.shape)  # type: ignore[assignment]
        self.rotation_deg = tuple(float(v) for v in self.rotation_deg)  # type: ignore[assignment]
        self.position = tuple(float(v) for v in self.position)  # type: ignore[assignment]
        self.existence = float(np.clip(self.existence, 0.0, 1.0))
        kind = str(self.kind).lower()
        # An unknown family should degrade to the one every consumer understands
        # rather than raising from inside a render deep in a refinement loop.
        self.kind = kind if kind in KINDS else "ellipsoid"
        self.hole = float(np.clip(self.hole, HOLE_MIN, HOLE_MAX))
        self.waist = float(np.clip(self.waist, WAIST_MIN, WAIST_MAX))
        self.material = canonical_material(self.material)
        self.form = canonical_form(self.form)
        self.color = parse_color(self.color)

        taper = tuple(self.taper) if isinstance(self.taper, (list, tuple)) else (self.taper, self.taper)
        self.taper = tuple(float(np.clip(v, -TAPER_MAX, TAPER_MAX)) for v in (taper + (0.0, 0.0))[:2])
        axis = str(self.deform_axis).lower()
        self.deform_axis = axis if axis in AXES else "z"
        bend, direction = float(self.bend_deg), float(self.bend_dir_deg)
        if bend < 0:  # a negative bend is the same arc toward the opposite side
            bend, direction = -bend, direction + 180.0
        if bend > 0 and self.kind != "tube":
            # Past this the arc's inner side folds through its own centre.
            a = AXES[self.deform_axis]
            thick = max(s for i, s in enumerate(self.size) if i != a)
            bend = min(bend, math.degrees(2.0 * self.size[a] / (1.05 * thick)))
        self.bend_deg = float(np.clip(bend, 0.0, BEND_MAX_DEG))
        self.bend_dir_deg = float(direction % 360.0)
        if self.kind == "tube":
            sz = self.size[2]
            pts = (np.asarray(self.spine, dtype=np.float64).reshape(-1, 3) if self.spine is not None
                   else np.array([[0.0, 0.0, -sz], [0.0, 0.0, -sz / 3], [0.0, 0.0, sz / 3], [0.0, 0.0, sz]]))
            if len(pts) < 2:
                pts = np.array([[0.0, 0.0, -sz], [0.0, 0.0, sz]])
            if len(pts) != 4:
                # Two points are a straight tube; more are resampled to a cubic.
                s = np.linspace(0, 1, len(pts))
                pts = np.stack([np.interp([0, 1 / 3, 2 / 3, 1], s, pts[:, i]) for i in range(3)], axis=1)
            self.spine = tuple(tuple(float(v) for v in row) for row in pts)
            half = 0.5 * float(np.linalg.norm(pts[3] - pts[0]))
            self.size = (self.size[0], self.size[1], float(np.clip(half, SIZE_MIN, SIZE_MAX)))
            self.taper = (self.taper[0], 0.0)
            self.bend_deg = 0.0
        else:
            self.spine = None

    @property
    def deformed(self) -> bool:
        return self.kind != "tube" and (self.taper != (0.0, 0.0) or self.bend_deg > 0.0)

    # -- deformations ------------------------------------------------------
    def _deform_axes(self) -> tuple[int, int, int]:
        """(deform axis, first other axis, second other axis), as indices."""
        a = AXES[self.deform_axis]
        i, j = (k for k in range(3) if k != a)
        return a, i, j

    def _deform(self, p: np.ndarray) -> np.ndarray:
        """Taper, then bend: undeformed local points to deformed local points."""
        if not self.deformed:
            return p
        a, i, j = self._deform_axes()
        L = self.size[a]
        u, v, w = p[..., i], p[..., j], p[..., a]
        u = u * (1.0 + self.taper[0] * w / L)
        v = v * (1.0 + self.taper[1] * w / L)
        if self.bend_deg > 0:
            k = math.radians(self.bend_deg) / (2.0 * L)
            c, s = math.cos(math.radians(self.bend_dir_deg)), math.sin(math.radians(self.bend_dir_deg))
            bu, bv = u * c + v * s, -u * s + v * c
            th = k * w
            # The axis becomes an arc about a centre 1/k away toward bend_dir;
            # both ends swing toward it.
            bu, w = 1.0 / k - (1.0 / k - bu) * np.cos(th), (1.0 / k - bu) * np.sin(th)
            u, v = bu * c - bv * s, bu * s + bv * c
        out = np.empty(np.broadcast(u, v, w).shape + (3,))
        out[..., i], out[..., j], out[..., a] = u, v, w
        return out

    def _undeform(self, q: np.ndarray) -> np.ndarray:
        """Exact inverse of :meth:`_deform`, for the inside-outside test."""
        if not self.deformed:
            return q
        a, i, j = self._deform_axes()
        L = self.size[a]
        u, v, w = q[..., i], q[..., j], q[..., a]
        if self.bend_deg > 0:
            k = math.radians(self.bend_deg) / (2.0 * L)
            c, s = math.cos(math.radians(self.bend_dir_deg)), math.sin(math.radians(self.bend_dir_deg))
            bu, bv = u * c + v * s, -u * s + v * c
            dx = 1.0 / k - bu
            th = np.arctan2(w, dx)
            bu, w = 1.0 / k - np.hypot(dx, w), th / k
            u, v = bu * c - bv * s, bu * s + bv * c
        with np.errstate(divide="ignore", invalid="ignore"):
            u = u / np.maximum(1.0 + self.taper[0] * w / L, 0.02)
            v = v / np.maximum(1.0 + self.taper[1] * w / L, 0.02)
        out = np.empty(np.broadcast(u, v, w).shape + (3,))
        out[..., i], out[..., j], out[..., a] = u, v, w
        return out

    # -- tubes -------------------------------------------------------------
    def _spine_at(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Bezier point and unit tangent at ``t`` in [0, 1], own frame."""
        P = np.asarray(self.spine, dtype=np.float64)
        t = np.asarray(t, dtype=np.float64)[..., None]
        B = (1 - t) ** 3 * P[0] + 3 * (1 - t) ** 2 * t * P[1] + 3 * (1 - t) * t ** 2 * P[2] + t ** 3 * P[3]
        dB = 3 * (1 - t) ** 2 * (P[1] - P[0]) + 6 * (1 - t) * t * (P[2] - P[1]) + 3 * t ** 2 * (P[3] - P[2])
        chord = P[3] - P[0]
        fallback = chord / max(float(np.linalg.norm(chord)), 1e-9)
        n = np.linalg.norm(dB, axis=-1, keepdims=True)
        T = np.where(n > 1e-9, dB / np.maximum(n, 1e-12), fallback)
        return B, T

    def _tube_frame(self, T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Profile axes at each tangent: the first is as close to up as the
        tangent allows (to +X for a near-vertical tube), the second across."""
        P = np.asarray(self.spine, dtype=np.float64)
        chord = P[3] - P[0]
        chord = chord / max(float(np.linalg.norm(chord)), 1e-9)
        ref = np.array([1.0, 0.0, 0.0]) if abs(chord[2]) > 0.9 else np.array([0.0, 0.0, 1.0])
        N = ref - (T @ ref)[..., None] * T
        n = np.linalg.norm(N, axis=-1, keepdims=True)
        alt = np.cross(T, np.array([0.0, 1.0, 0.0]))
        N = np.where(n > 1e-6, N / np.maximum(n, 1e-12), alt / np.maximum(np.linalg.norm(alt, axis=-1,
                                                                                       keepdims=True), 1e-12))
        return N, np.cross(T, N)

    def _tube_surface(self, eta: np.ndarray, omega: np.ndarray) -> np.ndarray:
        t = (np.asarray(eta, dtype=np.float64) + np.pi / 2) / np.pi
        B, T = self._spine_at(t)
        N, Bn = self._tube_frame(T)
        scale = 1.0 + self.taper[0] * (2.0 * t - 1.0)
        e = self.shape[1]
        px = self.size[0] * scale * _spow(np.cos(omega), e)
        py = self.size[1] * scale * _spow(np.sin(omega), e)
        return B + px[..., None] * N + py[..., None] * Bn

    def _tube_inside(self, local: np.ndarray) -> np.ndarray:
        """Superellipse test against the nearest cross-section; < 1 is inside."""
        ts = np.linspace(0.0, 1.0, 65)
        B, T = self._spine_at(ts)
        N, Bn = self._tube_frame(T)
        flat = local.reshape(-1, 3)
        out = np.empty(len(flat))
        e = self.shape[1]
        for lo in range(0, len(flat), 4096):
            chunk = flat[lo:lo + 4096]
            d2 = ((chunk[:, None, :] - B[None]) ** 2).sum(-1)
            k = d2.argmin(axis=1)
            d = chunk - B[k]
            scale = np.maximum(1.0 + self.taper[0] * (2.0 * ts[k] - 1.0), 1e-3)
            x = (d * N[k]).sum(-1) / (self.size[0] * scale)
            y = (d * Bn[k]).sum(-1) / (self.size[1] * scale)
            along = (d * T[k]).sum(-1)
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                f = np.abs(x) ** (2.0 / e) + np.abs(y) ** (2.0 / e)
            beyond = ((k == 0) & (along < -1e-9)) | ((k == len(ts) - 1) & (along > 1e-9))
            out[lo:lo + 4096] = np.where(beyond, np.inf, f)
        return out.reshape(local.shape[:-1])

    def as_rigid(self) -> "Superquadric":
        """The nearest plain superquadric: deformations dropped, a tube replaced
        by a straight box-ended cylinder along its chord. For runs that do not
        offer the extended vocabulary."""
        if self.kind == "tube":
            P = np.asarray(self.spine) @ self.R.T + self.t
            axis = P[3] - P[0]
            axis = axis / max(float(np.linalg.norm(axis)), 1e-9)
            z = np.array([0.0, 0.0, 1.0])
            v = np.cross(z, axis)
            s, c = float(np.linalg.norm(v)), float(z @ axis)
            if s < 1e-9:
                R = np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
            else:
                K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]) / s
                R = np.eye(3) + s * K + (1 - c) * (K @ K)
            return replace(self, kind="ellipsoid", spine=None, taper=(0.0, 0.0), shape=(0.1, self.shape[1]),
                           rotation_deg=matrix_to_euler(R), position=tuple((P[0] + P[3]) / 2))
        if self.deformed:
            return replace(self, taper=(0.0, 0.0), bend_deg=0.0, bend_dir_deg=0.0)
        return self

    # -- family-specific parameterisation ----------------------------------
    @property
    def eta_periodic(self) -> bool:
        """Whether the eta parameter wraps, which decides how :meth:`mesh` closes."""
        return self.kind == "toroid"

    def _eta_limit(self) -> float:
        """Half-range of eta. Bounded families use their natural range.

        The hyperboloids are infinite in Barr's form -- ``sec`` and ``tan`` both
        diverge at pi/2 -- so they are cut at the eta where the flare reaches
        ``1 / waist`` times the waist radius.
        """
        e1 = self.shape[0]
        if self.kind == "toroid":
            return np.pi
        if self.kind in ("hyperboloid1", "hyperboloid2"):
            return float(np.arccos(self.waist ** (1.0 / e1)))
        return np.pi / 2.0

    def _omega_limit(self) -> float:
        """Half-range of omega. Only the two-sheet hyperboloid is not periodic."""
        if self.kind == "hyperboloid2":
            e2 = self.shape[1]
            return float(np.arccos(self.waist ** (1.0 / e2)))
        return np.pi

    def _profile(self, eta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(radial, axial)`` profile factors at ``eta``, each normalised to +-1.

        Every family is scaled so the bounding box is exactly ``+-size``; that
        single invariant is what lets one prompt describe all four.
        """
        e1 = self.shape[0]
        if self.kind == "ellipsoid":
            return _spow(np.cos(eta), e1), _spow(np.sin(eta), e1)
        if self.kind == "toroid":
            # Barr's (alpha + cos^e1) ring, divided by its own maximum so the
            # outer radius lands on sx rather than on sx * (1 + alpha).
            a = self.hole
            return (a + _spow(np.cos(eta), e1)) / (1.0 + a), _spow(np.sin(eta), e1)
        # Both hyperboloids share the sec/tan profile; only omega differs.
        lim = self._eta_limit()
        radial = self.waist * _spow(_sec(eta), e1)
        axial = _spow(np.tan(eta), e1) / max(float(np.tan(lim)) ** e1, 1e-9)
        return radial, axial

    # -- conversions -------------------------------------------------------
    @property
    def R(self) -> np.ndarray:
        return euler_to_matrix(*self.rotation_deg)

    @property
    def t(self) -> np.ndarray:
        return np.asarray(self.position, dtype=np.float64)

    def to_dict(self) -> dict[str, Any]:
        if self.kind == "tube":
            # Written the way the model writes one: the spine in the object
            # frame, no pose of its own.
            spine = np.asarray(self.spine) @ self.R.T + self.t
            d: dict[str, Any] = {
                "name": self.name,
                "kind": "tube",
                "spine": [[round(float(v), 4) for v in row] for row in spine],
                "profile": [round(self.size[0], 4), round(self.size[1], 4)],
                "roundness": round(self.shape[1], 3),
            }
            if self.taper[0]:
                d["taper"] = [round(self.taper[0], 3)]
        else:
            d = {
                "name": self.name,
                "size": [round(v, 4) for v in self.size],
                "shape": [round(v, 3) for v in self.shape],
                "rotation_deg": [round(v, 1) for v in self.rotation_deg],
                "position": [round(v, 4) for v in self.position],
            }
            if self.taper != (0.0, 0.0):
                d["taper"] = [round(v, 3) for v in self.taper]
            if self.bend_deg > 0:
                d["bend_deg"] = round(self.bend_deg, 1)
                d["bend_dir_deg"] = round(self.bend_dir_deg, 1)
            if self.deformed and self.deform_axis != "z":
                d["deform_axis"] = self.deform_axis
        # Only non-default families are written out. An ellipsoid-only result
        # stays byte-identical to what earlier runs produced, and the model is
        # not shown a "kind" field on every part it did not ask to change.
        if self.kind not in ("ellipsoid", "tube"):
            d["kind"] = self.kind
            if self.kind == "toroid":
                d["hole"] = round(self.hole, 3)
            else:
                d["waist"] = round(self.waist, 3)
        # Same rule as "kind": absent fields stay absent, so a result without
        # materials serialises exactly as it did before they existed.
        if self.material is not None:
            d["material"] = self.material
        if self.form is not None:
            d["form"] = self.form
        if self.color is not None:
            d["color"] = color_hex(self.color)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Superquadric":
        # A model that emits four numbers for a size costs a whole run, and it
        # fails later in `volume` rather than here, so the traceback points at
        # the wrong place. Take the values the field is defined to have.
        def fixed(value, n: int, default: tuple) -> tuple:
            vals = tuple(value) if isinstance(value, (list, tuple)) else (value,)
            if len(vals) == n:
                return vals
            return (vals + default[len(vals):])[:n] if len(vals) < n else vals[:n]

        def number(key: str, default: float = 0.0) -> float:
            try:
                return float(d.get(key, default))
            except (TypeError, ValueError):
                return default

        common = dict(name=str(d.get("name", "part")), existence=float(d.get("existence", 1.0)),
                      material=d.get("material"), form=d.get("form"), color=d.get("color"))
        taper = d.get("taper", (0.0, 0.0))
        if str(d.get("kind", "")).lower() == "tube" and d.get("spine") is not None:
            spine = np.asarray(d["spine"], dtype=np.float64).reshape(-1, 3)
            centre = spine.mean(axis=0)
            profile = fixed(d.get("profile", d.get("size", (0.03, 0.03))), 2, (0.03, 0.03))
            taper = taper[0] if isinstance(taper, (list, tuple)) and taper else taper
            return cls(size=(float(profile[0]), float(profile[1]), 0.1),
                       shape=(0.5, number("roundness", 1.0)), position=tuple(centre),
                       kind="tube", spine=tuple(map(tuple, spine - centre)),
                       taper=(float(taper or 0.0), 0.0), **common)

        return cls(
            size=fixed(d["size"], 3, (0.1, 0.1, 0.1)),
            shape=fixed(d.get("shape", (0.5, 0.5)), 2, (0.5, 0.5)),
            rotation_deg=fixed(d.get("rotation_deg", (0.0, 0.0, 0.0)), 3, (0.0, 0.0, 0.0)),
            position=fixed(d.get("position", (0.0, 0.0, 0.0)), 3, (0.0, 0.0, 0.0)),
            kind=str(d.get("kind", "ellipsoid")),
            hole=float(d.get("hole", 2.0)),
            waist=float(d.get("waist", 0.5)),
            taper=taper if isinstance(taper, (list, tuple)) else (float(taper), float(taper)),
            bend_deg=number("bend_deg"),
            bend_dir_deg=number("bend_dir_deg"),
            deform_axis=str(d.get("deform_axis", "z")),
            **common,
        )

    # -- geometry ----------------------------------------------------------
    def surface_grid(self, n_eta: int = 24, n_omega: int = 48) -> tuple[np.ndarray, np.ndarray]:
        """Sample the surface on an (eta, omega) grid.

        Returns ``(points, normals)`` in world space, both ``(n_eta, n_omega, 3)``.
        The angular parameterisation clusters points near the corners of boxy
        shapes, which is fine for rendering; use :meth:`sample_surface` when an
        area-uniform sample matters.
        """
        eta, omega = self._eta_omega(n_eta, n_omega)
        H, W = np.meshgrid(eta, omega, indexing="ij")
        pts = self._surface_at(H, W)[0]
        nrm = self._normals_at(H, W)

        R = self.R
        pts = pts @ R.T + self.t
        nrm = nrm @ R.T
        return pts, nrm

    def _eta_omega(self, n_eta: int, n_omega: int) -> tuple[np.ndarray, np.ndarray]:
        """The parameter samples of :meth:`surface_grid`.

        A deformed part gets extra rows and columns spaced evenly along its
        deform axis. Flat-ended exponents put nearly every sample at the ends,
        which is harmless until the part bends -- then the sides become chords
        across the arc and the mesh shows no bend at all.
        """
        eta_lim, om_lim = self._eta_limit(), self._omega_limit()
        # A periodic parameter must not repeat its first sample as its last, and
        # a truncated one must actually reach its rim; hence the endpoint split.
        eta = (
            np.linspace(-eta_lim, eta_lim, n_eta, endpoint=not self.eta_periodic)
            if self.eta_periodic
            else np.linspace(-eta_lim, eta_lim, n_eta)
        )
        if self.kind == "hyperboloid2":
            # Two disjoint sheets, sampled as two omega bands in one grid; the
            # seam between them is left unstitched by :meth:`mesh`.
            half = max(n_omega // 2, 2)
            omega = np.concatenate(
                [
                    np.linspace(-om_lim, om_lim, half),
                    np.linspace(np.pi - om_lim, np.pi + om_lim, half),
                ]
            )
        else:
            omega = np.linspace(-om_lim, om_lim, n_omega, endpoint=False)
        if not self.deformed or self.kind in ("toroid", "hyperboloid2"):
            return eta, omega
        e1, e2 = self.shape
        a = AXES[self.deform_axis]
        m = max(n_eta, 16)
        if a == 2:
            # z = sz * spow(sin eta, e1): invert at evenly spaced heights.
            s = np.linspace(-1.0, 1.0, m)
            extra = np.arcsin(np.clip(np.sign(s) * np.abs(s) ** (1.0 / e1), -1.0, 1.0))
            eta = np.unique(np.clip(np.concatenate([eta, extra]), -eta_lim, eta_lim))
            return eta, omega
        # x and y run with spow(cos eta, e1) times the section, so refine both.
        lv = np.linspace(0.0, 1.0, m // 2 + 1)
        de = np.arccos(np.clip(lv ** (1.0 / e1), 0.0, 1.0))
        eta = np.unique(np.clip(np.concatenate([eta, de, -de]), -eta_lim, eta_lim))
        if a == 0:
            ang = np.arccos(np.clip(lv ** (1.0 / e2), 0.0, 1.0))
        else:
            ang = np.arcsin(np.clip(lv ** (1.0 / e2), 0.0, 1.0))
        extra = np.concatenate([ang, -ang, np.pi - ang, ang - np.pi])
        omega = np.mod(np.concatenate([omega, extra]) + np.pi, 2 * np.pi) - np.pi
        omega = np.unique(np.round(omega, 9))
        return eta, omega[np.concatenate([[True], np.diff(omega) > 1e-6])]

    def _cross_section(self, omega: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(cx, cy)`` unit cross-section at ``omega``, normalised to +-1."""
        e2 = self.shape[1]
        if self.kind == "hyperboloid2":
            # Barr's second hyperboloid opens along omega too, so the section is
            # (sec, tan) rather than (cos, sin) and needs the same rim scaling.
            lim = self._omega_limit()
            cx = self.waist * _spow(_sec(omega), e2)
            cy = _spow(np.tan(omega), e2) / max(float(np.tan(lim)) ** e2, 1e-9)
            return cx, cy
        return _spow(np.cos(omega), e2), _spow(np.sin(omega), e2)

    def _normals_at(self, eta: np.ndarray, omega: np.ndarray) -> np.ndarray:
        """Outward unit normals on the parametric grid.

        The ellipsoid and the toroid share an analytic normal -- sweeping the
        profile around the axis does not change which way it faces, so ``hole``
        drops out. The hyperboloids fall back to a tangent cross product, whose
        sign is fixed by pushing the point outward along the radial direction.
        """
        e1, e2 = self.shape
        sx, sy, sz = self.size
        if self.kind == "tube" or self.deformed:
            # Tangent cross product, turned outward: away from the spine for a
            # tube, and for a deformed part along where the undeformed outward
            # direction is carried by the deformation.
            h = 1e-4
            p = self._surface_at(eta, omega)[0]
            nrm = np.cross(self._surface_at(eta + h, omega)[0] - p, self._surface_at(eta, omega + h)[0] - p)
            if self.kind == "tube":
                out = p - self._spine_at((np.asarray(eta) + np.pi / 2) / np.pi)[0]
            else:
                p0 = self._undeformed_at(eta, omega)
                n0 = replace(self, taper=(0.0, 0.0), bend_deg=0.0)._normals_at(eta, omega)
                out = self._deform(p0 + 1e-3 * n0) - p
            flip = np.sum(nrm * out, axis=-1, keepdims=True) < 0
            nrm = np.where(flip, -nrm, nrm)
            norm = np.linalg.norm(nrm, axis=-1, keepdims=True)
            return np.divide(nrm, norm, out=np.zeros_like(nrm), where=norm > 1e-12)
        if self.kind in ("ellipsoid", "toroid"):
            ce, se = np.cos(eta), np.sin(eta)
            co, so = np.cos(omega), np.sin(omega)
            with np.errstate(divide="ignore", invalid="ignore"):
                nrm = np.stack(
                    [
                        _spow(ce, 2 - e1) * _spow(co, 2 - e2) / sx,
                        _spow(ce, 2 - e1) * _spow(so, 2 - e2) / sy,
                        _spow(se, 2 - e1) * np.ones_like(co) / sz,
                    ],
                    axis=-1,
                )
        else:
            h = 1e-4
            p = self._surface_at(eta, omega)[0]
            du = self._surface_at(eta + h, omega)[0] - p
            dv = self._surface_at(eta, omega + h)[0] - p
            nrm = np.cross(du, dv)
            radial = np.stack([p[..., 0], p[..., 1], np.zeros_like(p[..., 2])], axis=-1)
            flip = np.sum(nrm * radial, axis=-1, keepdims=True) < 0
            nrm = np.where(flip, -nrm, nrm)
        norm = np.linalg.norm(nrm, axis=-1, keepdims=True)
        return np.divide(nrm, norm, out=np.zeros_like(nrm), where=norm > 1e-12)

    def sample_surface(self, n: int = 2048, rng: np.random.Generator | None = None) -> np.ndarray:
        """Approximately area-uniform surface samples, in world space.

        Rejection-samples the angular parameterisation against the local area
        element, which is the practical stand-in for the Pilu & Fisher scheme
        SuperDec uses when computing its Chamfer terms.
        """
        rng = rng or np.random.default_rng(0)
        if self.kind == "tube" or self.deformed:
            # The angular proposal below is tuned to the plain families; sample
            # the mesh by triangle area instead.
            v, f = self.mesh(24, 48)
            a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
            area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
            idx = rng.choice(len(f), size=n, p=area / area.sum())
            su, r2 = np.sqrt(rng.random(n))[:, None], rng.random(n)[:, None]
            return (1 - su) * a[idx] + su * (1 - r2) * b[idx] + su * r2 * c[idx]
        out: list[np.ndarray] = []
        target = n
        while target > 0:
            batch = max(target * 4, 1024)
            eta = np.arcsin(rng.uniform(-1, 1, batch))
            omega = rng.uniform(-np.pi, np.pi, batch)
            pts, _ = self._surface_at(eta, omega)
            # Weight by the surface area element approximated from finite steps.
            d_eta = self._surface_at(eta + 1e-3, omega)[0] - pts
            d_om = self._surface_at(eta, omega + 1e-3)[0] - pts
            area = np.linalg.norm(np.cross(d_eta, d_om), axis=-1)
            if area.max() <= 0:
                out.append(pts[:target])
                break
            keep = rng.uniform(0, area.max(), batch) < area
            sel = pts[keep][:target]
            out.append(sel)
            target -= len(sel)
        pts = np.concatenate(out, axis=0)[:n]
        return pts @ self.R.T + self.t

    def _surface_at(self, eta: np.ndarray, omega: np.ndarray) -> tuple[np.ndarray, None]:
        """Local-frame surface point, shared by all four families.

        Every family reduces to a radial profile swept by a cross-section, so
        the only thing that changes between them is ``_profile`` and
        ``_cross_section``.
        """
        if self.kind == "tube":
            return self._tube_surface(eta, omega), None
        return self._deform(self._undeformed_at(eta, omega)), None

    def _undeformed_at(self, eta: np.ndarray, omega: np.ndarray) -> np.ndarray:
        sx, sy, sz = self.size
        radial, axial = self._profile(eta)
        cx, cy = self._cross_section(omega)
        return np.stack([sx * radial * cx, sy * radial * cy, sz * axial * np.ones_like(cx)], axis=-1)

    def deform_coordinate(self, n_eta: int, n_omega: int) -> np.ndarray:
        """Per grid point of :meth:`surface_grid`, how far along the part it
        lies: the undeformed deform-axis coordinate, or t along a tube."""
        H, W = np.meshgrid(*self._eta_omega(n_eta, n_omega), indexing="ij")
        if self.kind == "tube":
            return (H + np.pi / 2) / np.pi
        return self._undeformed_at(H, W)[..., AXES[self.deform_axis]]

    def inside_outside(self, pts: np.ndarray) -> np.ndarray:
        """Barr's inside-outside function at world-space points; < 1 is inside.

        Each family has its own form. They are written so that substituting the
        family's own parameterisation gives exactly 1, which is what the tests
        check.
        """
        local = (np.asarray(pts, dtype=np.float64) - self.t) @ self.R
        if self.kind == "tube":
            return np.nan_to_num(self._tube_inside(local), nan=np.inf, posinf=np.inf)
        local = self._undeform(local)
        e1, e2 = self.shape
        sx, sy, sz = self.size
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            if self.kind == "toroid":
                # Undo the (1 + hole) bounding-box normalisation, then Barr's
                # ring form: the radial term is measured from the ring axis.
                a = self.hole
                u = np.abs(local[..., 0] * (1.0 + a) / sx) ** (2.0 / e2)
                v = np.abs(local[..., 1] * (1.0 + a) / sy) ** (2.0 / e2)
                ring = np.abs((u + v) ** (e2 / 2.0) - a)
                f = ring ** (2.0 / e1) + np.abs(local[..., 2] / sz) ** (2.0 / e1)
            elif self.kind == "hyperboloid1":
                t = max(float(np.tan(self._eta_limit())) ** e1, 1e-9)
                u = np.abs(local[..., 0] / (sx * self.waist)) ** (2.0 / e2)
                v = np.abs(local[..., 1] / (sy * self.waist)) ** (2.0 / e2)
                f = (u + v) ** (e2 / e1) - np.abs(local[..., 2] * t / sz) ** (2.0 / e1)
            elif self.kind == "hyperboloid2":
                t = max(float(np.tan(self._eta_limit())) ** e1, 1e-9)
                to = max(float(np.tan(self._omega_limit())) ** e2, 1e-9)
                # x carries the waist normalisation twice, once from the eta
                # profile and once from the omega section; y carries it once.
                u = np.abs(local[..., 0] / (sx * self.waist * self.waist)) ** (2.0 / e2)
                v = np.abs(local[..., 1] * to / (sy * self.waist)) ** (2.0 / e2)
                f = np.abs(u - v) ** (e2 / e1) - np.abs(local[..., 2] * t / sz) ** (2.0 / e1)
                # Barr's f < 1 region for two sheets is the gap *between* them,
                # which is not the solid that gets meshed. Flip it so that the
                # convention every caller relies on -- below 1 means inside the
                # thing you can see -- still holds.
                f = np.where(np.isfinite(f), 2.0 - f, np.inf)
            else:
                a = np.abs(local[..., 0] / sx) ** (2.0 / e2)
                b = np.abs(local[..., 1] / sy) ** (2.0 / e2)
                c = np.abs(local[..., 2] / sz) ** (2.0 / e1)
                f = (a + b) ** (e2 / e1) + c
            if self.kind in ("hyperboloid1", "hyperboloid2"):
                # The mesh is truncated but the implicit surface is not, so
                # without this an hourglass would count as occupying the whole
                # column of space above and below itself in the overlap penalty.
                f = np.where(np.abs(local[..., 2]) > sz, np.inf, f)
        return np.nan_to_num(f, nan=np.inf, posinf=np.inf)

    def radial_distance(self, pts: np.ndarray) -> np.ndarray:
        """Eq. 2: radial distance from world-space points to the surface."""
        local = (np.asarray(pts, dtype=np.float64) - self.t) @ self.R
        f = self.inside_outside(pts)
        r = np.linalg.norm(local, axis=-1)
        e1 = self.shape[0]
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            scale = np.abs(1.0 - f ** (-e1 / 2.0))
        return np.nan_to_num(r * scale, nan=0.0, posinf=0.0)

    def mirror_y(self, name: str | None = None) -> "Superquadric":
        """Reflect this primitive across the XZ plane.

        Conjugating the rotation by ``diag(1, -1, 1)`` negates the X and Z Euler
        angles and leaves Y alone. Negating the position alone -- the intuitive
        move -- turns a wing swept aft into one swept forward.
        """
        rx, ry, rz = self.rotation_deg
        x, y, z = self.position
        if name is None:
            name = self.name
            for a, b in (("left", "right"), ("right", "left"), ("_l", "_r"), ("_r", "_l")):
                if a in name:
                    name = name.replace(a, b)
                    break
        extra: dict[str, Any] = {}
        if self.kind == "tube":
            # The frame is conjugated by diag(1, -1, 1), so the spine's own y flips too.
            extra["spine"] = tuple((px, -py, pz) for px, py, pz in self.spine)
        elif self.deformed:
            a, i, j = self._deform_axes()
            if a == 1:
                # Mirroring along the deform axis reverses which end is wider;
                # the arc is symmetric in that axis and keeps its side.
                extra["taper"] = (-self.taper[0], -self.taper[1])
            else:
                d = [math.cos(math.radians(self.bend_dir_deg)), math.sin(math.radians(self.bend_dir_deg))]
                d[0 if i == 1 else 1] *= -1.0
                extra["bend_dir_deg"] = math.degrees(math.atan2(d[1], d[0]))
        if self.array is not None:
            # The mirrored ring is the same set of copies, each one now at minus its angle.
            g, k, n, cx, cy = self.array
            extra["array"] = (g, k, n, cx, -cy)
        return replace(self, rotation_deg=(-rx, ry, -rz), position=(x, -y, z), name=name, **extra)

    def transformed(
        self, scale: float = 1.0, yaw_deg: float = 0.0, translation=(0.0, 0.0, 0.0)
    ) -> "Superquadric":
        """Place this primitive into a world frame.

        Uniform scale, then a yaw about the world Z axis, then a translation.
        The scale must be uniform: stretching a rotated superquadric along a
        world axis does not produce another superquadric, so anisotropy has to
        come from the primitive's own semi-axes.
        """
        yaw = euler_to_matrix(0.0, 0.0, yaw_deg)
        R = yaw @ self.R
        pos = yaw @ (self.t * scale) + np.asarray(translation, dtype=np.float64)
        array = self.array
        if array is not None:
            g, k, n, cx, cy = array
            c = yaw @ (np.array([cx, cy, 0.0]) * scale) + np.asarray(translation, dtype=np.float64)
            array = (g, k, n, float(c[0]), float(c[1]))
        return replace(
            self,
            size=tuple(np.asarray(self.size) * scale),
            rotation_deg=matrix_to_euler(R),
            position=tuple(pos),
            spine=scaled_spine(self, scale),
            array=array,
        )

    def turned(self, degrees: float, centre_xy) -> "Superquadric":
        """This primitive turned about the vertical axis through ``centre_xy``."""
        c = np.array([float(centre_xy[0]), float(centre_xy[1]), 0.0])
        yaw = euler_to_matrix(0.0, 0.0, degrees)
        return replace(self.transformed(1.0, degrees, c - yaw @ c), array=self.array)

    def volume(self) -> float:
        """Volume enclosed by the surface, used for the overlap penalty.

        Barr's closed form exists for the superellipsoid. The other three have
        no equally tidy expression once truncation and the bounding-box
        normalisation are folded in, so they are integrated on a deterministic
        grid instead -- accurate to well under a percent, and the overlap
        penalty only ever compares volumes to each other.
        """
        e1, e2 = self.shape
        sx, sy, sz = self.size
        if self.kind == "ellipsoid" and not self.deformed:

            def beta(a: float, b: float) -> float:
                return math.exp(math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b))

            return 2.0 * sx * sy * sz * e1 * e2 * beta(e1 / 2 + 1, e1) * beta(e2 / 2, e2 / 2)

        if self.kind == "tube" or self.deformed:
            # The part no longer fits +-size, so integrate over its own mesh bounds.
            v, _ = self.mesh(16, 24)
            local = (v - self.t) @ self.R
            lo, hi = local.min(axis=0), local.max(axis=0)
            # A coarse mesh cuts the corners of a boxy part; do not let the
            # integration box cut them too.
            pad = 0.05 * (hi - lo)
            lo, hi = lo - pad, hi + pad
            n = 44
            ax = [a + (np.arange(n) + 0.5) * (b - a) / n for a, b in zip(lo, hi)]  # cell centres
            grid = np.stack(np.meshgrid(*ax, indexing="ij"), axis=-1).reshape(-1, 3)
            inside = self.inside_outside(grid @ self.R.T + self.t) < 1.0
            return float(inside.mean()) * float(np.prod(np.maximum(hi - lo, 1e-9)))

        n = 48
        ax = [np.linspace(-s, s, n) for s in (sx, sy, sz)]
        grid = np.stack(np.meshgrid(*ax, indexing="ij"), axis=-1).reshape(-1, 3)
        inside = self.inside_outside(grid @ self.R.T + self.t) < 1.0
        return float(inside.mean()) * 8.0 * sx * sy * sz

    def mesh(self, n_eta: int = 24, n_omega: int = 48) -> tuple[np.ndarray, np.ndarray]:
        """Triangulated surface: ``(vertices (V,3), faces (F,3) int)``.

        Three family-dependent details decide the connectivity. A toroid's eta
        wraps, so it gets one extra row of quads closing the ring. A two-sheet
        hyperboloid holds two disjoint sheets in one grid, so the seam between
        them must be left unstitched or the two caps get joined by a spurious
        wall. And the truncated families are open at their rims, so they are
        capped -- an uncapped hourglass reads as a hole when viewed end-on, and
        the silhouette score would believe it.
        """
        pts, _ = self.surface_grid(n_eta, n_omega)
        H, W = pts.shape[:2]
        verts = pts.reshape(-1, 3)

        rows = np.arange(H if self.eta_periodic else H - 1)
        if self.kind == "hyperboloid2":
            half = W // 2
            cols = np.array([j for j in range(W) if j != half - 1 and j != W - 1])
        else:
            cols = np.arange(W)

        i = rows[:, None]
        j = cols[None, :]
        a = (i % H) * W + j
        b = (i % H) * W + (j + 1) % W
        c = ((i + 1) % H) * W + (j + 1) % W
        d = ((i + 1) % H) * W + j
        faces = [
            np.stack([a, b, c], axis=-1).reshape(-1, 3),
            np.stack([a, c, d], axis=-1).reshape(-1, 3),
        ]

        if self.kind in ("hyperboloid1", "hyperboloid2", "tube"):
            loops: list[np.ndarray] = []
            if self.kind in ("hyperboloid1", "tube"):
                # Omega closes on itself, so each rim is already a cycle.
                loops = [np.arange(W), (H - 1) * W + np.arange(W)]
            else:
                # Each sheet is an open rectangular patch, so its boundary is
                # the perimeter rather than a rim: across the bottom, up the
                # right edge, back along the top, down the left edge.
                rows_i = np.arange(H)
                for c0, c1 in ((0, W // 2 - 1), (W // 2, W - 1)):
                    span = np.arange(c0, c1 + 1)
                    loops.append(
                        np.concatenate(
                            [
                                span,
                                rows_i[1:] * W + c1,
                                (H - 1) * W + span[::-1][1:],
                                rows_i[::-1][1:-1] * W + c0,
                            ]
                        )
                    )
            for loop in loops:
                hub = len(verts)
                verts = np.concatenate([verts, verts[loop].mean(axis=0)[None, :]])
                nxt = np.roll(loop, -1)
                faces.append(np.stack([loop, nxt, np.full(len(loop), hub)], axis=-1))

        return verts, np.concatenate(faces, axis=0).astype(np.int64)


@dataclass
class PrimitiveSet:
    """A decomposition: the primitives plus the metadata the agent produced."""

    primitives: list[Superquadric] = field(default_factory=list)
    category: str = "object"
    notes: str = ""

    def __len__(self) -> int:
        return len(self.primitives)

    def __iter__(self):
        return iter(self.primitives)

    # -- serialisation -----------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "notes": self.notes,
            "primitives": self.written(),
        }

    def written(self) -> list[dict[str, Any]]:
        """The parts as the model writes them: a complete ring as its first copy
        plus ``repeat``; a ring that lost a copy, copy by copy."""
        rings: dict[str, list[Superquadric]] = {}
        for p in self.primitives:
            if p.array is not None:
                rings.setdefault(p.array[0], []).append(p)
        whole = {g for g, ps in rings.items()
                 if sorted(q.array[1] for q in ps) == list(range(ps[0].array[2]))
                 and len({q.array[2] for q in ps}) == 1}
        out = []
        for p in self.primitives:
            if p.array is None or p.array[0] not in whole:
                out.append(p.to_dict())
            elif p.array[1] == 0:
                _, _, n, cx, cy = p.array
                out.append({**p.to_dict(), "repeat": {"count": n, "center": [round(cx, 4), round(cy, 4)]}})
        return out

    @property
    def n_written(self) -> int:
        """Parts as written, a ring counting once: what the budget and the count penalty see."""
        return len(self.written())

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PrimitiveSet":
        prims: list[Superquadric] = []
        for i, entry in enumerate(d.get("primitives", [])):
            p = Superquadric.from_dict(entry)
            ring = _repeat_spec(entry.get("repeat")) if isinstance(entry, dict) else None
            if ring is None:
                prims.append(p)
                continue
            n, (cx, cy) = ring
            group = f"{p.name}|{i}"
            first = replace(p, array=(group, 0, n, cx, cy))
            prims.append(first)
            prims += [replace(first.turned(360.0 * k / n, (cx, cy)), name=f"{p.name}#{k + 1}",
                              array=(group, k, n, cx, cy)) for k in range(1, n)]
        return cls(primitives=prims, category=str(d.get("category", "object")),
                   notes=str(d.get("notes", "")))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "PrimitiveSet":
        return cls.from_dict(json.loads(Path(path).read_text()))

    # -- geometry ----------------------------------------------------------
    def mesh(self, n_eta: int = 20, n_omega: int = 40) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Concatenated mesh plus a per-face primitive index for colouring."""
        vs, fs, ids = [], [], []
        offset = 0
        for k, p in enumerate(self.primitives):
            v, f = p.mesh(n_eta, n_omega)
            vs.append(v)
            fs.append(f + offset)
            ids.append(np.full(len(f), k, dtype=np.int64))
            offset += len(v)
        if not vs:
            return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.int64)
        return np.concatenate(vs), np.concatenate(fs), np.concatenate(ids)

    def sample_surface(self, n_per_primitive: int = 512, seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        if not self.primitives:
            return np.zeros((0, 3))
        return np.concatenate([p.sample_surface(n_per_primitive, rng) for p in self.primitives])

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        if not self.primitives:
            return np.zeros(3), np.zeros(3)
        v, _, _ = self.mesh(8, 16)
        return v.min(axis=0), v.max(axis=0)

    def export_obj(self, path: str | Path, n_eta: int = 24, n_omega: int = 48) -> None:
        """Write a Wavefront OBJ with one named group per primitive.

        When any part has a material or colour, a matching ``.mtl`` is written
        beside it so the result opens coloured in Blender or any DCC tool.
        """
        from .materials import lookup

        path = Path(path)
        dressed = any(p.material or p.color for p in self.primitives)
        lines: list[str] = ["# physdec superquadric decomposition"]
        mtl: list[str] = ["# physdec materials"]
        if dressed:
            lines.append(f"mtllib {path.with_suffix('.mtl').name}")
        offset = 1
        for k, p in enumerate(self.primitives):
            v, f = p.mesh(n_eta, n_omega)
            lines.append(f"g {k:02d}_{p.name.replace(' ', '_')}")
            if dressed:
                m = lookup(p.material)
                name = f"m{k:02d}_{p.material or 'none'}"
                rgb = p.color or (m.color if m else (0.8, 0.8, 0.8))
                spec = m.specular if m else 0.2
                form = resolved_form(p.material, p.form)
                lines.append(f"usemtl {name}")
                mtl += [f"newmtl {name}",
                        "Kd " + " ".join(f"{c:.4f}" for c in rgb),
                        "Ks " + " ".join(f"{min(spec, 1.0) * 0.5:.4f}" for _ in range(3)),
                        f"Ns {m.shininess if m else 20:.1f}",
                        f"# material {p.material or 'unspecified'}"
                        + (f" {form.name}" if form else ""),
                        ""]
            lines.extend(f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in v)
            lines.extend(f"f {a + offset} {b + offset} {c + offset}" for a, b, c in f)
            offset += len(v)
        path.write_text("\n".join(lines) + "\n")
        if dressed:
            path.with_suffix(".mtl").write_text("\n".join(mtl) + "\n")


def _repeat_spec(value) -> tuple[int, tuple[float, float]] | None:
    """``(count, (cx, cy))`` from a part's "repeat", or None when it asks for no ring."""
    if value is None or value is False:
        return None
    spec = value if isinstance(value, dict) else {"count": value}
    try:
        n = int(round(float(spec.get("count", 0))))
        c = spec.get("center", spec.get("centre", (0.0, 0.0))) or (0.0, 0.0)
        cx, cy = float(c[0]), float(c[1])
    except (TypeError, ValueError, IndexError):
        return None
    return (min(n, REPEAT_MAX), (cx, cy)) if n >= 2 else None


def overlap_ratio(ps: PrimitiveSet, n_samples: int = 4000, seed: int = 0) -> float:
    """Fraction of sampled interior volume covered by more than one primitive.

    Cheap Monte-Carlo proxy used to discourage the agent from stacking
    redundant primitives on the same piece of geometry.
    """
    if len(ps) < 2:
        return 0.0
    lo, hi = ps.bounds()
    rng = np.random.default_rng(seed)
    pts = rng.uniform(lo, hi, size=(n_samples, 3))
    counts = np.zeros(n_samples, dtype=np.int32)
    for p in ps.primitives:
        counts += (p.inside_outside(pts) <= 1.0).astype(np.int32)
    inside = counts > 0
    if not inside.any():
        return 0.0
    return float((counts[inside] > 1).mean())


def _mirror_mismatch(a: Superquadric, b: Superquadric) -> float:
    """Distance between primitive ``b`` and the mirror image of ``a``.

    Includes orientation, not just placement: a swept wing whose twin was
    produced by negating y alone sits in exactly the right spot while pointing
    the wrong way, and a position-only comparison would score that as perfect.
    """
    m = a.mirror_y()
    pos = float(np.linalg.norm(np.array(b.position) - np.array(m.position)))
    size = float(np.linalg.norm(np.array(b.size) - np.array(m.size)))
    # Frobenius distance between rotations, scaled by the primitive's radius so
    # it is commensurate with the positional terms.
    rot = float(np.linalg.norm(b.R - m.R)) * float(np.mean(m.size))
    return pos + size + rot


def symmetry_error(ps: PrimitiveSet, tol: float = 0.02) -> float:
    """How far the decomposition is from bilateral symmetry about the XZ plane.

    Every off-midplane primitive is mirrored and matched to its best
    counterpart; the result is the mean residual. Zero means each such part has
    a proper mirror twin. Reported to the model because a broken mirror pair is
    easy to fix once named and hard to spot in a render.
    """
    if len(ps) < 2:
        return 0.0
    errs = []
    for i, p in enumerate(ps.primitives):
        if abs(p.position[1]) < tol:  # on the midplane; needs no twin
            continue
        if p.array is not None:  # a ring's copies need not pair across one plane
            continue
        errs.append(min(_mirror_mismatch(p, q) for j, q in enumerate(ps.primitives) if j != i))
    return float(np.mean(errs)) if errs else 0.0


def enforce_symmetry(ps: PrimitiveSet, tol: float = 0.06) -> PrimitiveSet:
    """Snap near-mirror pairs into exact mirrors, averaging the two.

    A cheap stand-in for the Levenberg-Marquardt polish SuperDec runs after its
    network: it removes the residual asymmetry a language model leaves behind
    without changing the structure of the decomposition.
    """
    prims = list(ps.primitives)
    used: set[int] = set()
    out: list[Superquadric] = []
    for i, p in enumerate(prims):
        if i in used:
            continue
        if abs(p.position[1]) < tol / 2 or p.kind == "tube" or p.deformed or p.array is not None:
            # Averaging two tubes or two bent parts would average their poses
            # but not their spines or bends, and moving one copy of a ring breaks
            # the ring; leave those as the model wrote them.
            out.append(p)
            used.add(i)
            continue
        best, best_d = None, tol
        for j, q in enumerate(prims):
            if j == i or j in used or q.kind != p.kind or q.deformed or q.array is not None:
                continue
            d = _mirror_mismatch(p, q)
            if d < best_d:
                best, best_d = j, d
        if best is None:
            out.append(p)
            used.add(i)
            continue
        q = prims[best]
        avg = replace(
            p,
            size=tuple((np.array(p.size) + np.array(q.size)) / 2),
            shape=tuple((np.array(p.shape) + np.array(q.shape)) / 2),
            rotation_deg=tuple(
                (np.array(p.rotation_deg) + np.array(q.mirror_y().rotation_deg)) / 2
            ),
            position=tuple(
                (np.array(p.position) + np.array(q.mirror_y().position)) / 2
            ),
            name=p.name,
        )
        out.extend([avg, avg.mirror_y(q.name)])
        used.update({i, best})
    return replace(ps, primitives=out)


def recenter_and_scale(ps: PrimitiveSet, radius: float = 0.5) -> PrimitiveSet:
    """Centre the bounding box on the origin and fit it to the given sphere.

    Language models are reliable about relative proportions and unreliable
    about absolute scale, so normalising here removes a whole error mode
    instead of asking the model to get it right.
    """
    if not ps.primitives:
        return ps
    verts, _, _ = ps.mesh(10, 20)
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    centre = (lo + hi) / 2.0
    reach = float(np.linalg.norm(verts - centre, axis=1).max())
    if reach <= 1e-9:
        return ps
    k = radius / reach
    return replace(
        ps,
        # dataclasses.replace rather than a fresh Superquadric: listing the
        # fields by hand here is what quietly turned every proposed toroid back
        # into an ellipsoid, since this runs on every proposal.
        primitives=[
            replace(
                p,
                size=tuple(np.array(p.size) * k),
                position=tuple((np.array(p.position) - centre) * k),
                spine=scaled_spine(p, k),
                array=None if p.array is None else (
                    *p.array[:3], (p.array[3] - centre[0]) * k, (p.array[4] - centre[1]) * k),
            )
            for p in ps.primitives
        ],
    )


def chamfer_l2(a: np.ndarray, b: np.ndarray, chunk: int = 2048) -> float:
    """Symmetric L2 Chamfer distance, the accuracy metric SuperDec reports."""
    if len(a) == 0 or len(b) == 0:
        return float("inf")

    def one_way(src: np.ndarray, dst: np.ndarray) -> float:
        total = 0.0
        for i in range(0, len(src), chunk):
            d = np.linalg.norm(src[i : i + chunk, None, :] - dst[None, :, :], axis=-1)
            total += float((d.min(axis=1) ** 2).sum())
        return total / len(src)

    return one_way(a, b) + one_way(b, a)


def normalize_points(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Centre and rescale into a sphere of radius 0.5, as SuperDec does."""
    pts = np.asarray(pts, dtype=np.float64)
    translation = pts.mean(axis=0)
    centred = pts - translation
    scale = float(np.linalg.norm(centred, axis=1).max()) * 2.0
    if scale <= 0:
        scale = 1.0
    return centred / scale, translation, scale


def default_palette(n: int) -> np.ndarray:
    """Distinct per-primitive colours (golden-angle hue sweep)."""
    import colorsys

    hues = [(i * 0.61803398875) % 1.0 for i in range(max(n, 1))]
    return np.array(
        [colorsys.hsv_to_rgb(h, 0.62, 0.95) for h in hues], dtype=np.float64
    )


def from_json_payload(payload: dict[str, Any] | Sequence[dict[str, Any]]) -> PrimitiveSet:
    """Tolerant loader for model output that may be a bare list of primitives."""
    if isinstance(payload, dict):
        return PrimitiveSet.from_dict(payload)
    return PrimitiveSet(primitives=[Superquadric.from_dict(p) for p in payload])


def merge_duplicates(ps: PrimitiveSet, iou_threshold: float = 0.85) -> PrimitiveSet:
    """Drop primitives almost entirely contained in an earlier, larger one."""
    if len(ps) < 2:
        return ps
    order = sorted(range(len(ps)), key=lambda i: -ps.primitives[i].volume())
    kept: list[int] = []
    rng = np.random.default_rng(0)
    for idx in order:
        p = ps.primitives[idx]
        if p.array is not None:  # dropping one copy would break the ring
            kept.append(idx)
            continue
        pts = p.sample_surface(400, rng)
        redundant = False
        for k in kept:
            inside = ps.primitives[k].inside_outside(pts) <= 1.05
            if inside.mean() > iou_threshold:
                redundant = True
                break
        if not redundant:
            kept.append(idx)
    kept.sort()
    return replace(ps, primitives=[ps.primitives[i] for i in kept])


def summarize(ps: PrimitiveSet) -> str:
    """Compact human/LLM-readable table of the current decomposition."""
    n = ps.n_written
    rows = [f"{n} primitives" + (f", {len(ps)} once rings are expanded" if n != len(ps) else "")
            + f" (category: {ps.category})"]
    for i, p in enumerate(ps.primitives):
        if p.array is not None and p.array[1] > 0:
            continue
        made = ""
        if p.material:
            made = f" {p.material} {resolved_form(p.material, p.form).name}"
        if p.array is not None:
            made += f" x{p.array[2]} about ({p.array[3]:.3f}, {p.array[4]:.3f})"
        if p.kind == "tube":
            spine = np.asarray(p.spine) @ p.R.T + p.t
            rows.append(
                f"  [{i}] {p.name:<18} tube spine=" + " ".join(_fmt(r) for r in spine)
                + f" profile=({p.size[0]:.3f},{p.size[1]:.3f}) roundness={p.shape[1]:.2f}"
                + (f" taper={p.taper[0]:.2f}" if p.taper[0] else "") + made
            )
            continue
        deform = ""
        if p.deformed:
            deform = f" taper=({p.taper[0]:.2f},{p.taper[1]:.2f})" if p.taper != (0.0, 0.0) else ""
            if p.bend_deg > 0:
                deform += f" bend={p.bend_deg:.0f}deg toward {p.bend_dir_deg:.0f}deg"
            deform += f" axis={p.deform_axis}"
        rows.append(
            f"  [{i}] {p.name:<18} size={_fmt(p.size)} shape=({p.shape[0]:.2f},{p.shape[1]:.2f}) "
            f"rot={_fmt(p.rotation_deg, 0)} pos={_fmt(p.position)}{deform}{made}"
        )
    return "\n".join(rows)


def _fmt(v: Iterable[float], nd: int = 3) -> str:
    return "(" + ", ".join(f"{x:.{nd}f}" for x in v) + ")"
