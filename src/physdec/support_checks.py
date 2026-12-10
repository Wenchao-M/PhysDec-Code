"""Physical checks for objects that do not stand on a floor by themselves.

The drop test (:func:`physdec.physics.simulate`) asks whether a chair stands up.
That question means nothing for a phone, a rifle, a wall sconce or a boat, and
asked anyway it fails every one of them. Each is instead put where it belongs
and asked the matching question:

- ``rest`` (support ``lies_flat`` or ``handheld``): put down on a table on its
  back, front or either side, does it lie still in at least one of them? One
  test for both, because which face a thing rests on is a matter of its shape:
  a rifle lies on its flank, a phone (which the labels may call handheld) on
  its back, and laying a phone on its flank would test nothing but its edge.
- ``wall`` (``wall_mounted``): does its back offer a face that can sit against a
  wall, rather than a point?
- ``hang`` (``airborne_or_afloat``: boats and aircraft; ``ceiling_hung``: pendant
  lamps and chandeliers): hung from a hinge along its length, does it hang level
  -- its weight balanced left and right -- and does every part stay with it? A
  part joined to nothing falls away. ``ceiling_hung`` is a reference label only
  (the test objects' support labels); the loop's prompt does not offer it.
- ``stand`` (``free_standing``): the drop test, unchanged.

The poses use the model's frame: +X is the front, +Y the left, +Z up.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .materials import effective_density
from .physics import CONTACT_TOL, PhysicsUnavailable, contact_components, mujoco_xml, simulate
from .superquadric import PrimitiveSet

# The lenient verdict of benchmark_metrics.physical_metrics: a part moved more
# than 3% of the diagonal AND the object turned more than 10 degrees.
TOPPLE_MOVEMENT = 0.03
TOPPLE_TILT_DEG = 10.0

# A back face counts if its surface lies within this of the rearmost point, as a
# fraction of the diagonal, and the face it makes must cover this share of the
# object's outline seen from the front. Provisional, before calibration.
WALL_BAND = 0.01
WALL_MIN_SHARE = 0.03

# The hang test's pivot sits this many spans (the left-right width) above the
# centre of mass, so the angle it hangs at reads straight as an offset: tan of
# the angle is twice the offset as a share of the span.
HANG_ARM = 0.5
# The centre of mass may sit this share of the span off the centre line; at the
# arm above that is a hang of 2.3 degrees.
HANG_MAX_OFFSET = 0.02
HANG_SECONDS = 5.0
HANG_DAMPING = 0.5  # of critical, on the hinge, so it settles in a few swings
HANG_DROP = 0.25  # how far below the object a picture draws the floor, in diagonals


def rot_x(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_y(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


# Put down on a table: the object passes if it lies still in any of these.
REST_POSES = {"back down": rot_y(-90.0), "front down": rot_y(90.0),
              "+Y side down": rot_x(-90.0), "-Y side down": rot_x(90.0)}


@dataclass(frozen=True)
class SupportCheck:
    test: str  # stand / rest / wall / hang
    ok: bool | None  # None: nothing to judge
    reason: str
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"test": self.test, "ok": self.ok, "reason": self.reason, **self.detail}


def check_for(support: str, category: str = "") -> str:
    """Which test applies. ``category`` is accepted for tests that need it; none does now."""
    support = (support or "").strip()
    if support in ("lies_flat", "handheld"):
        return "rest"
    if support == "wall_mounted":
        return "wall"
    if support in ("airborne_or_afloat", "ceiling_hung"):
        return "hang"
    return "stand"


def support_check(ps: PrimitiveSet, support: str, category: str = "") -> SupportCheck:
    test = check_for(support, category)
    if test == "stand":
        from .benchmark_metrics import physical_metrics

        pm = physical_metrics(ps)
        return SupportCheck("stand", not pm["major_topple"],
                            "falls over" if pm["major_topple"] else "stands",
                            {"tilt_deg": pm["max_tilt_deg"], "movement": pm["movement_fraction"]})
    if test == "rest":
        return rest_check(ps)
    if test == "wall":
        return wall_check(ps)
    return hang_test(ps).check


# -- lying still ------------------------------------------------------------------


def rest_check(ps: PrimitiveSet) -> SupportCheck:
    """Lay the object down in each pose; it passes in the stillest."""
    tried = {}
    for name, R in REST_POSES.items():
        r = simulate(ps, pose=R)
        moved = r.max_drop > TOPPLE_MOVEMENT and r.max_tilt_deg > TOPPLE_TILT_DEG
        tried[name] = {"tilt_deg": round(r.max_tilt_deg, 1), "movement": round(r.max_drop, 4), "moved": moved}
    best = min(tried, key=lambda n: (tried[n]["moved"], tried[n]["tilt_deg"]))
    ok = not tried[best]["moved"]
    reason = f"lies still {best}" if ok else f"rocks over in every pose (least: {best}, {tried[best]['tilt_deg']} deg)"
    return SupportCheck("rest", ok, reason, {"pose": best, "poses": tried})


# -- against a wall ---------------------------------------------------------------


def wall_check(ps: PrimitiveSet, n_points: int = 40000) -> SupportCheck:
    """How much of the back can sit flat against a wall at the rearmost point."""
    from .chamfer import sample_primitives

    pts = sample_primitives(ps, n_points, seed=0)
    diag = float(np.linalg.norm(pts.max(0) - pts.min(0))) or 1.0
    cell = 0.01 * diag
    yz = np.floor(pts[:, 1:] / cell).astype(np.int64)
    outline = len(np.unique(yz, axis=0))
    back = pts[:, 0] <= pts[:, 0].min() + WALL_BAND * diag
    contact = len(np.unique(yz[back], axis=0))
    share = contact / max(outline, 1)
    ok = share >= WALL_MIN_SHARE
    reason = (f"its back meets the wall over {share:.0%} of its outline" if ok
              else f"only {share:.1%} of its outline reaches the wall: a point or an edge, not a face")
    return SupportCheck("wall", ok, reason, {"contact_share": round(share, 4)})


def _unstable(data) -> bool:
    """MuJoCo met a non-finite acceleration. It warns and quietly resets the state
    to the start, so the run carries on and its end state means nothing."""
    import mujoco

    return (data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > 0
            or not np.isfinite(data.qpos).all())


# -- hung up ----------------------------------------------------------------------


@dataclass(frozen=True)
class HangResult:
    check: SupportCheck
    # For animating: per recorded frame, each primitive's (R, t) moving its rest
    # vertices into the world, as textures.render_materials takes them; plus the
    # hinge and, per frame, the point of the body under it, so a picture can draw
    # the rod between them.
    frames: list[list[tuple[np.ndarray, np.ndarray]]] = field(default_factory=list)
    pivot: np.ndarray | None = None
    attach: list[np.ndarray] = field(default_factory=list)
    ground_z: float = 0.0


def _rod_end(prims, sel: np.ndarray, pivot: np.ndarray, lo: np.ndarray, hi: np.ndarray,
             steps: int = 400) -> np.ndarray:
    """Where a picture's rod meets the hinged piece (``sel``), at rest: the top of its surface
    straight under the hinge. The top of the bounding box there would leave the rod in the air
    over an airplane's body, at the height of its fin. Where nothing of the piece is under the
    hinge, the point of its surface nearest to it."""
    zs = np.linspace(hi[2], lo[2], steps)
    line = np.column_stack([np.full(steps, pivot[0]), np.full(steps, pivot[1]), zs])
    inside = np.zeros(steps, dtype=bool)
    for i in np.flatnonzero(sel):
        inside |= prims[i].inside_outside(line) <= 1.0
    if inside.any():
        return np.array([pivot[0], pivot[1], zs[np.argmax(inside)]])
    verts = np.vstack([prims[i].mesh(24, 48)[0] for i in np.flatnonzero(sel)])
    return verts[np.argmin(np.linalg.norm(verts - pivot, axis=1))]


def hang_test(ps: PrimitiveSet, seconds: float = HANG_SECONDS, record_every: float = 0.0) -> HangResult:
    """Hang the object from a hinge along its length and let go.

    The hinge runs front to back through the centre line of its main body (the
    largest part of the heaviest piece), HANG_ARM spans above the centre of
    mass. Balanced left and right, it hangs level; heavier on one side, it swings
    that way until the centre of mass is under the hinge, so the angle it settles
    at is the imbalance. Only the heaviest piece is on the hinge, and pieces pass
    through each other, so a part joined to nothing falls to the ground.
    """
    try:
        import mujoco
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise PhysicsUnavailable("mujoco is not installed") from exc

    prims = ps.primitives
    if not prims:
        return HangResult(SupportCheck("hang", None, "no parts"))
    labels, _, diag = contact_components(ps, CONTACT_TOL)
    mass = np.array([effective_density(p) * p.volume() for p in prims])
    pos = np.array([p.position for p in prims], dtype=np.float64)
    pieces = sorted({int(c) for c in labels})
    main = max(pieces, key=lambda c: mass[labels == c].sum())
    sel = labels == main
    # Only to place the hinge; the swing itself uses MuJoCo's masses.
    g = (mass[sel, None] * pos[sel]).sum(0) / max(mass[sel].sum(), 1e-12)
    body = max(np.flatnonzero(sel), key=lambda i: prims[i].volume())
    lo, hi = ps.bounds()
    span = float(hi[1] - lo[1]) or diag
    pivot = np.array([g[0], pos[body][1], g[2] + HANG_ARM * span])
    ground_z = -HANG_DROP * diag
    # The simulated ground is out of reach, so a loose part falls freely: a sliver
    # of a propeller shaft landing on a plane sent the solver's accelerations to
    # infinity. ``ground_z`` is only where a picture draws the floor.
    xml, shift = mujoco_xml(ps, labels, ground_z=-1e3, hinge=(main, pivot, (1.0, 0.0, 0.0)),
                            parts_collide=False)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    bodies = {c: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"comp{c}") for c in pieces}
    b = bodies[main]
    jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "hinge")
    dof, qadr = model.jnt_dofadr[jnt], model.jnt_qposadr[jnt]
    pivot_w = pivot + shift
    r = data.xipos[b] - pivot_w  # hinge to centre of mass, at rest
    drop = max(-r[2], 1e-9)
    M = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, data, M)
    inertia = float(M[dof, dof])
    omega = math.sqrt(float(model.body_mass[b]) * -float(model.opt.gravity[2]) * drop / max(inertia, 1e-12))
    model.dof_damping[dof] = 2.0 * HANG_DAMPING * inertia * omega
    # Where it should settle: turned about +X until the centre of mass is under the hinge.
    expected = -math.degrees(math.atan2(r[1], drop))

    attach_local = _rod_end(prims, sel, pivot, lo, hi) + shift
    prim_body = [bodies[int(c)] for c in labels]

    def frame() -> list[tuple[np.ndarray, np.ndarray]]:
        return [(data.xmat[k].reshape(3, 3).copy(), data.xmat[k].reshape(3, 3) @ shift + data.xpos[k])
                for k in prim_body]

    steps = int(seconds / model.opt.timestep)
    every = max(1, int(record_every / model.opt.timestep)) if record_every > 0 else 0
    frames, attach = [], []
    for step in range(steps + 1):
        if every and (step % every == 0 or step == steps):
            frames.append(frame())
            attach.append(data.xpos[b] + data.xmat[b].reshape(3, 3) @ attach_local)
        if step < steps:
            mujoco.mj_step(model, data)
    if _unstable(data):
        return HangResult(SupportCheck("hang", None, "the simulation went unstable"), frames, pivot_w, attach,
                          ground_z)

    tilt = math.degrees(float(data.qpos[qadr]))
    offset = float(drop * math.tan(math.radians(abs(tilt))) / span)
    side = "left" if r[1] > 0 else "right"
    loose = [prims[i].name or f"part{i}" for i in np.flatnonzero(~sel)]
    detail = {"tilt_deg": round(tilt, 2), "expected_tilt_deg": round(expected, 2), "offset": round(offset, 4),
              "heavy_side": side if offset > 1e-4 else "", "pieces": len(pieces), "loose_parts": loose}
    bits, ok = [], True
    if offset > HANG_MAX_OFFSET:
        ok = False
        bits.append(f"hangs {abs(tilt):.1f} deg to its {side}: its centre of mass is {offset:.1%} of its span "
                    f"off the centre line")
    if loose:
        ok = False
        bits.append(f"{len(loose)} part(s) joined to nothing fall away: " + ", ".join(loose[:4]))
    reason = "; ".join(bits) if bits else f"hangs level ({abs(tilt):.1f} deg) and holds together"
    return HangResult(SupportCheck("hang", ok, reason, detail), frames, pivot_w, attach, ground_z)
