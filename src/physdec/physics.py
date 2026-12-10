"""Physical plausibility: does the decomposition stand up when you let go?

Silhouette IoU is blind to structure. Measured over 130 finished runs, 12% of
our decompositions contain a part touching nothing at all -- and the worst
offender scored 0.846, among the best numbers in the project, with a lamp shade
floating in mid-air. Neither that metric nor Chamfer can see it. This module
can: it assembles the primitives as rigid bodies, drops them on a ground plane
under gravity, and reports what moved.

The physical model has one important choice in it. Primitives whose surfaces
touch are *welded* into a single body rather than left as separate objects
resting on each other. That is deliberate: a decomposition is an abstraction of
one solid object, its parts are meant to be the same lump of matter, and the
joint overlap the agent is explicitly allowed (``OVERLAP_FREE``) would otherwise
be read as interpenetration and blast the assembly apart on the first step.
What the simulation then measures is the question actually worth asking -- given
that the parts which touch are one object, does the result stand up, and is
anything left floating with nothing beneath it?
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import KDTree

from .materials import effective_density
from .superquadric import PrimitiveSet, Superquadric

# Surfaces closer than this, as a fraction of the object's bounding diagonal,
# count as joined. The measured fragmentation rate slides smoothly with it
# (30% at 0.5%, 13% at 2%, 5% at 8%), so there is no natural cut; 2% is loose
# enough to forgive a modelling gap at a joint and tight enough that every case
# it flagged in the back-catalogue was a real floating part on inspection.
CONTACT_TOL = 0.02

# Gravity only has to be the right sign and order of magnitude: we read
# displacements, never forces.
GRAVITY = -9.81
TIMESTEP = 0.002
MAX_SIM_SECONDS = 4.0
REST_QVEL = 1e-3

# Below this, movement is contact-solver softness rather than anything real.
# A box resting on the plane moves 1e-4, so 0.5% of the diagonal is ~50x noise.
QUIET = 0.005

# A part whose lowest point is within this of the floor is carrying load.
GROUND_TOL = 0.01

# Above this, a part is simply up in the air (a seat, a tabletop) and saying so
# would bury the interesting cases. Between the two is the band worth reporting:
# close enough that it looks like it was meant to reach the floor, and doesn't.
CLEARANCE_BAND = 0.15


class PhysicsUnavailable(RuntimeError):
    """MuJoCo is not installed. The verifier is optional, so callers skip it."""


@dataclass(frozen=True)
class PartMotion:
    name: str
    component: int
    drop: float  # distance travelled, as a fraction of the object's diagonal
    supported: bool

    @property
    def moved(self) -> bool:
        return self.drop > QUIET


@dataclass(frozen=True)
class PhysicsResult:
    n_components: int
    widest_gap: float  # fraction of the diagonal, 0 when it is one body
    settled: bool
    max_drop: float
    max_tilt_deg: float
    parts: list[PartMotion] = field(default_factory=list)
    # Height of each part's lowest point above the floor, before release.
    clearances: dict[str, float] = field(default_factory=dict)
    # Parts that miss the floor while a part of the same size and shape reaches
    # it, worst first. See :func:`_uneven_footing`.
    uneven_footing: list[tuple[str, float]] = field(default_factory=list)
    # False for objects that are not meant to stand on a floor at all, in which
    # case the settling results say nothing and are withheld.
    expect_standing: bool = True
    # Each part's share of the total mass. Only reported when the parts carry
    # materials: with uniform density it is just relative volume, which the
    # model can already see and cannot change by choosing what things are.
    mass_share: dict[str, float] = field(default_factory=dict)
    materials_used: bool = False

    @property
    def plausible(self) -> bool:
        return self.n_components == 1 and self.max_drop <= QUIET

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "connected_pieces": self.n_components,
            "widest_gap": round(self.widest_gap, 4),
        }
        if not self.expect_standing:
            out["note"] = (
                "connected_pieces > 1 means some part touches nothing else -- it "
                "is floating, which no silhouette can show you; widest_gap is how "
                "far it must move to reattach. This object was reported as one "
                "that does not stand on a floor by itself, so it was NOT stood up "
                "and dropped: none of the usual settling numbers would mean "
                "anything for it."
            )
            return out

        on_ground = sorted(n for n, c in self.clearances.items() if c <= GROUND_TOL)
        just_off = [{"name": n, "clearance": round(c, 4)}
                    for n, c in self.uneven_footing]
        movers = [p for p in self.parts if p.moved]
        out.update({
            "max_part_movement": round(self.max_drop, 4),
            "max_tilt_deg": round(self.max_tilt_deg, 1),
            "parts_that_moved": [
                {"name": p.name, "moved": round(p.drop, 4)}
                for p in sorted(movers, key=lambda q: -q.drop)[:6]
            ],
            "parts_on_the_ground": on_ground,
            "parts_just_off_the_ground": just_off[:6],
            "note": (
                "The parts were welded where their surfaces touch, stood on a "
                "ground plane and released under gravity. Distances are "
                "fractions of the object's bounding diagonal. connected_pieces "
                "> 1 means some part touches nothing else -- it is floating, "
                "which no silhouette can show you. A part that moved is one "
                "nothing was holding up. parts_just_off_the_ground nearly reach "
                "the floor but miss it: decide for yourself which of them were "
                "supposed to carry the object -- a bumper hanging clear is "
                "correct, one leg of four hanging clear is not. Legs that "
                "disagree with each other are the case to look for, since three "
                "good legs will hold the object up and nothing will move."
            ),
        })
        if self.materials_used and self.mass_share:
            top = sorted(self.mass_share.items(), key=lambda kv: -kv[1])[:4]
            out["heaviest_parts"] = [{"name": n, "share": round(s, 3)} for n, s in top]
            out["note"] += (
                " Each part weighs what its material and form make it, and "
                "heaviest_parts is its share of the total. Whether the object "
                "stands depends on where that mass sits over the parts on the "
                "ground. If the real object stands and yours falls, check first "
                "that each part has the material and form the photo shows -- a "
                "pole is a tube and a shade is a shell, not solid lumps -- and "
                "only then change geometry. Do not pick a material or form the "
                "object does not have to make it stand."
            )
        return out

    def summary(self) -> str:
        """One line for the run log."""
        if self.plausible and not self.uneven_footing:
            return f"physics ok (one body, settled, max movement {self.max_drop:.3f})"
        bits = []
        if self.n_components > 1:
            bits.append(f"{self.n_components} disconnected pieces "
                        f"(widest gap {self.widest_gap * 100:.1f}% of diagonal)")
        if self.expect_standing and self.uneven_footing:
            n, c = self.uneven_footing[0]
            bits.append(f"{len(self.uneven_footing)} part(s) just off the floor, "
                        f"worst {n!r} by {c * 100:.1f}%")
        movers = [p for p in self.parts if p.moved]
        if movers:
            worst = max(movers, key=lambda p: p.drop)
            bits.append(f"{len(movers)} part(s) fell, worst {worst.name!r} by {worst.drop:.3f}")
        if not self.settled:
            bits.append("never came to rest")
        return "physics: " + "; ".join(bits)


# -- geometry ---------------------------------------------------------------


def _omega_wedges(grid: np.ndarray, k: int) -> list[np.ndarray]:
    """Split a surface grid into angular wedges that share their end faces.

    Wedges rather than one hull is the whole point for a toroid: the convex hull
    of a ring is a disc, which would fill in the hole and hand the simulator a
    solid plate where the model asked for something you can see through.
    """
    w = grid.shape[1]
    k = max(1, min(k, w))
    edges = np.linspace(0, w, k + 1).round().astype(int)
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        if b <= a:
            continue
        idx = np.arange(a, b + 1) % w  # overlap by one column so wedges meet
        out.append(grid[:, idx].reshape(-1, 3))
    return out


def _eta_bands(grid: np.ndarray, k: int) -> list[np.ndarray]:
    h = grid.shape[0]
    k = max(1, min(k, h - 1)) if h > 1 else 1
    edges = np.linspace(0, h - 1, k + 1).round().astype(int)
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        if b > a:
            out.append(grid[a : b + 1].reshape(-1, 3))
    return out


def _slabs(grid: np.ndarray, coord: np.ndarray, k: int) -> list[np.ndarray]:
    """Points binned by ``coord`` into ``k`` slabs that overlap slightly."""
    pts, c = grid.reshape(-1, 3), coord.reshape(-1)
    lo, hi = float(c.min()), float(c.max())
    pad = 0.02 * (hi - lo)
    edges = np.linspace(lo, hi, k + 1)
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = pts[(c >= a - pad) & (c <= b + pad)]
        if len(sel) >= 4:
            out.append(sel)
    return out or [pts]


def convex_pieces(
    p: Superquadric, n_eta: int = 14, n_omega: int = 28, wedges: int = 12, bands: int = 8
) -> list[np.ndarray]:
    """Point sets whose convex hulls together approximate the primitive.

    MuJoCo hulls every mesh geom it is given, so the only job here is to hand it
    pieces that are already convex. A superellipsoid with both exponents at or
    below 1 is convex outright and needs exactly one; the other families do not,
    and handing them over whole would silently simulate a different shape.
    """
    grid, _ = p.surface_grid(n_eta, n_omega)
    if p.kind == "tube":
        # Short lengths of a tube are convex; the eta rows run along the spine.
        return _eta_bands(grid, max(bands, 10))
    if p.kind == "toroid":
        return _omega_wedges(grid, wedges)
    if p.deformed and (p.bend_deg > 0 or max(p.shape) > 1.0):
        # A bent part is convex only in short slabs across its bend axis.
        k = max(2, int(math.ceil(p.bend_deg / 15.0)) + 1)
        return _slabs(grid, p.deform_coordinate(n_eta, n_omega), k)
    if p.kind == "hyperboloid2":
        half = grid.shape[1] // 2
        return [grid[:, :half].reshape(-1, 3), grid[:, half:].reshape(-1, 3)]
    if p.kind == "hyperboloid1":
        return _eta_bands(grid, bands)
    if max(p.shape) > 1.0:
        # Pinched superellipsoid: star-shaped about its centre, so a wedge plus
        # the centre is convex enough, and the centre is what fills the inside.
        centre = np.asarray(p.position, dtype=np.float64)[None, :]
        return [np.vstack([w, centre]) for w in _omega_wedges(grid, wedges)]
    return [grid.reshape(-1, 3)]


def ground_clearance(ps: PrimitiveSet) -> tuple[dict[str, float], list[tuple[str, float]]]:
    """Height of each part above the floor, and which of those disagree.

    Pure geometry -- it reads the resting pose, not the simulation, and it is
    computed before anything is released. It lives outside :func:`simulate` so
    that it survives without MuJoCo, exactly like :func:`contact_components`:
    neither has anything to do with the solver, and losing a check that needs no
    physics because an optional physics engine is missing would be silly.

    Returns ``(clearances, uneven_footing)``.
    """
    prims = ps.primitives
    if not prims:
        return {}, []
    meshes = [p.mesh(20, 40)[0] for p in prims]
    allv = np.concatenate(meshes)
    diag = float(np.linalg.norm(allv.max(0) - allv.min(0))) or 1.0
    floor = float(allv[:, 2].min())
    clearances = {
        (p.name or f"part{i}"): float(m[:, 2].min() - floor) / diag
        for i, (p, m) in enumerate(zip(prims, meshes))
    }
    return clearances, _uneven_footing(list(prims), clearances)


def _uneven_footing(
    prims: list[Superquadric], clearances: dict[str, float], peer_tol: float = 0.25
) -> list[tuple[str, float]]:
    """Parts left in the air while an identically-sized part reaches the floor.

    Reporting every part that merely fails to touch the ground is useless: a
    bumper, a car body and a seat are all correctly in the air, and on the
    back-catalogue that fires on 64% of runs. What is diagnostic is not the
    height but the *disagreement* -- three legs of four on the floor and the
    fourth hanging. Grouping by size finds those without needing to know what a
    leg is, because a bumper has no same-sized twin holding the object up.
    """
    def key(p: Superquadric) -> np.ndarray:
        # Group by cross-section -- the two shorter axes -- not by all three.
        # Matching on length would defeat the whole check, because a leg that is
        # the wrong length stops resembling its twins for exactly the reason we
        # want to report. Four legs are four legs when they are equally thick.
        return np.sort(np.abs(np.asarray(p.size, dtype=float)))[:2]

    out = []
    for p in prims:
        name = p.name or ""
        c = clearances.get(name)
        if c is None or c <= GROUND_TOL or c > CLEARANCE_BAND:
            continue
        k = key(p)
        for q in prims:
            if q is p or clearances.get(q.name or "", 1.0) > GROUND_TOL:
                continue
            kq = key(q)
            scale = np.maximum(np.maximum(k, kq), 1e-9)
            if float(np.abs(k - kq).max() / scale.max()) <= peer_tol:
                out.append((name, c))
                break
    return sorted(out, key=lambda kv: -kv[1])


def _overlap(p: Superquadric, q: Superquadric, mp: np.ndarray, mq: np.ndarray, n: int = 24) -> bool:
    """Whether two parts share any volume, tested on a grid over where their
    bounding boxes meet.

    The vertex test misses parts that cross without either swallowing a vertex
    of the other. A boxy exponent bunches a mesh's vertices at its edges and
    ends, so a long beam has none along its middle: a seat sunk 4 mm into it
    was counted as floating. The grid spans only the boxes' intersection, so a
    thin overlap is still crossed by it.
    """
    lo = np.maximum(mp.min(0), mq.min(0))
    hi = np.minimum(mp.max(0), mq.max(0))
    if (lo > hi).any():
        return False
    axes = [np.linspace(lo[k], hi[k], n) for k in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    inside = p.inside_outside(grid) <= 1.0
    return bool(inside.any() and (q.inside_outside(grid[inside]) <= 1.0).any())


def contact_components(
    ps: PrimitiveSet, tol_frac: float = CONTACT_TOL
) -> tuple[np.ndarray, float, float]:
    """Group primitives into pieces that touch. Returns (labels, widest_gap, diagonal)."""
    prims = ps.primitives
    n = len(prims)
    if n == 0:
        return np.zeros(0, dtype=int), 0.0, 1.0
    meshes = [p.mesh(20, 40)[0] for p in prims]
    allv = np.concatenate(meshes)
    diag = float(np.linalg.norm(allv.max(0) - allv.min(0))) or 1.0
    if n == 1:
        return np.zeros(1, dtype=int), 0.0, diag

    trees = [KDTree(v) for v in meshes]
    gaps = np.full((n, n), np.inf)
    for i in range(n):
        for j in range(i + 1, n):
            d = float(trees[j].query(meshes[i])[0].min())
            if d > 0.0 and (
                (prims[j].inside_outside(meshes[i]) <= 1.0).any()
                or (prims[i].inside_outside(meshes[j]) <= 1.0).any()
            ):
                # One part swallowed by another never gets a small surface gap,
                # but it is certainly attached.
                d = 0.0
            elif d > tol_frac * diag and _overlap(prims[i], prims[j], meshes[i], meshes[j]):
                d = 0.0
            gaps[i, j] = gaps[j, i] = d
    gaps /= diag

    n_comp, labels = connected_components(
        csr_matrix((gaps <= tol_frac).astype(np.int8)), directed=False
    )
    widest = 0.0
    if n_comp > 1:
        widest = min(
            float(gaps[np.ix_(labels == c, labels != c)].min())
            for c in range(n_comp)
            if (labels == c).sum() < n
        )
    return labels, widest, diag


# -- simulation -------------------------------------------------------------


def _mesh_xml(name: str, pts: np.ndarray) -> str:
    flat = " ".join(f"{v:.5f}" for v in np.asarray(pts, dtype=np.float64).ravel())
    # No face list: MuJoCo builds the convex hull, which is what we want anyway.
    return f'<mesh name="{name}" vertex="{flat}"/>'


def mujoco_xml(
    ps: PrimitiveSet,
    labels: np.ndarray,
    pose: np.ndarray | None = None,
    ground_z: float = 0.0,
    hinge: tuple[int, Any, Any] | None = None,
    parts_collide: bool = True,
) -> tuple[str, np.ndarray]:
    """The drop-test scene: a free body per connected piece, a geom per hull.

    Everything that simulates or animates the drop test builds its model here,
    so the verdict, the physics picture and the GIFs cannot disagree about what
    weighs what. Returns the XML and the upward shift that rests the object on
    z = 0.

    ``pose`` turns the object before it is set down (a phone laid on its back);
    the hulls are turned, not the primitives, so a world point of the scene is
    ``pose @ x + shift``. ``ground_z`` lowers the ground below the object; the
    hang test puts it out of reach, so a loose part falls freely.

    ``hinge = (component, point, axis)`` hangs that piece from a hinge through
    ``point`` (in the object's own frame) along ``axis`` instead of leaving it
    free, as the hang test does. With ``parts_collide`` false the pieces pass
    through one another and meet only the ground, so a loose part falls clear
    instead of landing on the piece it should have been joined to.
    """
    R = np.eye(3) if pose is None else np.asarray(pose, dtype=np.float64)
    pieces: dict[int, list[tuple[int, float, np.ndarray]]] = {}
    for i, p in enumerate(ps.primitives):
        rho = effective_density(p)
        pieces.setdefault(int(labels[i]), []).extend(
            (i, rho, chunk @ R.T) for chunk in convex_pieces(p)
        )
    floor = min(float(c[:, 2].min()) for cs in pieces.values() for _, _, c in cs)
    shift = np.array([0.0, 0.0, -floor])  # start exactly resting on z = 0

    # A geom collides with another when either's contype meets the other's
    # conaffinity; the ground keeps the default 1/1, so these meet it alone.
    collide = "" if parts_collide else ' contype="1" conaffinity="0"'
    assets, bodies = [], []
    for comp, chunks in sorted(pieces.items()):
        geoms = []
        for k, (i, rho, chunk) in enumerate(chunks):
            nm = f"c{comp}_{k}"
            assets.append(_mesh_xml(nm, chunk + shift))
            geoms.append(f'<geom type="mesh" mesh="{nm}" density="{rho:.6g}"{collide}/>')
        joint = "<freejoint/>"
        if hinge is not None and comp == int(hinge[0]):
            px, py, pz = R @ np.asarray(hinge[1], dtype=np.float64) + shift
            ax, ay, az = np.asarray(hinge[2], dtype=np.float64)
            joint = (f'<joint name="hinge" type="hinge" pos="{px:.6g} {py:.6g} {pz:.6g}" '
                     f'axis="{ax:.6g} {ay:.6g} {az:.6g}"/>')
        bodies.append(
            f'<body name="comp{comp}" pos="0 0 0">{joint}{"".join(geoms)}</body>'
        )

    xml = (
        f'<mujoco><option gravity="0 0 {GRAVITY}" timestep="{TIMESTEP}"/>'
        # condim 6 with real torsional and rolling friction, because the default
        # 0.0001 lets anything with a curved underside roll across the plane for
        # the whole simulation. A ball dropped on a domed plate reported moving
        # 113 diagonals that way -- correct physics, useless as a verdict.
        f'<default><geom condim="6" friction="1 0.02 0.01"/></default>'
        f'<asset>{"".join(assets)}</asset><worldbody>'
        f'<geom name="ground" type="plane" size="50 50 0.1" pos="0 0 {ground_z:.6g}"/>'
        f'{"".join(bodies)}</worldbody></mujoco>'
    )
    return xml, shift


def mass_shares(ps: PrimitiveSet) -> dict[str, float]:
    """Each part's share of the total mass, from the analytic volumes."""
    masses = {}
    for i, p in enumerate(ps.primitives):
        name = p.name or f"part{i}"
        masses[name] = masses.get(name, 0.0) + effective_density(p) * p.volume()
    total = sum(masses.values()) or 1.0
    return {n: m / total for n, m in masses.items()}


def simulate(
    ps: PrimitiveSet,
    tol_frac: float = CONTACT_TOL,
    expect_standing: bool = True,
    pose: np.ndarray | None = None,
) -> PhysicsResult:
    """Stand the decomposition on a plane, release it, and report what moved.

    ``expect_standing`` is false for objects that do not rest on a floor by
    themselves -- an airplane, a rifle, a wall lamp. The simulation still runs,
    because connectivity is worth having either way, but the settling numbers
    are withheld from the report: they would describe the object's shape rather
    than the quality of the decomposition, and every such object fails them.
    """
    try:
        import mujoco
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise PhysicsUnavailable("mujoco is not installed") from exc

    prims = ps.primitives
    if not prims:
        return PhysicsResult(0, 0.0, True, 0.0, 0.0, [], {}, [], expect_standing)
    labels, widest, diag = contact_components(ps, tol_frac)
    xml, shift = mujoco_xml(ps, labels, pose)
    R0 = np.eye(3) if pose is None else np.asarray(pose, dtype=np.float64)
    components = sorted({int(c) for c in labels})

    # Measured in the resting pose, before release, because afterwards the
    # object may have toppled. This is the only thing that sees a short leg:
    # three good legs still hold the centre of mass, so the drop test reports
    # nothing at all.
    clearances, uneven = ground_clearance(ps)

    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    body_id = {
        comp: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"comp{comp}")
        for comp in components
    }
    steps = int(MAX_SIM_SECONDS / TIMESTEP)
    settled = False
    for step in range(steps):
        mujoco.mj_step(model, data)
        if step > 100 and np.abs(data.qvel).max() < REST_QVEL:
            settled = True
            break

    parts, max_tilt = [], 0.0
    for comp, bid in body_id.items():
        rot = data.xmat[bid].reshape(3, 3)
        pos = data.xpos[bid]
        cos = (np.trace(rot) - 1.0) / 2.0
        max_tilt = max(max_tilt, float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))))
        for i, p in enumerate(prims):
            if int(labels[i]) != comp:
                continue
            start = R0 @ np.asarray(p.position, dtype=np.float64) + shift
            moved = float(np.linalg.norm((pos + rot @ start) - start)) / diag
            # Past one diagonal the part has plainly left; the exact figure is
            # then a property of how long the simulation ran, not of the shape.
            moved = min(moved, 1.0)
            parts.append(PartMotion(p.name or f"part{i}", comp, moved, moved <= QUIET))

    materials_used = any(p.material for p in prims)
    return PhysicsResult(
        n_components=len(components),
        widest_gap=float(widest),
        settled=settled,
        max_drop=max((p.drop for p in parts), default=0.0),
        max_tilt_deg=max_tilt,
        parts=parts,
        clearances=clearances,
        uneven_footing=uneven,
        expect_standing=expect_standing,
        mass_share=mass_shares(ps) if materials_used else {},
        materials_used=materials_used,
    )
