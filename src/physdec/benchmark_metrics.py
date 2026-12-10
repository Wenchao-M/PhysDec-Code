"""The benchmark's physical verdicts, shared by the comparison scripts and the
self-evolution evaluator so both apply one definition.

Moved verbatim from an earlier comparison script; the numbers it
produces are unchanged. Note that ``movement_fraction`` divides ``max_drop`` --
already a fraction of the diagonal -- by the mesh diagonal again; every number
reported so far used this, so it stays.
"""

from __future__ import annotations

import numpy as np

from .physics import PhysicsResult, ground_clearance, simulate
from .superquadric import PrimitiveSet

MAJOR_FALL_MOVEMENT = 0.03
MAJOR_FALL_TILT_DEG = 10.0


def physical_metrics(
    ps: PrimitiveSet, result: PhysicsResult | None = None, support: str | None = None, category: str = ""
) -> dict:
    """Return raw values plus a lenient, visually meaningful topple verdict.

    The simulator's 0.005 quiet threshold detects millimetric settling.  That
    is useful diagnostically but called chair_2 a failure for moving 0.007 with
    only 0.6 degrees of tilt.  The comparison therefore reports both:
    ``settled_strict`` uses the original threshold; ``major_topple`` requires
    both >3% diagonal displacement and >10 degrees of tilt.

    ``result`` lets a caller that already simulated ``ps`` reuse that run.

    With ``support`` (the reference label) it also runs the test that support
    calls for (:mod:`physdec.support_checks`): ``support_ok`` is that verdict,
    None where there is nothing to judge. The drop-test numbers above it are
    unchanged either way, so earlier reports stay comparable.
    """
    result = result if result is not None else simulate(ps)
    _, uneven = ground_clearance(ps)
    verts, _, _ = ps.mesh(12, 24)
    diagonal = float(np.linalg.norm(np.ptp(verts, axis=0))) if len(verts) else 1.0
    movement_frac = result.max_drop / max(diagonal, 1e-9)
    major_topple = movement_frac > MAJOR_FALL_MOVEMENT and result.max_tilt_deg > MAJOR_FALL_TILT_DEG
    out = {
        "connected_pieces": result.n_components,
        "widest_gap": result.widest_gap,
        "max_movement": result.max_drop,
        "movement_fraction": movement_frac,
        "max_tilt_deg": result.max_tilt_deg,
        "uneven_footing": len(uneven),
        "settled_strict": result.max_drop <= 0.005,
        "major_topple": major_topple,
        "physically_clean": result.n_components == 1 and not major_topple,
    }
    if support is not None:
        from .support_checks import check_for, support_check

        if check_for(support, category) == "stand":  # the drop test just run
            out.update(support_test="stand", support_ok=not major_topple,
                       support_reason="falls over" if major_topple else "stands")
        else:
            c = support_check(ps, support, category)
            out.update(support_test=c.test, support_ok=c.ok, support_reason=c.reason)
    return out
