"""Only the approved callers may lift the test-set guard.

``allow_test`` is the single escape hatch from isolation, so who calls it is
part of the guarantee: the dedup and label sheets of the splits, and drawing the
test sets. Anything else that starts calling it is
a leak, and this fails the moment it appears.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APPROVED = {
    "src/physdec/evolve/splits.py",
    # drawing the SuperFlex-compatible test set and its dedup, and the paper's further test objects
    "src/physdec/evolve/splits_sf.py",
    "scripts/extend_test_sf.py",
}


def test_only_approved_code_lifts_the_guard():
    callers = set()
    for path in [*ROOT.glob("src/**/*.py"), *ROOT.glob("scripts/**/*.py")]:
        rel = path.relative_to(ROOT).as_posix()
        if rel == "src/physdec/evolve/guard.py":
            continue
        if re.search(r"\ballow_test\s*\(", path.read_text()):
            callers.add(rel)
    assert callers <= APPROVED, sorted(callers - APPROVED)
