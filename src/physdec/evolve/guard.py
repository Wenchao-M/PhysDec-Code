"""Test-set isolation for self-evolution.

The 45 objects in ``data/benchmark.json``, the SuperFlex-compatible
``data/evolve/test_sf.json``, and the paper's test objects (the 585 ShapeNet objects of
``test_sf_extra.json``, ``test_sf_more.json`` and ``test_sf_more15.json``) are the test sets. Until the
final evaluation, nothing that splits, mines, retrieves, validates or tunes may
touch them. This module is the one place that knows which objects they are, so
the rule is enforced at every entry point by code rather than by care.

An object is recognised by its ShapeNet model id anywhere inside the string --
a bare id, ``synset/model_id``, or a path -- and by its benchmark key (e.g.
``lamp_4``) when that key is a whole path component or a file stem, which is how
the existing runs under ``runs/<condition>/<key>/`` and their figures are named.

``allow_test`` lifts the check for the final evaluation only. The permission is
process-wide, so worker threads inherit it; worker *processes* do not, which
fails closed.

Names deliberately avoid a ``test`` prefix: pytest would collect them as tests
wherever a test module imports them.
"""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path

BENCHMARK = Path(__file__).resolve().parents[3] / "data" / "benchmark.json"
# The SuperFlex-compatible test set (``splits_sf``): 10 objects per category from
# ONet's official test list. Both test sets stay out of every learning step.
TEST_SF = Path(__file__).resolve().parents[3] / "data" / "evolve" / "test_sf.json"
# The paper's test sets, drawn after self-evolution and kept out of any later learning step too.
PAPER_TEST = tuple(Path(__file__).resolve().parents[3] / "data" / "evolve" / f for f in (
    "test_sf_extra.json", "test_sf_more.json", "test_sf_more15.json"))


class IsolationError(RuntimeError):
    """Something before the final evaluation reached for a test object."""


def _load(paths: tuple[Path, ...] = (BENCHMARK, TEST_SF, *PAPER_TEST)) -> tuple[frozenset[str], frozenset[str]]:
    objects = [o for p in paths if p.exists() for o in json.loads(p.read_text())["objects"]]
    return (frozenset(str(o["model_id"]) for o in objects),
            frozenset(str(o["key"]) for o in objects))


TEST_IDS, TEST_KEYS = _load()


def reload() -> None:
    """Re-read the test sets (after ``splits_sf`` writes a new one)."""
    global TEST_IDS, TEST_KEYS
    TEST_IDS, TEST_KEYS = _load()

_lock = threading.Lock()
_depth = 0
_reasons: list[str] = []


def allowed() -> bool:
    """Whether the current code is inside ``allow_test``."""
    return _depth > 0


@contextmanager
def allow_test(reason: str = "final evaluation") -> Iterator[None]:
    """Permit test objects inside this block. Only the final evaluation uses it."""
    global _depth
    with _lock:
        _depth += 1
        _reasons.append(reason)
    try:
        yield
    finally:
        with _lock:
            _depth -= 1
            _reasons.pop()


def _components(text: str) -> list[str]:
    return [c for c in re.split(r"[\\/]", text) if c]


def references(items: Iterable[str] | str) -> list[str]:
    """The items that refer to a test object, regardless of permission."""
    if isinstance(items, (str, Path)):
        items = [items]
    hits = []
    for item in items:
        text = str(item)
        if any(mid in text for mid in TEST_IDS) or any(
            c in TEST_KEYS or Path(c).stem in TEST_KEYS for c in _components(text)
        ):
            hits.append(text)
    return hits


def assert_not_test(items: Iterable[str] | str) -> None:
    """Raise if any item names a test object, unless inside ``allow_test``."""
    if allowed():
        return
    hits = references(items)
    if hits:
        shown = ", ".join(hits[:5]) + (f" (+{len(hits) - 5} more)" if len(hits) > 5 else "")
        raise IsolationError(f"test-set objects reached before the final evaluation: {shown}")
