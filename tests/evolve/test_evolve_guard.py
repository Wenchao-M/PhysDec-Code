"""The test-set guard: the only thing standing between tuning code and the 45.

Everything before the final evaluation calls ``assert_not_test`` at its entry
point, so these checks are the isolation guarantee, not a convenience.
"""

import importlib
import json
import threading
from pathlib import Path

import pytest

from physdec.evolve import guard

ROOT = Path(__file__).resolve().parents[2]
BENCH = json.loads((ROOT / "data/benchmark.json").read_text())["objects"]
A_TEST = BENCH[0]
OTHER = "cbc9014bb6ce3d902ff834514c92e8fd"  # a chair on disk that is not in the benchmark


def test_the_test_ids_are_exactly_the_test_sets():
    sf = [o for p in (guard.TEST_SF, *guard.PAPER_TEST) if p.exists() for o in json.loads(p.read_text())["objects"]]
    assert len(BENCH) == 45
    assert guard.TEST_IDS == {o["model_id"] for o in BENCH + sf}
    assert guard.TEST_KEYS == {o["key"] for o in BENCH + sf}
    assert OTHER not in guard.TEST_IDS


@pytest.mark.parametrize("item", [
    A_TEST["model_id"],
    f"{A_TEST['synset']}/{A_TEST['model_id']}",
    A_TEST["image"],
    A_TEST["npz"],
    f"runs/bm_material/{A_TEST['key']}/report.json",
    f"docs/materials/{A_TEST['key']}.gif",
])
def test_every_way_of_naming_a_test_object_is_caught(item):
    with pytest.raises(guard.IsolationError):
        guard.assert_not_test(item)
    with pytest.raises(guard.IsolationError):
        guard.assert_not_test([OTHER, item])


def test_other_objects_pass():
    guard.assert_not_test(OTHER)
    guard.assert_not_test([OTHER, f"data/ShapeNet/03001627/{OTHER}/pointcloud.npz"])
    guard.assert_not_test([])


def test_a_key_only_counts_as_a_whole_component():
    """`lamp_4` is a test key; `lamp_41` or a sentence mentioning lamps is not."""
    key = A_TEST["key"]
    guard.assert_not_test(f"runs/teacher/{key}1/report.json")
    guard.assert_not_test(f"notes about {key}s in general")


def test_allow_test_lifts_the_check_and_restores_it_even_after_an_error():
    with guard.allow_test("unit test"):
        guard.assert_not_test(A_TEST["model_id"])
        with guard.allow_test("nested"):
            guard.assert_not_test(A_TEST["model_id"])
        guard.assert_not_test(A_TEST["model_id"])
    assert not guard.allowed()

    with pytest.raises(ValueError):
        with guard.allow_test("unit test"):
            raise ValueError("boom")
    assert not guard.allowed()
    with pytest.raises(guard.IsolationError):
        guard.assert_not_test(A_TEST["model_id"])


def test_the_permission_reaches_worker_threads():
    seen = []
    with guard.allow_test("unit test"):
        t = threading.Thread(target=lambda: seen.append(guard.allowed()))
        t.start()
        t.join()
    assert seen == [True]


def test_references_reports_without_raising():
    assert guard.references([OTHER, A_TEST["model_id"]]) == [A_TEST["model_id"]]


@pytest.mark.parametrize("module", [
    "physdec.evolve", "physdec.evolve.guard", "physdec.evolve.config",
    "physdec.evolve.splits", "physdec.evolve.prompt_blocks", "physdec.evolve.serve",
    "physdec.evolve.judge", "physdec.evolve.evaluator", "physdec.evolve.adapter",
    "physdec.evolve.mining", "physdec.evolve.library",
    "physdec.evolve.library.exemplars", "physdec.evolve.library.insights",
    "physdec.evolve.library.priors",
])
def test_every_evolve_module_imports(module):
    importlib.import_module(module)
