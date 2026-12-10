"""The retrieval library: what goes in, what comes out, and what never leaks."""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from physdec.evolve import guard
from physdec.evolve.library import Library, save_snapshot, snapshot_hash
from physdec.evolve.library import insights as ins
from physdec.evolve.library.exemplars import Exemplar, category_of, eligible, image_hash, retrieve
from physdec.evolve.library.priors import build_priors, prior_lines

ROOT = Path(__file__).resolve().parents[2]
CATS = ("chair", "lamp", "table")


@pytest.mark.parametrize("text, cat", [
    ("table lamp", "lamp"), ("office chair", "chair"), ("coffee table", "table"),
    ("speedboat", "watercraft"), ("flat-screen TV", "display"), ("three-seat sofas", "sofa"),
    ("chest of drawers", "cabinet"), ("sculpture", None), (None, None),
])
def test_the_analysis_category_is_read_from_its_head_noun(text, cat):
    assert category_of(text) == cat


def result(oid, cat, cd, pieces=1, ref=1, fall=False, support="free_standing"):
    return {"obj_id": oid, "category": cat, "chamfer": cd, "pieces": pieces, "pieces_ref": ref,
            "fall": fall, "support": support}


def test_only_clean_results_at_or_below_their_category_median_enter():
    # lamp median over all six results is 0.85
    rs = [result("a", "lamp", 1.0), result("b", "lamp", 2.0), result("c", "lamp", 3.0),
          result("d", "lamp", 0.5, pieces=2), result("e", "lamp", 0.6, fall=True),
          result("f", "lamp", 0.7, fall=True, support="wall_mounted"), result("g", "chair", 5.0),
          result("h", "chair", 6.0, pieces=3, ref=3)]
    assert sorted(r["obj_id"] for r in eligible(rs)) == ["f", "g"]
    assert [r["obj_id"] for r in eligible([result("h", "chair", 6.0, pieces=3, ref=3)])] == ["h"]


def entry(eid, cat, emb, hashes=()):
    return Exemplar(eid, cat, "free_standing", "", list(emb), {}, [], {}, list(hashes))


def test_retrieval_filters_by_category_ranks_by_cosine_and_never_returns_the_query_itself():
    es = [entry("near", "lamp", (1, 0)), entry("far", "lamp", (0, 1)), entry("chair", "chair", (1, 0)),
          entry("self", "lamp", (1, 0), hashes=("h1",))]
    q = np.array([1.0, 0.0])
    assert [e.id for e in retrieve(es, q, "lamp", 2, {"h1"})] == ["near", "far"]
    assert [e.id for e in retrieve(es, q, None, 1, {"h1"})] == ["near"]
    assert retrieve(es, q, "car", 1) == []


def rule(**kw):
    base = {"id": "ins_0001", "scope": {"category": "lamp", "part_role": "arm"},
            "when": "the photo shows a thin arm curving out of the base",
            "do": "build it from 3-4 thin tubes that overlap end to end", "why": "one thick block merges it with the shade"}
    base.update(kw)
    return ins.Insight.from_dict(base)


@pytest.mark.parametrize("change, reason", [
    ({}, None),
    ({"do": "copy 360d4f846b37b7fb5b9049c85f69b9b4 exactly"}, "mentions an object id"),
    ({"when": "this lamp has a curved arm"}, "points at one particular object"),
    ({"why": "in this run the arm broke off"}, "points at one particular object"),
    ({"when": "uprights that run up into the back reach the floor"}, None),
    ({"do": "put each extent on the local axis that lands on that object direction"}, None),
    ({"do": "lamps usually have a curved arm"}, "describes objects instead of saying what to do"),
    ({"do": "make arms that typically are thin"}, "describes objects instead of saying what to do"),
    ({"do": "usually split the arm into three tubes"}, None),
    ({"scope": {"category": "spaceship", "part_role": "arm"}}, "scope outside the known categories and roles"),
    ({"do": "x" * 400}, "too long"),
])
def test_the_text_filter(change, reason):
    assert ins.filter_reason(rule(**change), {"360d4f846b37b7fb5b9049c85f69b9b4"}, CATS) == reason


def test_operations_curate_the_list():
    ok = {"op": "ADD", "scope": {"category": "global", "part_role": "leg"}, "when": "legs reach the floor",
          "do": "give every leg the same bottom z", "why": "a short leg leaves the object rocking"}
    bad = {**ok, "when": "this chair has short legs"}
    cur, log = ins.apply_ops([], [ok, bad], ["p/r0->r1"], set(), CATS)
    assert [i.id for i in cur] == ["ins_0001"] and log[1]["result"].startswith("refused")
    cur, log = ins.apply_ops(cur, [{"op": "UPVOTE", "id": "ins_0001"}, {"op": "EDIT", "id": "ins_0001",
                                   "do": "give every floor-standing leg the same bottom z"},
                                   {"op": "DOWNVOTE", "id": "ins_9999"}, {"op": "MERGE"}], ["p/r1->r2"], set(), CATS)
    assert cur[0].weight == 2 and cur[0].do.startswith("give every floor-standing")
    assert cur[0].source_pairs == ["p/r0->r1", "p/r1->r2"]
    assert [e["result"] for e in log[2:]] == ["no such id", "unknown operation"]
    cur, _ = ins.apply_ops(cur, [{"op": "DOWNVOTE", "id": "ins_0001"}] * 3, [], set(), CATS)
    assert cur[0].weight == 0 and cur[0].status == "active"


def test_rules_are_chosen_by_scope_and_weight():
    rs = [rule(id="ins_0001", weight=1), rule(id="ins_0002", weight=5, scope={"category": "global", "part_role": "any"}),
          rule(id="ins_0003", weight=9, scope={"category": "chair", "part_role": "any"}),
          rule(id="ins_0004", weight=3, scope={"category": "lamp", "part_role": "shade"})]
    assert [i.id for i in ins.select(rs, "lamp", {"arm"}, 8)] == ["ins_0002", "ins_0001"]
    assert [i.id for i in ins.select(rs, "lamp", {"arm", "shade"}, 2)] == ["ins_0002", "ins_0004"]


def test_batches_group_by_category_and_type_and_split_large_groups():
    pairs = [{"category": "lamp", "type": "proportion", "score_delta": d, "pair": f"x/{d}"} for d in range(10)]
    pairs += [{"category": "lamp", "type": "grounding", "score_delta": 1, "pair": "y"}]
    out = ins.batches(pairs, max_pairs=8)
    assert [(c, t, len(ps)) for c, t, ps in out] == [("lamp", "grounding", 1), ("lamp", "proportion", 8),
                                                      ("lamp", "proportion", 2)]
    assert out[1][2][0]["score_delta"] == 9, "biggest gains first"


def test_priors_count_materials_by_role_and_answer_for_listed_parts_only():
    rs = [{"category": "lamp", "primitives": [{"name": "base", "material": "stone", "form": "solid"},
                                               {"name": "pole", "material": "metal", "form": "tube"},
                                               {"name": "shade", "material": "fabric", "form": "shell"}]},
          {"category": "lamp", "primitives": [{"name": "stand_base", "material": "metal", "form": "solid"},
                                               {"name": "base_plate", "material": "stone", "form": "solid"}]}]
    p = build_priors(rs)
    assert p["lamp"]["base"] == {"stone/solid": 2, "metal/solid": 1}
    lines, roles = prior_lines(p, "lamp", ["round_base", "lamp_shade", "mystery"], top_n=1)
    assert lines == ["- base: stone/solid", "- shade: fabric/shell"] and roles == ["base", "shade"]


class FixedEmbedder:
    def __call__(self, images):
        return np.tile([1.0, 0.0], (len(images), 1))


@pytest.fixture
def snapshot(tmp_path):
    prims = [{"name": "base", "size": [0.2, 0.2, 0.02], "position": [0, 0, 0.02], "material": "stone", "form": "solid"},
             {"name": "pole", "size": [0.02, 0.02, 0.4], "position": [0, 0, 0.42], "material": "metal", "form": "tube"}]
    exs = [entry("ex_a", "lamp", (1, 0)), entry("ex_b", "lamp", (0, 1))]
    for e in exs:
        e.primitives = prims
    rules = [rule(id=f"ins_{n:04d}", weight=n, scope={"category": "lamp", "part_role": "any"}) for n in range(1, 4)]
    priors = build_priors([{"category": "lamp", "primitives": prims}])
    thumbs = {e.id: Image.new("RGB", (32, 16), "white") for e in exs}
    d = save_snapshot(tmp_path / "library", exs, rules, priors, {"exemplar_k": 1, "max_insights": 8,
                                                                  "prior_top_n": 2, "max_chars": None}, thumbs)
    return d


def test_a_snapshot_is_named_by_its_content_and_loads_back(snapshot):
    assert snapshot.name == snapshot_hash(snapshot)
    lib = Library.load(snapshot, embedder=FixedEmbedder())
    assert lib.hash == snapshot.name and len(lib.exemplars) == 2 and len(lib.insights) == 3


def photos(tmp_path):
    paths = []
    for n in range(2):
        p = tmp_path / f"view{n}.png"
        Image.new("RGB", (16, 16), (n * 50, 0, 0)).save(p)
        paths.append(p)
    return paths


ANALYSIS = {"category": "floor lamp", "parts": [{"name": "base"}, {"name": "pole"}]}


def test_context_is_exemplar_then_insights_then_priors(snapshot, tmp_path):
    lib = Library.load(snapshot, embedder=FixedEmbedder())
    ctx = lib.context(ANALYSIS, photos(tmp_path))
    t = ctx.text
    assert t.index("Reference decomposition") < t.index(ins.HEADER) < t.index("Material priors")
    assert "When the photo shows a thin arm" in t
    assert ctx.retrieved["exemplars"] == ["ex_a"] and ctx.retrieved["insights"] == ["ins_0003", "ins_0002", "ins_0001"]
    assert ctx.retrieved["priors"] == ["base", "pole"] and len(ctx.images) == 1
    assert "ex_a" not in t, "entry ids never reach the prompt"


def test_over_the_cap_insights_go_first_then_exemplars(snapshot, tmp_path):
    lib = Library.load(snapshot, embedder=FixedEmbedder())
    full = lib.context(ANALYSIS, photos(tmp_path)).text
    lib.max_chars = len(full) - 1
    assert lib.context(ANALYSIS, photos(tmp_path)).retrieved["insights"] == ["ins_0003", "ins_0002"]
    lib.max_chars = 300
    ctx = lib.context(ANALYSIS, photos(tmp_path))
    assert ctx.retrieved["insights"] == [] and ctx.retrieved["exemplars"] == [] and ctx.images == ()
    assert "Material priors" in ctx.text


def test_an_object_in_the_library_does_not_retrieve_itself(snapshot, tmp_path):
    lib = Library.load(snapshot, embedder=FixedEmbedder())
    views = photos(tmp_path)
    lib.exemplars[0].image_hashes = [image_hash(views[0])]
    assert lib.context(ANALYSIS, views).retrieved["exemplars"] == ["ex_b"]


def test_usage_is_counted_per_entry(snapshot):
    lib = Library.load(snapshot, embedder=FixedEmbedder())
    lib.record({"exemplars": ["ex_a"], "insights": ["ins_0001"]}, -0.5)
    lib.record({"exemplars": ["ex_a"]}, -0.7)
    assert lib.usage_table()["ex_a"] == {"uses": 2, "mean_score": pytest.approx(-0.6)}


def test_serving_with_a_library_puts_it_in_the_propose_turn(snapshot, tmp_path):
    from physdec.evolve import prompt_blocks as pb
    from physdec.evolve import serve as S
    from physdec.llm import OfflineClient
    from physdec.viz import shape_reference_sheet

    shape_reference_sheet(cache=tmp_path / "shape_reference.png")
    lib = Library.load(snapshot, embedder=FixedEmbedder())
    res = S.serve(photos(tmp_path), pb.SEED_ROUND1, lib, S.ServeConfig(assets_dir=tmp_path),
                  client=OfflineClient())
    assert res.calls == 2 and res.retrieved["library"] == snapshot.name


def test_the_built_library_holds_no_test_object():
    for d in (ROOT / "library").glob("*/exemplars.json"):
        ids = [e["id"].removeprefix("ex_") for e in json.loads(d.read_text())]
        assert not guard.references(ids), d
        rules = json.loads((d.parent / "insights.json").read_text())
        assert not any(t in json.dumps(rules) for t in guard.TEST_IDS)
