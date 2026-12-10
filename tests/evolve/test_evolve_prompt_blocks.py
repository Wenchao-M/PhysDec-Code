"""Prompt blocks: S0 is today's prompt byte for byte, and evolution touches only its slots."""

import pytest

from physdec import prompts
from physdec.evolve import prompt_blocks as pb
from physdec.evolve.library import LibraryContext

ANALYSES = [
    {"category": "chair", "parts": [{"name": "leg", "count": 4}]},
    {},
    # an analysis that contains the budget sentinel and the anchor texts must not
    # confuse the assembly, which never string-replaces inside the analysis
    {"category": "x", "note": "987654321 unit scale.\n\nCarry each part's material"},
]

# Recorded on 2026-10-01. If this fails, a frozen block of prompts.py changed:
# that is a deliberate act, so update the constant in the same change.
PINNED = "f75a1cb8fa25388347180a9d51a7b00abdc1ab30ff9d788c41b4e3d5099bf6fb"
PINNED_SERVING = "b993f477cd95f361b2de6c661563fd343d5ad28967cab30c311096ae67fdc0ad"


@pytest.mark.parametrize("analysis", ANALYSES)
@pytest.mark.parametrize("budget", [14, 6])
def test_seed_current_reproduces_todays_prompts_byte_for_byte(analysis, budget):
    s0 = pb.assemble(pb.SEED_CURRENT, None)
    assert s0.system == prompts.system_prompt()
    assert s0.analyse == prompts.analyze_prompt()
    assert s0.propose(analysis, budget) == prompts.propose_prompt(analysis, budget)
    assert s0.propose_images == () and s0.retrieved is None


def test_the_frozen_hashes_are_pinned():
    assert pb.frozen_hash() == pb.frozen_hash("loop") == PINNED
    assert pb.frozen_hash("serving") == PINNED_SERVING


def test_round1_seed_adds_structure_before_the_selfcheck():
    s0, s1 = pb.assemble(pb.SEED_CURRENT), pb.assemble(pb.SEED_ROUND1)
    assert {k for k in pb.COMPONENTS if pb.SEED_ROUND1[k] != pb.SEED_CURRENT[k]} == \
        {"propose.structure", "analyse"}
    assert s1.system == s0.system
    p = s1.propose(ANALYSES[0], 14)
    assert p.index("Structure rules") < p.index("Before you commit")
    assert p.replace(pb.STRUCTURE_SEED + "\n\n", "") == s0.propose(ANALYSES[0], 14)


def test_the_serving_variant_drops_only_what_is_false_without_a_loop():
    loop = pb.assemble(pb.SEED_ROUND1, variant="loop")
    serving = pb.assemble(pb.SEED_ROUND1, variant="serving")
    # the four sentences and sections that only hold with critique rounds
    assert "View conventions for the renders" in loop.system
    assert "View conventions" not in serving.system and "# Output" in serving.system
    assert "Only 'free_standing' objects are checked" in loop.analyse
    assert "Only 'free_standing' objects are checked" not in serving.analyse
    assert "You will be shown a render of this" in loop.propose({}, 14)
    assert "You will be shown a render" not in serving.propose({}, 14)
    assert "silhouette score" not in pb.SEED_ROUND1["analyse"]
    assert "nothing downstream can correct it." in pb.SEED_ROUND1["analyse"]
    # and nothing else: the materials rules and the drop-test sentence stay
    for kept in ("# Materials", "The drop test weighs every part", "# Objective", "Budget: at most"):
        assert kept in serving.system + serving.propose({}, 14), kept
    # S0 is still today's prompt
    assert pb.assemble(pb.SEED_CURRENT).system == prompts.system_prompt()
    with pytest.raises(KeyError):
        pb.assemble(pb.SEED_ROUND1, variant="offline")


def test_components_change_only_their_own_slot_and_never_the_frozen_hash():
    before = pb.frozen_hash()
    c = {**pb.SEED_CURRENT, "propose.construction": "BUILD WELL.",
         "propose.selfcheck": "CHECK.", "analyse": "LOOK."}
    s = pb.assemble(c)
    s0 = pb.assemble(pb.SEED_CURRENT)
    assert "BUILD WELL." in s.system and pb.SEED_CURRENT["propose.construction"] not in s.system
    assert s.system.replace("BUILD WELL.", pb.SEED_CURRENT["propose.construction"]) == s0.system
    assert s.analyse.startswith("LOOK.\n\nReply with JSON")
    assert "CHECK.\n\nCarry each part" in s.propose({}, 14)
    assert pb.frozen_hash() == before


def test_stray_newlines_in_an_evolved_text_cannot_glue_blocks_together():
    s = pb.assemble({**pb.SEED_CURRENT, "analyse": "\n\nLOOK.\n\n\n", "propose.structure": "RULES.\n"})
    assert s.analyse.startswith("LOOK.\n\nReply with JSON")
    assert "unit scale.\n\nRULES.\n\nBefore you commit" in s.propose({}, 14)


def test_library_text_goes_after_structure_and_its_images_pass_through():
    ctx = LibraryContext(text="EXEMPLAR.", images=("img",), retrieved={"exemplars": ["e1"]})
    s = pb.assemble(pb.SEED_ROUND1, ctx)
    p = s.propose({}, 14)
    assert p.index("Structure rules") < p.index("EXEMPLAR.") < p.index("Before you commit")
    assert s.propose_images == ("img",) and s.retrieved == {"exemplars": ["e1"]}
    assert pb.assemble(pb.SEED_CURRENT, LibraryContext()).propose({}, 14) == \
        pb.assemble(pb.SEED_CURRENT).propose({}, 14), "an empty context changes nothing"


def test_assemble_rejects_missing_or_unknown_components():
    with pytest.raises(KeyError):
        pb.assemble({k: v for k, v in pb.SEED_CURRENT.items() if k != "analyse"})
    with pytest.raises(KeyError):
        pb.assemble({**pb.SEED_CURRENT, "propose.typo": ""})


def test_the_seeds_pass_the_frozen_term_guard_and_the_frozen_blocks_do_not():
    for name in pb.COMPONENTS:
        assert pb.frozen_violations(pb.SEED_ROUND1[name]) == [], name
    frozen = " ".join(pb.frozen_blocks().values())
    hits = pb.frozen_violations(frozen)
    assert len(hits) >= 6, f"the patterns should describe the frozen text, matched only {hits}"


@pytest.mark.parametrize("bad", [
    "+Z is up for every object.",
    "Sizes are half-extents, so halve them.",
    "A shade is a shell at 200 kg/m^3.",
    "e1 controls the profile along local Z.",
    "Screen-right is the object's left in the front view.",
    "Use hole = 3 for a ring.",
])
def test_redefining_a_frozen_term_is_caught(bad):
    assert pb.frozen_violations(bad)
