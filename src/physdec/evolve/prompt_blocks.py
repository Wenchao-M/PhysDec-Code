"""The serving prompt split into frozen blocks and evolvable components (M3).

Nothing here rewrites ``prompts.py``. The blocks are cut out of what it actually
renders, at fixed anchors that raise if the text moves, so ``prompts.py`` stays
the single source and ``assemble(SEED_CURRENT, None)`` reproduces today's round
0 byte for byte -- that reproduction is condition S0.

Frozen (never evolved): the coordinate frame, scale and placement, the 11
parameters, the four families, symmetry, the materials menu and its rules,
the view conventions, the output format, every JSON schema, and the propose
turn's framing (inputs, budget, frame reminder, material carry-over).

Evolvable components, each kept where today's text already sits:

``analyse``
    The analyse turn's instructions, before its schema.
``propose.construction``
    The body of the system prompt's ``# Objective`` section -- how parts are
    built out of primitives. It lives in the system prompt, which both calls
    share, because that is where it is today.
``propose.structure``
    New; empty in S0. Inserted into the propose turn just before the self-check.
``propose.selfcheck``
    The propose turn's "Before you commit, check three things" paragraph.

Retrieved library text, when there is any, goes after ``propose.structure``.

Two variants of the frozen blocks:

``loop``
    Today's text, byte for byte. Only S0 uses it.
``serving``
    The same with the sentences that are false when nothing comes after
    propose taken out: the system prompt's view-conventions section (it
    describes renders the model is never shown), the analyse schema's "only
    free_standing objects are checked", and propose's "you will be shown a
    render of this and get to correct it". ``SEED_ROUND1`` and every evolved
    candidate use it; ``SEED_ROUND1``'s analyse text drops its own such clause.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any

from .. import prompts
from .library import LibraryContext

COMPONENTS = ("analyse", "propose.construction", "propose.structure", "propose.selfcheck")
VARIANTS = ("loop", "serving", "loop_ext", "serving_ext")


def _cut_out(text: str, piece: str) -> str:
    """``text`` with ``piece`` removed; raises unless it occurs exactly once."""
    if text.count(piece) != 1:
        raise RuntimeError(f"expected {piece[:60]!r} exactly once; prompts.py changed")
    return text.replace(piece, "")


def _between(text: str, start: str, end: str) -> tuple[str, str, str]:
    """Split ``text`` into (up to and including ``start``, middle, from ``end`` on)."""
    i = text.find(start)
    if i < 0:
        raise RuntimeError(f"anchor {start!r} not found; prompts.py changed")
    i += len(start)
    j = text.find(end, i)
    if j < 0:
        raise RuntimeError(f"anchor {end!r} not found; prompts.py changed")
    return text[:i], text[i:j], text[j:]


# -- cut today's prompts ----------------------------------------------------------

# The propose turn embeds the analysis and the budget, so it is rendered once
# with sentinels and cut around them; nothing is ever string-replaced inside
# a real analysis.
_SENTINEL_ANALYSIS = {"__physdec_analysis_slot__": 0}
_SENTINEL_BUDGET = 987654321
_VIEWS_START = "\n\n# View conventions for the renders you will be shown"
_VIEWS_END = "\n\n# Output"


def _cut(extended: bool) -> dict[str, str]:
    """Today's prompts in pieces, for the agent's default configuration or, with
    ``extended``, its --extended-primitives one (tapers, bends, tubes, rings)."""
    sys_head, construction, sys_tail = _between(
        prompts.system_prompt(extended=extended), "# Objective\n", "\n\n# View conventions")
    analyse = prompts.analyze_prompt()
    k = analyse.find("Reply with JSON matching this schema")
    if k < 0:
        raise RuntimeError("analyse schema anchor not found; prompts.py changed")
    analyse_text, analyse_schema = analyse[:k], analyse[k:]
    if not (analyse_text.endswith("\n\n") and not analyse_text.endswith("\n\n\n")):
        raise RuntimeError("analyse instructions no longer end in one blank line; prompts.py changed")
    propose = prompts.propose_prompt(_SENTINEL_ANALYSIS, _SENTINEL_BUDGET, extended=extended)
    p_prefix, rest = propose.split(json.dumps(_SENTINEL_ANALYSIS, indent=2), 1)
    p_mid, rest = rest.split(str(_SENTINEL_BUDGET), 1)
    p_frame, selfcheck, p_tail = _between(rest, "unit scale.\n\n", "Carry each part's material")
    p_tail = "\n\n" + p_tail
    # The serving variant: the same with the sentences that are false when nothing comes after propose.
    v0 = sys_tail.find(_VIEWS_START)
    v1 = sys_tail.find(_VIEWS_END, v0 + 1)
    if v0 < 0 or v1 < 0:
        raise RuntimeError("view-conventions section not found; prompts.py changed")
    return {
        "system.head": sys_head, "construction": construction, "system.tail": sys_tail,
        "analyse.text": analyse_text, "analyse.schema": analyse_schema,
        "propose.prefix": p_prefix, "propose.mid": p_mid, "propose.frame": p_frame,
        "selfcheck": selfcheck.removesuffix("\n\n"), "propose.tail": p_tail,
        "serving.system.tail": sys_tail[:v0] + sys_tail[v1:],
        "serving.analyse.schema": _cut_out(
            analyse_schema, " Only 'free_standing' objects are checked for whether they stand up."),
        "serving.propose.tail": _cut_out(
            p_tail, "You will be shown a render of this and get to correct it, so commit to "
                    "your best reading now rather than hedging.\n\n"),
    }


_PLAIN, _EXT = _cut(False), _cut(True)
_ANALYSE_TEXT, _CONSTRUCTION, _SELFCHECK = _PLAIN["analyse.text"], _PLAIN["construction"], _PLAIN["selfcheck"]


def _frozen(c: dict[str, str], serving: bool) -> dict[str, str]:
    pre = "serving." if serving else ""
    return {"system.head": c["system.head"], "system.tail": c[pre + "system.tail"],
            "analyse.schema": c[pre + "analyse.schema"], "propose.tail": c[pre + "propose.tail"],
            "propose.prefix": c["propose.prefix"], "propose.mid": c["propose.mid"],
            "propose.frame": c["propose.frame"]}


# "_ext" variants are cut from the --extended-primitives prompts (round 2).
_FROZEN = {"loop": _frozen(_PLAIN, False), "serving": _frozen(_PLAIN, True),
           "loop_ext": _frozen(_EXT, False), "serving_ext": _frozen(_EXT, True)}
if _EXT["analyse.text"] != _ANALYSE_TEXT or _EXT["selfcheck"] != _SELFCHECK:
    raise RuntimeError("the extended prompts changed the analyse or self-check text; split them per variant")

# Components are stored without surrounding newlines; assemble() puts the
# separators back, so an evolved text can never glue itself onto a frozen block.
SEED_CURRENT: dict[str, str] = {
    "analyse": _ANALYSE_TEXT.rstrip("\n"),
    "propose.construction": _CONSTRUCTION,
    "propose.structure": "",
    "propose.selfcheck": _SELFCHECK,
}

# The first draft of the seed, with the global insights chosen after the first library build
# (ins_0003's last sentence in rule 1; ins_0035, ins_0017, ins_0021, ins_0044 as
# rules 5-8). Those insights are kept out of library retrieval (INSIGHTS_IN_SEED).
STRUCTURE_SEED = """\
Structure rules (apply before writing any primitive):
1. Every part must touch the main body. Connected parts should touch or slightly
   overlap at joints; a part that floats even slightly counts as a separate piece
   and is penalized. Faces that only meet and edges that only kiss do not count as
   connected: a connector must overlap every part it joins, even when you slim it
   to match the silhouette.
2. Free-standing objects rest on one ground plane. All parts meant to touch the
   floor (legs, base, wheels) must reach the same lowest z. Sibling parts with the
   same cross-section (e.g. four legs) must share the same bottom height.
3. Weight must sit over the footprint. Choose the real material and form first
   (a lampshade is usually a thin shell, a lamp pole a tube); only then adjust
   geometry. Never pick a material just to make the object stand.
4. Build thin, long, or branching structures (arms, frames, rails, tubes) from
   several thin primitives that overlap end to end, not from one thick block.
5. A ring, hoop or circle of arms around a central stem must overlap that stem:
   use a solid disc, or shrink a toroid's hole until its inner edge reaches the
   stem. Never leave the axis empty where the stem meets it.
6. For a rotated primitive, work out which object axis each of its local axes
   ends up on, and give each extent (a panel's thickness above all) to the local
   axis that lands on that direction.
7. Leave out any primitive that would sit almost entirely inside another; every
   part should cover some visible outer surface of its own.
8. Model only the object. A person or other reference object shown for scale
   gets no primitive."""

_ANALYSE_LOOP_CLAUSE = (
    "nothing downstream can: the render you will be shown is posed using the azimuth "
    "you give now, so a front-back flip produces a render that matches the photo just "
    "as well and the silhouette score cannot see it.")
if SEED_CURRENT["analyse"].count(_ANALYSE_LOOP_CLAUSE) != 1:
    raise RuntimeError("analyse loop clause not found; prompts.py changed")

SEED_ROUND1: dict[str, str] = {
    **SEED_CURRENT,
    "analyse": SEED_CURRENT["analyse"].replace(
        _ANALYSE_LOOP_CLAUSE, "nothing downstream can correct it."),
    "propose.structure": STRUCTURE_SEED,
}

# Round 2 runs with the extended primitives. Rules 4 and 5 of the round-1 seed
# told the model to chain short blocks along a curve and to stand a solid disc in
# for a ring of arms -- the two things tubes and rings now do directly (the
# chandelier: a disc per tier at Chamfer 3.85 against 1.99 for tube arms in rings).
_RULES_4_5 = """\
4. Build thin, long, or branching structures (arms, frames, rails, tubes) from
   several thin primitives that overlap end to end, not from one thick block.
5. A ring, hoop or circle of arms around a central stem must overlap that stem:
   use a solid disc, or shrink a toroid's hole until its inner edge reaches the
   stem. Never leave the axis empty where the stem meets it."""
_RULES_4_5_EXT = """\
4. Build thin, long, or branching structures (arms, frames, rails) as thin parts,
   never as one thick block: a curved slender part as ONE tube, a straight one as
   one thin primitive, each overlapping the part it joins.
5. Parts repeated evenly around a central stem (the arms and candles of a
   chandelier, the legs of a swivel base) are ONE written part with a repeat, in
   the real number of copies. Start each copy inside the stem so that every copy
   overlaps it; never leave the axis empty where the stem meets them."""
if STRUCTURE_SEED.count(_RULES_4_5) != 1:
    raise RuntimeError("structure seed rules 4-5 not found; edit _RULES_4_5 to match")
STRUCTURE_SEED_EXT = STRUCTURE_SEED.replace(_RULES_4_5, _RULES_4_5_EXT)

SEED_ROUND2: dict[str, str] = {
    **SEED_ROUND1,
    "propose.construction": _EXT["construction"],
    "propose.structure": STRUCTURE_SEED_EXT,
}
# What round 2 compares against: today's round 0, with the extended primitives.
SEED_CURRENT_EXT: dict[str, str] = {**SEED_CURRENT, "propose.construction": _EXT["construction"]}


# -- assembling -------------------------------------------------------------------


@dataclass(frozen=True)
class PromptSet:
    """The two calls' prompts. ``propose`` needs the analysis, so it is a method."""

    system: str
    analyse: str
    _propose_head: str  # everything before the analysis JSON
    _propose_mid: str  # between the analysis and the budget number
    _propose_body: str  # after the budget: frame, structure, library, self-check, tail
    propose_images: tuple = ()  # library images, attached after the photos and sheet
    retrieved: dict | None = None

    def propose(self, analysis: dict[str, Any], max_primitives: int) -> str:
        return (self._propose_head + json.dumps(analysis, indent=2) + self._propose_mid
                + str(max_primitives) + self._propose_body)


def assemble(components: dict[str, str], library_context: LibraryContext | None = None,
             variant: str = "loop") -> PromptSet:
    """The full prompts for one candidate. Unknown or missing components raise.

    ``variant="loop"`` is today's frozen text (S0); every round-1 candidate,
    seed included, is assembled with ``variant="serving"``.
    """
    missing = [c for c in COMPONENTS if c not in components]
    extra = [c for c in components if c not in COMPONENTS]
    if missing or extra:
        raise KeyError(f"components missing {missing}, unknown {extra}")
    if variant not in VARIANTS:
        raise KeyError(f"unknown variant {variant!r}; one of {VARIANTS}")
    frozen = _FROZEN[variant]
    inserts = [t.strip("\n") for t in (components["propose.structure"],
                                       library_context.text if library_context else "")
               if t.strip()]
    body = (frozen["propose.frame"] + "".join(t + "\n\n" for t in inserts)
            + components["propose.selfcheck"].strip("\n") + frozen["propose.tail"])
    return PromptSet(
        system=frozen["system.head"] + components["propose.construction"].strip("\n")
        + frozen["system.tail"],
        analyse=components["analyse"].strip("\n") + "\n\n" + frozen["analyse.schema"],
        _propose_head=frozen["propose.prefix"],
        _propose_mid=frozen["propose.mid"],
        _propose_body=body,
        propose_images=tuple(library_context.images) if library_context else (),
        retrieved=dict(library_context.retrieved) if library_context else None,
    )


def frozen_blocks(variant: str = "loop") -> dict[str, str]:
    return dict(_FROZEN[variant])


def is_extended(variant: str) -> bool:
    return variant.endswith("_ext")


def frozen_hash(variant: str = "loop") -> str:
    """Hash of every frozen block; changes only if prompts.py's frozen text changes."""
    h = hashlib.sha256()
    for name, text in sorted(frozen_blocks(variant).items()):
        h.update(name.encode() + b"\0" + text.encode() + b"\0")
    return h.hexdigest()


def components_hash(components: dict[str, str]) -> str:
    h = hashlib.sha256()
    for name in COMPONENTS:
        h.update(name.encode() + b"\0" + components.get(name, "").encode() + b"\0")
    return h.hexdigest()


# -- guarding evolved text (used by M8) ---------------------------------------------

# Key definitions that live in the frozen blocks. Evolved text must not restate
# or redefine any of them: the frame, half-extents, the exponent semantics, the
# view directions, the density menu, the normalisation.
FROZEN_TERMS: tuple[str, ...] = (
    r"\+[XYZ]\s+(?:is|=|means|points|faces)\b",
    r"\b[XYZ]-up\b",
    r"\bsemi-?ax[ie]s\b",
    r"\bhalf[- ]extents?\b",
    r"\bfull[- ](?:length|extents?)\b",
    r"\be[12]\s+(?:shapes|controls|governs|defines|owns)\b",
    r"\bkg\s*/\s*m",
    r"\bdensit(?:y|ies)\b",
    r"\bscreen-(?:right|left|up|down)\b",
    r"\b(?:hole|waist)\s*=\s*\d",
    r"\bradius\s+(?:of\s+)?0\.5\b",
    r"\bintrinsic\s+X-?Y-?Z\b",
)
_FROZEN_RE = [re.compile(p, re.IGNORECASE) for p in FROZEN_TERMS]


def frozen_violations(text: str) -> list[str]:
    """The FROZEN_TERMS patterns that ``text`` matches (empty means it passes)."""
    return [p.pattern for p in _FROZEN_RE if p.search(text)]
