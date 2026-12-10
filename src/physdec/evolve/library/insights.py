"""Insight library: short rules distilled from the teacher's corrections.

The correction pairs (``evolve.mining``) are grouped by (category, correction
type) and shown, batch by batch, to the reflection model together with the
current list; it answers with operations -- ADD a rule, EDIT one, UPVOTE or
DOWNVOTE one -- so the list is curated rather than appended to. Every rule that
comes back passes a text filter before it is kept: no object ids, nothing that
points at one particular object, and it must say what to do, not what such
objects look like. Round 1 keeps every surviving rule active.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field

from .priors import ROLE_RULES

ROLES = tuple(r for r, _ in ROLE_RULES)
OPS = ("ADD", "EDIT", "UPVOTE", "DOWNVOTE")
# Eight rules and an exemplar must fit under the propose turn's own length, so a
# rule is a sentence or two. The distillation prompt states these limits.
MAX_WHEN, MAX_DO, MAX_WHY = 150, 250, 150
_RATIONALE_CHARS = 1200
_REVIEW_CHARS = 500  # per changed criterion, both pieces of evidence

HEADER = "Lessons from earlier reconstructions (apply the ones that match your object):"

# Phrases that tie a rule to one object or one run rather than to a situation.
# "that" is left alone: in general rules it is a relative pronoun ("uprights that
# run up into the back") or points at a direction ("that object axis").
_INSTANCE = re.compile(
    r"\bthis (object|lamp|chair|sofa|couch|table|desk|bench|car|vehicle|boat|ship|vessel|cabinet|"
    r"monitor|display|example|instance|model|one|case|run|item)\b"
    r"|\bthe teacher\b|\bround \d|\br\d\s*->|\bin the photo of\b", re.I)
# A rule that describes how objects are rather than what to do about it.
_DESCRIPTIVE = re.compile(r"\b(usually|typically|often|tend to|generally) (has|have|is|are|look|looks|consist)", re.I)
_NOT_IMPERATIVE_START = {"the", "a", "an", "this", "these", "those", "it", "they", "there", "most",
                         "many", "some", "objects", "lamps", "chairs", "sofas", "tables", "benches",
                         "cars", "boats", "ships", "cabinets", "monitors", "displays"}


@dataclass
class Insight:
    id: str
    scope: dict  # {"category": "<category>|global", "part_role": "<role>|any"}
    when: str
    do: str
    why: str
    weight: int = 1
    status: str = "active"
    source_pairs: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Insight":
        return cls(**{k: d[k] for k in ("id", "scope", "when", "do", "why")},
                   weight=int(d.get("weight", 1)), status=d.get("status", "active"),
                   source_pairs=list(d.get("source_pairs", [])))

    def line(self) -> str:
        why = f" ({self.why.rstrip('.')})" if self.why else ""
        return f"- When {self.when.rstrip('.')}: {self.do.rstrip('.')}.{why}"


def instance_reason(text: str, forbidden_ids: set[str]) -> str | None:
    """Why ``text`` is tied to particular objects (an id, "this lamp"), or None."""
    low = text.lower()
    for oid in forbidden_ids:
        if oid.lower() in low or (len(oid) >= 8 and oid[:8].lower() in low):
            return "mentions an object id"
    if _INSTANCE.search(text):
        return "points at one particular object"
    return None


def filter_reason(ins: Insight, forbidden_ids: set[str], categories: tuple[str, ...]) -> str | None:
    """Why a rule must be dropped, or None if it may stay."""
    reason = instance_reason(" ".join((ins.when, ins.do, ins.why)), forbidden_ids)
    if reason:
        return reason
    if not ins.do.strip() or not ins.when.strip():
        return "missing when or do"
    first = re.split(r"\W+", ins.do.strip().lower(), maxsplit=1)[0]
    if first in _NOT_IMPERATIVE_START or _DESCRIPTIVE.search(ins.do):
        return "describes objects instead of saying what to do"
    if len(ins.when) > MAX_WHEN or len(ins.do) > MAX_DO or len(ins.why) > MAX_WHY:
        return "too long"
    cat, role = ins.scope.get("category"), ins.scope.get("part_role")
    if cat not in (*categories, "global") or role not in (*ROLES, "any"):
        return "scope outside the known categories and roles"
    return None


def apply_ops(insights: list[Insight], ops: list[dict], pair_ids: list[str], forbidden_ids: set[str],
              categories: tuple[str, ...]) -> tuple[list[Insight], list[dict]]:
    """Apply one batch of operations. Returns the new list and a log of what
    happened to each operation (applied, or why it was refused)."""
    by_id = {i.id: i for i in insights}
    next_n = 1 + max([int(i.id.split("_")[-1]) for i in insights] or [0])
    log = []
    for op in ops if isinstance(ops, list) else []:
        kind = str(op.get("op", "")).upper() if isinstance(op, dict) else ""
        if kind not in OPS:
            log.append({"op": op, "result": "unknown operation"})
            continue
        if kind == "ADD":
            ins = Insight(f"ins_{next_n:04d}", dict(op.get("scope") or {}), str(op.get("when", "")),
                          str(op.get("do", "")), str(op.get("why", "")), 1, "active", list(pair_ids))
            reason = filter_reason(ins, forbidden_ids, categories)
            if reason:
                log.append({"op": op, "result": f"refused: {reason}"})
                continue
            by_id[ins.id] = ins
            next_n += 1
            log.append({"op": op, "result": f"added {ins.id}"})
            continue
        target = by_id.get(str(op.get("id", "")))
        if target is None:
            log.append({"op": op, "result": "no such id"})
            continue
        if kind == "EDIT":
            edited = Insight(target.id, dict(op.get("scope") or target.scope), str(op.get("when", target.when)),
                             str(op.get("do", target.do)), str(op.get("why", target.why)), target.weight,
                             target.status, sorted(set(target.source_pairs) | set(pair_ids)))
            reason = filter_reason(edited, forbidden_ids, categories)
            if reason:
                log.append({"op": op, "result": f"refused: {reason}"})
                continue
            by_id[target.id] = edited
        elif kind == "UPVOTE":
            target.weight += 1
            target.source_pairs = sorted(set(target.source_pairs) | set(pair_ids))
        else:
            target.weight = max(0, target.weight - 1)
        log.append({"op": op, "result": "applied"})
    return list(by_id.values()), log


# -- distillation prompt --------------------------------------------------------------

SYSTEM = """\
You curate a short list of lessons for a model that rebuilds objects from photos \
as superquadric primitives in one shot, with no feedback. Each lesson must help on \
objects it has never seen. Reply with a single JSON object and nothing else.\
"""


def _review_line(review: dict) -> str:
    changed = "; ".join(c[:_REVIEW_CHARS] for c in review["changed"][:3]) or "no criterion changed"
    return (f"- a reviewer comparing the photos with renders of the result scored it "
            f"{review['before']:.0f} -> {review['after']:.0f}/100: {changed}\n")


def batch_prompt(category: str, fix_type: str, pairs: list[dict], insights: list[Insight],
                 base_rules: str = "") -> str:
    current = "\n".join(f"{i.id} [{i.scope.get('category')}/{i.scope.get('part_role')}, weight {i.weight}] "
                        f"when {i.when} | do {i.do} | why {i.why}" for i in insights) or "(empty)"
    shown = []
    for n, p in enumerate(pairs, 1):
        b, a = p["before"], p["after"]
        shown.append(
            f"Correction {n}\n"
            f"- before: Chamfer {b['chamfer']}, {b['pieces']} piece(s), parts just off the floor: "
            f"{', '.join(b['offground']) or 'none'}, fell: {b['fall']}, {b['n']} primitives\n"
            f"- after: Chamfer {a['chamfer']}, {a['pieces']} piece(s), parts just off the floor: "
            f"{', '.join(a['offground']) or 'none'}, fell: {a['fall']}, {a['n']} primitives\n"
            + (_review_line(p["review"]) if p.get("review") else "")
            + f"- what changed: {'; '.join(p['changes']) or 'small adjustments'}\n"
            f"- the reconstructor's own reasoning: {p['rationale'][:_RATIONALE_CHARS]}")
    if fix_type == "semantic":
        why = ("Each one left Chamfer about where it was but made the result clearly more like the "
               "photographed object to the reviewer -- a part added or reshaped, say -- without breaking anything.")
    else:
        why = "Each one made the result better without breaking anything."
    base = (f"\nThe model's prompt already contains these rules; do not add lessons that repeat them:\n"
            f"{base_rules.strip()}\n" if base_rules.strip() else "")
    return f"""\
Below are corrections a reconstructor made to its own {category} reconstructions after \
seeing feedback (true-surface Chamfer distance, connectivity, floor contact, a drop \
test). {why} They are of type "{fix_type}".

The model that will read the lessons gets no feedback: it sees the photos once and \
must get it right the first time. Turn what these corrections reveal into lessons it \
can apply up front.
{base}
Current lessons:
{current}

{chr(10).join(shown)}

Return operations on the list:
- {{"op": "ADD", "scope": {{"category": "{category}" or "global", "part_role": one of \
{list(ROLES)} or "any"}}, "when": "<visible situation in the photo>", "do": "<imperative \
instruction about the primitives>", "why": "<what goes wrong otherwise>"}}
- {{"op": "EDIT", "id": "...", ...fields to replace}}
- {{"op": "UPVOTE", "id": "..."}} when a correction confirms an existing lesson
- {{"op": "DOWNVOTE", "id": "..."}} when a correction contradicts one

Rules: a lesson says what to do and how, never what such objects look like. Never refer \
to a particular object, photo, run or round. Use "global" only when the lesson holds for \
every kind of object. Prefer UPVOTE or EDIT over adding a near-duplicate. Keep "when" \
under {MAX_WHEN} characters, "do" under {MAX_DO} and "why" under {MAX_WHY} -- one sentence \
each; longer lessons are discarded. Return at most 3 operations, or none if nothing \
generalises.

Reply with JSON: {{"operations": [...]}}"""


def batches(pairs: list[dict], max_pairs: int = 8) -> list[tuple[str, str, list[dict]]]:
    """(category, type, pairs) groups, large groups split into chunks."""
    groups: dict[tuple[str, str], list[dict]] = {}
    for p in pairs:
        groups.setdefault((p["category"], p["type"]), []).append(p)
    out = []
    for (cat, typ), ps in sorted(groups.items()):
        ps = sorted(ps, key=lambda p: -p["score_delta"])
        for i in range(0, len(ps), max_pairs):
            out.append((cat, typ, ps[i:i + max_pairs]))
    return out


# -- retrieval ------------------------------------------------------------------------


def select(insights: list[Insight], category: str | None, roles: set[str], max_n: int) -> list[Insight]:
    """Active rules for this category (or global) and these part roles, by weight."""
    pool = [i for i in insights if i.status == "active"
            and i.scope.get("category") in ("global", category)
            and i.scope.get("part_role") in ("any", *roles)]
    return sorted(pool, key=lambda i: (-i.weight, i.id))[:max_n]


def export_global(insights: list[Insight]) -> str:
    rows = [i for i in insights if i.scope.get("category") == "global"]
    lines = ["# Global insights (candidates for the `propose.structure` seed)", "",
             f"{len(rows)} insights, sorted by weight.", ""]
    for i in sorted(rows, key=lambda i: (-i.weight, i.id)):
        lines += [f"## {i.id} (weight {i.weight}, role {i.scope.get('part_role')})", "",
                  f"- when: {i.when}", f"- do: {i.do}", f"- why: {i.why}",
                  f"- source correction pairs: {len(i.source_pairs)}", ""]
    return "\n".join(lines)


def parse_reply(text: str) -> list[dict]:
    from ...llm import extract_json

    payload = extract_json(text)
    ops = payload.get("operations") if isinstance(payload, dict) else payload
    return ops if isinstance(ops, list) else []


def dumps(insights: list[Insight]) -> str:
    return json.dumps([i.to_dict() for i in insights], indent=1)
