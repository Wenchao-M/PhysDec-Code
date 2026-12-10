"""Asking for a decomposition and cleaning it up: the parts with no scoring in them.

These two steps used to live inside ``PrimitiveAgent``, which also imports the
Chamfer evaluator, the physics verifier and the renderer. Serving mode (two
calls, no feedback) needs exactly these two steps and must not pull in any of
that, so they live here and the agent calls them unchanged.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from .llm import LLMClient, LLMError, Turn, extract_json
from .superquadric import PrimitiveSet, merge_duplicates, recenter_and_scale


def ask_json(
    client: LLMClient,
    system: str,
    turns: list[Turn],
    expect: str,
    repair_attempts: int = 2,
    errors: list[str] | None = None,
) -> dict[str, Any]:
    """Call the model and parse JSON, giving it a chance to fix bad output.

    ``errors``, if given, collects one line per failed attempt.
    """
    attempt_turns = list(turns)
    last_error: Exception | None = None
    for attempt in range(repair_attempts + 1):
        raw = client.complete(system, attempt_turns)
        try:
            payload = extract_json(raw)
        except LLMError as exc:
            last_error = exc
            if errors is not None:
                errors.append(f"{expect} attempt {attempt + 1}: not valid JSON")
            attempt_turns = attempt_turns + [
                Turn("assistant", raw[:2000]),
                Turn("user", f"That was not valid JSON ({exc}). Reply with only the JSON object."),
            ]
            continue
        if not isinstance(payload, dict):
            payload = {"primitives": payload} if isinstance(payload, list) else {}
        if expect == "primitives" and not payload.get("primitives"):
            last_error = LLMError("response had no 'primitives' array")
            if errors is not None:
                errors.append(f"{expect} attempt {attempt + 1}: no 'primitives' array")
            attempt_turns = attempt_turns + [
                Turn("assistant", raw[:2000]),
                Turn("user", "Your JSON had no non-empty 'primitives' array. Send the full list."),
            ]
            continue
        return payload
    raise LLMError(f"could not get valid {expect} after {repair_attempts + 1} tries: {last_error}")


def to_primitive_set(
    payload: dict[str, Any],
    analysis: dict[str, Any],
    max_primitives: int,
    allow_families: bool = True,
    materials: bool = True,
    extended: bool = False,
) -> PrimitiveSet:
    """The model's primitives, post-processed: budget, de-duplication, normalisation."""
    ps = PrimitiveSet.from_dict(
        {
            "category": payload.get("category") or analysis.get("category") or "object",
            "notes": payload.get("reasoning", ""),
            "primitives": payload.get("primitives", []),
        }
    )
    if not extended:
        # Tapers, bends, tubes and rings are only described when offered; a
        # volunteered one becomes the nearest plain superquadric, and a ring the
        # one part that was written.
        ps.primitives = [replace(p.as_rigid(), array=None) for p in ps.primitives
                         if p.array is None or p.array[1] == 0]
    if not allow_families:
        # The prompt no longer describes the extra families, but a model that
        # has seen them before can still volunteer a "kind". Dropping it here
        # keeps the ablation honest instead of trusting the prompt to hold.
        ps.primitives = [replace(p, kind="ellipsoid") for p in ps.primitives]
    if not materials:
        # Same reasoning: without this a volunteered "material" would still
        # change what the drop test weighs.
        ps.primitives = [replace(p, material=None, form=None, color=None)
                         for p in ps.primitives]
    if ps.n_written > max_primitives:
        # Keep the largest; the prompt asked for a budget and this enforces it.
        # A ring is one written part, kept or dropped whole.
        units: dict[Any, list] = {}
        for p in ps.primitives:
            units.setdefault(p.array[0] if p.array else id(p), []).append(p)
        keep = sorted(units.values(), key=lambda u: -sum(p.volume() for p in u))[:max_primitives]
        ps.primitives = [p for u in keep for p in u]
    # Models are reliable about proportion and unreliable about absolute
    # scale, so normalise it away rather than spending refinement rounds
    # on it. The scoring IoU is scale-invariant, so this costs nothing.
    return recenter_and_scale(merge_duplicates(ps))
