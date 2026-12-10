"""Material priors by (category, part role).

The part-name -> role mapping lives here, ahead of the priors themselves,
because the evaluator's material audit (M5) and the priors (M7) must agree on
what counts as "the base" or "a leg". Names are split into tokens and read from
the head noun backwards ("back_left_leg" is a leg, "seat_back" a back); words in
``GENERIC`` decide only when nothing else in the name does. Anything unmatched
is "other".
"""

from __future__ import annotations

import re

# Within one word, order matters: "arm_rest" is an armrest before it is an arm.
ROLE_RULES: tuple[tuple[str, frozenset[str]], ...] = tuple(
    (role, frozenset(words.split())) for role, words in (
        ("shade", "shade lampshade globe bulb lantern"),
        ("wheel", "wheel wheels tyre tire tyres tires caster castor"),
        ("screen", "screen display monitor"),
        ("armrest", "armrest armrests"),
        ("back", "back backrest backboard headboard"),
        ("seat", "seat cushion saddle"),
        ("base", "base plinth pedestal footplate"),
        ("leg", "leg legs foot feet"),
        ("pole", "pole stem post column rod neck stalk shaft stand upright"),
        ("arm", "arm arms boom bracket"),
        ("top", "top tabletop desktop worktop surface slab lid"),
        ("door", "door doors"),
        ("drawer", "drawer drawers"),
        ("shelf", "shelf shelves"),
        ("frame", "frame rail rails stretcher apron rung ring rim"),
        ("hull", "hull deck keel"),
        ("mast", "mast sail"),
        ("speaker", "speaker speakers"),
        # the four categories round 2 adds (airplane, rifle, loudspeaker, telephone)
        ("wing", "wing wings winglet"),
        ("fuselage", "fuselage"),
        ("tail", "tail tailplane fin rudder stabilizer stabiliser elevator empennage"),
        ("engine", "engine engines nacelle propeller propellers turbine rotor"),
        ("barrel", "barrel muzzle"),
        ("stock", "stock buttstock"),
        ("scope", "scope sight optic"),
        ("magazine", "magazine"),
        ("driver", "driver woofer tweeter subwoofer"),
        ("keypad", "keypad keyboard buttons"),
        ("body", "body carcass case casing housing chassis box cabin"),
    )
)


# Words that name a shape or a position more than a role: "back_cushion" is a
# back, "front_top_rail" a frame rail, "seat_bracket" part of the seat.
GENERIC = frozenset(
    "cushion box rail rails apron frame body housing casing case carcass chassis cabin "
    "bracket top rim ring rung stretcher surface slab".split())


def tokens(name: str) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9]+", str(name).lower()) if t]


def _rule(words: set[str]) -> str | None:
    for role, vocab in ROLE_RULES:
        if words & vocab:
            return role
    return None


def role_of(name: str) -> str:
    toks = tokens(name)
    spots = [{t} | ({toks[i - 1] + t} if i else set()) for i, t in enumerate(toks)]  # arm_rest -> armrest
    for specific in (True, False):
        for words in reversed(spots):
            role = _rule({w for w in words if (w not in GENERIC) == specific})
            if role:
                return role
    return "other"


# -- the priors ---------------------------------------------------------------------

NOTE = "When the photo shows the material, follow the photo."


def build_priors(results: list[dict]) -> dict[str, dict[str, dict[str, int]]]:
    """(category, role) -> {"material/form": count} over the given results.

    ``results``: dicts with ``category`` and ``primitives`` (each with name,
    material, form). The caller passes only physically clean, human-checked ones.
    """
    from ...materials import resolved_form

    out: dict[str, dict[str, dict[str, int]]] = {}
    for r in results:
        for p in r["primitives"]:
            role = role_of(p.get("name", ""))
            if role == "other" or not p.get("material"):
                continue
            f = resolved_form(p["material"], p.get("form"))
            key = f"{p['material']}/{f.name if f else ''}"
            counts = out.setdefault(r["category"], {}).setdefault(role, {})
            counts[key] = counts.get(key, 0) + 1
    return out


def prior_lines(priors: dict, category: str | None, part_names: list[str], top_n: int) -> tuple[list[str], list[str]]:
    """One line per role the analysis lists, with that role's top materials.
    Returns the lines and the roles they cover."""
    table = priors.get(category or "", {})
    lines, roles = [], []
    for name in part_names:
        role = role_of(name)
        if role in roles or role not in table:
            continue
        top = sorted(table[role].items(), key=lambda kv: (-kv[1], kv[0]))[:top_n]
        lines.append(f"- {role}: " + ", ".join(k for k, _ in top))
        roles.append(role)
    return lines, roles
