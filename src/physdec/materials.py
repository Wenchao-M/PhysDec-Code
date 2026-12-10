"""What each primitive is made of, for the simulator and for the renderer.

Until this existed every part weighed the same per unit volume -- MuJoCo's
default 1000 kg/m^3 -- so the drop test was judging a lamp whose shades were
solid lumps as heavy as its base. An arc floor lamp built that way falls over
however well its geometry matches the photo, because the real one only stands
thanks to a heavy base and a thin-walled arm and shade.

A part's weight is two choices from fixed menus, never a number the model
invents:

``material``
    One key from :data:`LIBRARY`. It fixes the look -- colour, procedural
    texture, shininess -- and which forms the part can take.
``form``
    How the material is built into the part: ``solid`` through, a ``tube``
    (a pole, an arm, a tubular frame), or a ``shell`` (a thin wall around air:
    a shade, a casing, a cabinet carcass, a tyre). Each material offers only
    the forms that make sense for it, and each form has ONE density, fixed
    here: the density of the part as modelled, air inside included.

Fixed densities are an approximation -- a real tube's wall share depends on its
radius -- but they keep every weight inspectable in one table, and the drop test
only needs the ratios between parts right to within a factor of two or three.

A part with no material falls back to :data:`DEFAULT_DENSITY`, which is exactly
what MuJoCo used before, so every earlier run simulates unchanged.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Sequence

# MuJoCo's own default. Parts with no material keep it, so older saved runs
# and SuperDec's output give the same verdict they always did.
DEFAULT_DENSITY = 1000.0

FORMS = ("solid", "tube", "shell")


@dataclass(frozen=True)
class Form:
    name: str  # one of FORMS
    density: float  # kg/m^3 of the part as modelled, air inside included
    uses: str  # for the prompt


@dataclass(frozen=True)
class Material:
    key: str
    forms: tuple[Form, ...]  # the first is the default when none is given
    color: tuple[float, float, float]  # default albedo, sRGB in [0, 1]
    pattern: str  # procedural texture family, see textures.py
    specular: float
    shininess: float
    metallic: float

    def form(self, name: str | None) -> Form:
        """The named form, or the closest one this material offers.

        A tube and a shell are both thin walls, so a material offering only
        one of them takes that one for the other; anything else falls back to
        the material's default rather than to a density it cannot have.
        """
        by_name = {f.name: f for f in self.forms}
        if name in by_name:
            return by_name[name]
        swap = {"tube": "shell", "shell": "tube"}.get(name or "")
        return by_name.get(swap, self.forms[0]) if swap else self.forms[0]


LIBRARY: dict[str, Material] = {
    m.key: m
    for m in (
        Material("metal", (
            Form("solid", 7800, "cast bases, bars, solid rods, hardware"),
            Form("tube", 1200, "poles, arms, tubular legs and frames"),
            Form("shell", 200, "metal shades, casings, car bodies, sheet panels"),
        ), (0.72, 0.73, 0.75), "brushed", 0.9, 60, 1.0),
        Material("wood", (
            Form("solid", 650, "legs, rails, planks, seats, tabletops"),
            Form("shell", 120, "cabinet carcasses, drawer boxes: boards around air"),
        ), (0.62, 0.43, 0.26), "wood", 0.18, 18, 0.0),
        Material("stone", (
            Form("solid", 2600, "marble, granite, concrete: bases, plinths, tops"),
        ), (0.86, 0.85, 0.82), "marble", 0.35, 40, 0.0),
        Material("glass", (
            Form("solid", 2500, "panes, screens, glass tabletops"),
            Form("shell", 300, "glass shades, vases, bottles"),
        ), (0.30, 0.38, 0.42), "glass", 1.0, 120, 0.0),
        Material("plastic", (
            Form("solid", 1100, "small moulded parts, plastic seats and plates"),
            Form("shell", 150, "casings, housings, monitor backs"),
        ), (0.86, 0.86, 0.84), "plastic", 0.35, 40, 0.0),
        Material("fabric", (
            Form("shell", 20, "lampshades, cloth stretched over a frame"),
        ), (0.80, 0.76, 0.68), "weave", 0.05, 6, 0.0),
        Material("upholstery", (
            Form("solid", 60, "fabric-covered foam: cushions, padded arms and backs"),
        ), (0.47, 0.49, 0.54), "weave", 0.05, 6, 0.0),
        Material("leather", (
            Form("solid", 90, "leather-covered foam: seats, cushions, padded arms"),
        ), (0.38, 0.23, 0.14), "leather", 0.30, 22, 0.0),
        Material("rubber", (
            Form("solid", 1200, "feet, bumpers, grips"),
            Form("shell", 300, "tyres"),
        ), (0.11, 0.11, 0.12), "rubber", 0.12, 10, 0.0),
        Material("ceramic", (
            Form("solid", 2300, "solid ceramic parts"),
            Form("shell", 400, "vases, pots, ceramic lamp bodies"),
        ), (0.93, 0.92, 0.90), "plastic", 0.60, 80, 0.0),
        Material("paper", (
            Form("shell", 10, "paper lampshades, lanterns"),
        ), (0.95, 0.92, 0.84), "paper", 0.03, 4, 0.0),
    )
}

# What a model tends to write instead of a library key. Mapping them keeps a
# reasonable answer from silently weighing 1000 kg/m^3.
SYNONYMS: dict[str, str] = {
    **dict.fromkeys(
        ("steel", "iron", "cast_iron", "aluminum", "aluminium", "chrome", "brass",
         "bronze", "copper", "stainless_steel", "metal_tube", "sheet_metal",
         "painted_metal", "wrought_iron", "tin", "zinc"), "metal"),
    **dict.fromkeys(
        ("oak", "pine", "walnut", "maple", "birch", "teak", "plywood", "mdf",
         "bamboo", "timber", "wooden", "wood_panel", "veneer", "rattan", "wicker"),
        "wood"),
    **dict.fromkeys(
        ("marble", "granite", "concrete", "cement", "terrazzo", "slate", "rock"),
        "stone"),
    **dict.fromkeys(("mirror", "crystal", "tempered_glass"), "glass"),
    **dict.fromkeys(
        ("acrylic", "abs", "polycarbonate", "vinyl", "resin", "fiberglass",
         "fibreglass", "polypropylene", "nylon", "pvc"), "plastic"),
    **dict.fromkeys(
        ("cloth", "textile", "linen", "canvas", "felt", "silk", "cotton"), "fabric"),
    **dict.fromkeys(
        ("foam", "cushion", "padding", "upholstered", "velvet", "padded_fabric"),
        "upholstery"),
    **dict.fromkeys(("faux_leather", "leatherette"), "leather"),
    **dict.fromkeys(("tire", "tyre", "silicone"), "rubber"),
    **dict.fromkeys(("porcelain", "clay", "terracotta", "earthenware",
                     "stoneware"), "ceramic"),
    **dict.fromkeys(("cardboard", "card", "rice_paper", "parchment"), "paper"),
}

FORM_SYNONYMS: dict[str, str] = {
    **dict.fromkeys(("solid", "filled", "cast", "padded", "massive", "bar", "rod"), "solid"),
    **dict.fromkeys(("tube", "tubular", "pipe", "hollow_tube"), "tube"),
    **dict.fromkeys(("shell", "hollow", "sheet", "panel", "thin_walled", "thin_wall",
                     "box", "casing"), "shell"),
}


def _slug(name: str) -> str:
    return re.sub(r"[\s\-]+", "_", name.strip().lower())


def canonical(name: Any) -> str | None:
    """The library key a model's material string refers to, or None."""
    if not isinstance(name, str):
        return None
    key = _slug(name)
    if key in LIBRARY:
        return key
    return SYNONYMS.get(key)


def canonical_form(name: Any) -> str | None:
    if not isinstance(name, str):
        return None
    return FORM_SYNONYMS.get(_slug(name))


def lookup(name: Any) -> Material | None:
    key = canonical(name)
    return LIBRARY[key] if key else None


def parse_color(value: Any) -> tuple[float, float, float] | None:
    """Accept '#rrggbb', '#rgb', or three numbers in [0, 1] or [0, 255]."""
    if value is None:
        return None
    if isinstance(value, str):
        h = value.strip().lstrip("#")
        if len(h) == 3:
            h = "".join(c * 2 for c in h)
        if len(h) != 6 or not re.fullmatch(r"[0-9a-fA-F]{6}", h):
            return None
        return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore[return-value]
    if isinstance(value, (list, tuple)) and len(value) == 3:
        try:
            vals = [float(v) for v in value]
        except (TypeError, ValueError):
            return None
        if max(vals) > 1.0:
            vals = [v / 255.0 for v in vals]
        return tuple(min(max(v, 0.0), 1.0) for v in vals)  # type: ignore[return-value]
    return None


def color_hex(rgb: Sequence[float]) -> str:
    return "#" + "".join(f"{int(round(min(max(c, 0.0), 1.0) * 255)):02x}" for c in rgb)


def resolved_form(material: str | None, form: str | None) -> Form | None:
    """The form a part actually gets, after defaults and substitutions."""
    m = lookup(material)
    return m.form(form) if m else None


def effective_density(p: Any) -> float:
    """kg/m^3 to give MuJoCo for this primitive (a Superquadric)."""
    f = resolved_form(getattr(p, "material", None), getattr(p, "form", None))
    return f.density if f else DEFAULT_DENSITY


def prompt_table() -> str:
    """The library as the model sees it, generated so it cannot drift."""
    rows = []
    for m in LIBRARY.values():
        rows.append(f'  "{m.key}"')
        for f in m.forms:
            rows.append(f'      "{f.name}"'.ljust(16) + f"{f.density:>5.0f} kg/m^3  {f.uses}")
    return "\n".join(rows)
