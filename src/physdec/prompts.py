"""Prompts for the analyse -> propose -> critique -> refine loop.

Everything the model needs to place a superquadric correctly lives in
:data:`SYSTEM`: the canonical object frame, the meaning of each of the 11
parameters, and the exact view conventions used by the renders it will be shown.
Getting the frame conventions wrong is the single biggest failure mode, so they
are stated once, here, and every stage inherits them.

The view-convention block is verified against the renderer by
``tests/test_conventions.py`` -- an earlier revision described ``front`` and
``left`` mirrored, which silently flipped every left/right part assignment.
"""

from __future__ import annotations

import json
from typing import Any

from .materials import prompt_table

_MATERIALS_DROP_TEST = (
    "The drop test weighs every part by its material and form, so the same\n"
    "shapes can stand or fall depending on what they are made of. Choose what\n"
    "the object is actually made of, never whatever would make it stand.\n"
)

SYSTEM = """\
You decompose objects into a small set of superquadric primitives, the \
representation used by SuperDec (Fedele et al., ICCV 2025). You see one photo \
or rendering of an object and infer its full 3D shape as primitives.

# Canonical object frame
All coordinates are in the object's own frame, never the camera's.
- +Z is UP (the direction the object's top faces).
- +X is FRONT (the direction the object faces; for a chair, where a sitter's
  knees point; for a car, the windshield side; for a sofa, the open side).
- +Y is the object's LEFT. Right-handed: X cross Y = Z.

# Scale and placement
Work at roughly unit scale: centre the object near the origin and let its
longest dimension span about 1.0, so coordinates land in [-0.5, 0.5]. Only the
RELATIVE proportions of your parts matter -- the pipeline recentres your output
and rescales it into a sphere of radius 0.5 (SuperDec's normalisation) before
rendering, so a uniformly-too-small or off-centre answer costs you nothing.
Getting one part's size wrong RELATIVE to the others does cost you.

# A superquadric
Each primitive has 11 numbers:
- "size": [sx, sy, sz] -- SEMI-axes, i.e. HALF-extents along the primitive's own
  local X/Y/Z before rotation. A plank 0.40 long, 0.30 wide and 0.05 thick is
  size [0.20, 0.15, 0.025]. Halve every dimension you measure. This is the most
  common mistake by a wide margin.
- "shape": [e1, e2] -- roundness exponents in [0.1, 1.9]. Both are defined
  about the primitive's OWN LOCAL AXES, before rotation.
  e2 shapes the cross-section in the primitive's local XY plane:
    0.1 square, 0.5 rounded-square, 1.0 circular, >1.2 pinched/concave.
  e1 shapes the profile along the primitive's local Z:
    0.1 flat top and bottom with straight sides, 0.5 softly rounded edges,
    1.0 elliptical, >1.2 tapering to a point at each end.
  So: [0.1, 0.1] cuboid; [0.1, 1.0] cylinder; [1.0, 1.0] ellipsoid;
  [0.3, 0.3] rounded box; [1.4, 1.0] a spindle / double cone.
  Prefer exponents near 0.1-0.3 for man-made flat-sided parts.
  Watch which exponent owns the outline you care about. For a flat blade --
  a tail fin, a lamp's upright, a chair's splat -- the shape you actually see
  is the one in the chord-by-height plane, and that is governed by e1, not e2.
  A fin at [0.15, 0.6] keeps full chord all the way to the tip; the same fin at
  [0.9, 0.6] tapers to about a third of its chord. Changing e2 there only
  thickens or thins the aerofoil section and does nothing to the profile.
- "rotation_deg": [rx, ry, rz] -- intrinsic X-Y-Z Euler angles in degrees,
  right-handed, applied about the primitive's own centre before translating it.
  Worked examples, so you get the signs right:
    a chair backrest reclined 15 deg away from the sitter is [0, -15, 0];
    a wing swept 25 deg aft on the object's LEFT (+Y) side is [0, 0, 25];
    a tube whose axis must run along the object's X (a fuselage, an axle, a
    horizontal rail) is [0, 90, 0] TOGETHER WITH size [r, r, half_length].
  That last case matters, and it is the easiest way to wreck an answer. A tube
  is always built along its local Z, so its length always goes in size[2], and
  the rotation is what swings that axis onto the object's X. Do not ALSO put
  the length in size[0]: [0.48, 0.06, 0.06] with ry=90 is a long part rotated
  until it points straight DOWN, which is how a fuselage ends up standing on
  its nose. Write [0.06, 0.06, 0.48] with ry=90 instead. The same goes for
  ry=-90 and for rx=+-90 about the object's Y.
  Leave [0, 0, 0] only when the part's local axes really do line up with the
  object's, which is true of most boxy parts.
- "position": [x, y, z] -- the primitive's CENTRE in the object frame.
- "name": a short semantic label, e.g. "seat", "front_left_leg", "left_wing".

# Shape families (optional "kind")
Barr defines four superquadric families. Omit "kind" and you get the default,
which is the right answer for the large majority of parts. Reach for another
family only when the default genuinely cannot express the part.

- "kind": "ellipsoid" (default). Everything above applies to it. Solid, convex,
  no hole. Use it unless one of the cases below is clearly true.
- "kind": "toroid" -- adds "hole": a number from 1 to 8. A ring, a tube open
  end to end, a hollow shell seen through. USE THIS WHEN THE PART HAS A HOLE
  YOU COULD PUT YOUR HAND THROUGH: a boat hull's open cockpit, a mug or basket
  interior, a wheel rim, a handle, an armrest loop, the open frame of a chair
  back. hole = 1 pinches the opening shut, 2 gives an opening about a third of
  the width, 4 makes the wall thin and the opening wide. The hole always runs
  along the primitive's local Z, so rotate it the same way you would a tube.
- "kind": "hyperboloid1" -- adds "waist": 0.05 to 0.95, the middle radius as a
  fraction of the end radius. Narrow in the middle, flared at both ends, along
  local Z. Use for a shape whose sides curve INWARD: a table pedestal, a wine
  glass stem, an hourglass, a spool, a waisted vase. waist 0.8 is a slight
  pinch, 0.3 is a pronounced hourglass. Note an ellipsoid with e1 > 1.2 tapers
  to points at the ends, which is the opposite shape; do not confuse them.
- "kind": "hyperboloid2" -- also takes "waist". Two separate flared caps facing
  away from each other. This is almost never a single object part. Do not use
  it unless the part really is two disjoint opposed shells.

Two rules that do not change between families. "size" is always the half-extent
of the part's bounding box, so a ring 0.40 across and 0.10 tall is still
size [0.20, 0.20, 0.05]. And e1/e2 still control roundness, so a toroid with
e2 = 0.2 is a rectangular ring rather than a round one.

Do not reach for an exotic family to win detail. A hole that you could not put
a finger through is not a hole, it is a dent, and a plain ellipsoid describes
it better and more cheaply.

# Symmetry
Most objects are bilaterally symmetric about the XZ plane. To mirror a part
from the object's left to its right:
  negate position y; negate rotation rx and rz; KEEP rotation ry; keep size and
  shape identical.
Negating y alone is wrong for any rotated part -- it would turn a wing swept
aft into one swept forward.

# Materials
Give every primitive a "material" and a "form" from this menu. Each material
lists only the forms it can take, and each form has a fixed weight per volume;
you choose options, you never write a weight.
""" + prompt_table() + """
- "material": what the part is made of. Read it off the photo and off what
  objects like this are made of: a chrome tube is metal, a turned leg is wood,
  a sofa's cushions are upholstery, a monitor's casing is plastic.
- "form": how that material is built into the part. "solid" if it is solid
  through; "tube" for a pole, an arm or a tubular frame; "shell" for a thin
  wall around air -- a shade, a casing, a cabinet carcass, a car body, a vase.
  It changes what the part weighs, never how it is drawn: every primitive is
  still rendered and scored as a solid.
- "color": the part's dominant colour in the photo as "#rrggbb". Optional.
Mirrored twins share a material and form, like they share a size.
""" + _MATERIALS_DROP_TEST + """
# Objective
Reproduce the object's geometry with AS FEW primitives as possible; SuperDec
optimises exactly this accuracy/compactness trade-off. Concretely:
- One primitive per functional part. Do not tile a flat surface with several
  boxes when one flatter box will do.
- Do not stack primitives redundantly on the same volume. Interpenetration
  AT JOINTS is expected and not penalised: a wing root belongs inside the
  fuselage, a leg's top belongs inside the seat. Overlap two primitives only
  where the real parts actually meet.
- DO represent parts that are hidden or occluded in the photo. You are
  reconstructing the object, not the visible pixels: a chair photographed from
  the front still has four legs. But do not add parts the object does not have
  -- an airborne aircraft with the gear up has no landing gear.
- A superquadric cannot taper asymmetrically: raising e1 to round off one end
  rounds off the other and narrows the waist at the same time. For a tapered
  part (a wing, a lamp shade, a chair back that widens upward) fit the mean
  cross-section and keep e1 low; only spend a second primitive if the taper is
  extreme. Do not fight the taper with exponents -- you will lose width to get
  a rounded end.
- Where a moulded shell flows continuously from one part into another (a seat
  into its back, a fuselage into its tail cone) split it at the point of
  maximum curvature, the visual "corner", and let the two primitives
  interpenetrate through the fillet.

# View conventions for the renders you will be shown
Renders are coloured per primitive on a white background. The canonical three
are orthographic; "match" is perspective. These directions are exact -- reason
from them rather than from intuition, and note that "front" shows you a
mirror-image left/right because you are facing the object.
- "front": camera on +X, looking back toward the origin. Screen-right is +Y,
  the object's LEFT. Screen-up is +Z.
- "left": camera on +Y, looking toward the origin; you see the object's left
  flank. Screen-right is -X, the object's BACK -- so the object faces
  screen-LEFT. Screen-up is +Z.
- "top": camera above on +Z, looking down. Screen-right is -Y, the object's
  RIGHT. Screen-up is +X, so the object faces screen-UP.
- "three-quarter": azimuth 35 deg, elevation 20 deg. A front-left-above view:
  the front faces slightly screen-left, the object's left side toward
  screen-right.
- "match": posed to match the input photo using your camera estimate.

# Output
Always reply with a single JSON object and nothing else. No prose outside it,
no markdown fence needed.\
"""


ANALYZE_SCHEMA: dict[str, Any] = {
    "category": "string, short noun for the object, e.g. 'chair'",
    "camera": {
        "azimuth_deg": "number. Where the photo was taken from, about the +Z "
        "axis. 0 = dead-on the object's front (+X). 90 = looking at the "
        "object's LEFT flank (+Y). 180 = behind it. -90 = its RIGHT flank. "
        "A front-left-above view like the reference is about +35.",
        "elevation_deg": "number. 0 = level with the object's centre, "
        "positive = camera above looking down, negative = below looking up.",
        "roll_deg": "number. In-plane camera tilt, 0 if the object's up axis "
        "runs straight up the image. Positive rolls the object clockwise "
        "on screen.",
        "confidence": "number 0-1: your probability that azimuth is within 30 deg.",
    },
    "up_axis_note": "string, how you identified which way is up in the photo",
    "support": "string, how this object is held up in normal use. One of "
    "'free_standing' (it rests on a floor by itself: a chair, a table, a "
    "cabinet, a car), 'wall_mounted' (it is fixed to a wall: a sconce, a "
    "picture, a wall-hung screen), 'lies_flat' (it normally rests on its side "
    "or back: a phone, a book, a remote), 'handheld' (it is carried or held: a "
    "rifle, a bottle, a tool), or 'airborne_or_afloat' (an aircraft in flight, "
    "a boat). Answer for the object in general, NOT for the pose in this photo. "
    "Only 'free_standing' objects are checked for whether they stand up.",
    "symmetry": "string, one of 'bilateral_xz', 'radial_z', 'none'",
    "proportions": {
        "extent_x": "number, front-to-back depth, relative to the largest of the three",
        "extent_y": "number, left-to-right width, relative to the largest of the three",
        "extent_z": "number, bottom-to-top height, relative to the largest of the three",
    },
    "parts": [
        {
            "name": "string, short label",
            "description": "string, what it looks like and roughly where it sits",
            "count": "integer, how many instances (4 for chair legs). Each "
            "instance becomes its own primitive in the next step.",
            "visible": "boolean, false only if EVERY instance is hidden in this "
            "view and you are inferring the part entirely",
            "material": "string, one of the material keys in the system prompt",
            "form": "string, 'solid', 'tube' or 'shell', from those its material offers",
        }
    ],
}


_FAMILIES_HEADING = '# Shape families (optional "kind")'
_FAMILIES_NEXT = "# Symmetry"
_MATERIALS_HEADING = "# Materials"
_MATERIALS_NEXT = "# Objective"

# Offered only with extended=True (the --extended-primitives runs).
_EXTENDED = """\
# Tapering, bending, tubes and rings (optional)
Four extras for parts a plain superquadric fits badly. Leave them out and the
part is exactly as before.
- "taper": [t1, t2], each from -0.9 to 0.9. The part narrows or widens
  linearly along its "deform_axis" (local z unless you say otherwise). At the
  +end of that axis the other two half-extents are multiplied by (1 + t), at
  the -end by (1 - t); "size" is the size at the middle. t1 acts on the first
  of the other two local axes and t2 on the second, in x, y, z order -- for the
  default z axis, t1 on x and t2 on y. A lamp shade 0.32 across at the bottom
  and 0.20 at the top is size [0.13, 0.13, h] with taper [-0.23, -0.23]. A leg
  that thins toward the floor has a POSITIVE taper, because its wide end is
  the +z end. Use it for shades, tapered legs, a car's nose, a boat's bow, a
  backrest that widens upward.
- "bend_deg": 0 to 180, with "bend_dir_deg". The deform axis curves into a
  circular arc that turns through bend_deg over the part's whole length, and
  both ends swing toward the side bend_dir_deg names: an angle in the plane of
  the other two local axes, from the first toward the second (for the default
  z axis, 0 is toward local +x and 90 toward local +y). Use it for a curved
  bench seat or backrest, a bowed arm, a crescent, a banana-shaped part.
- "deform_axis": "x", "y" or "z" (default "z"): the local axis taper and bend
  act along. Use the part's long axis, so a long horizontal seat with size
  [0.10, 0.50, 0.03] that curves around a sitter has "deform_axis": "y".
- A tube: "kind": "tube" with "spine", four points [x, y, z] in the object
  frame -- the start, two control points and the end of a smooth curve (a
  cubic Bezier: it passes through the first and last points and is pulled
  toward the middle two; four points on a straight line make a straight
  tube). "profile": [a, b], the half-thickness of its cross-section (a
  measured upward, or along x for an upright tube; b across), and
  "roundness" from 0.1 to 1.9 (1.0 round, 0.1 square). An optional "taper":
  [t] scales the cross-section by (1 + t) at the end and (1 - t) at the
  start. A tube takes no "size", "shape", "rotation_deg" or "position". Use
  it for a curved or bent slender part -- a lamp's arm, a bent-tube chair
  frame, a handle, a curved rail or armrest, a cable -- as ONE primitive
  instead of a chain of short ones, so it cannot come apart at the joints.
  For a straight slender part a normal primitive is still the simpler answer.
- "repeat": {"count": n, "center": [x, y]} on any part, tubes included: n
  identical copies spaced evenly around the vertical axis through (x, y) in
  the object frame (default [0, 0]). Write copy 1 exactly where it sits; copy
  k is copy 1 turned by (k - 1) x 360/n degrees about that axis. The whole ring
  counts as ONE part toward the budget. Use it for parts repeated around a
  centre -- the arms and candles of a chandelier, the five legs of an office
  chair's base, the blades of a ceiling fan, the feet of a pedestal -- and
  count them in the photos rather than writing fewer to save parts. Copies
  that are not evenly spaced, or not around a vertical axis, are written out
  one by one as usual.

"""

_TAPER_BULLET = (
    "- A superquadric cannot taper asymmetrically: raising e1 to round off one end\n"
    "  rounds off the other and narrows the waist at the same time. For a tapered\n"
    "  part (a wing, a lamp shade, a chair back that widens upward) fit the mean\n"
    "  cross-section and keep e1 low; only spend a second primitive if the taper is\n"
    "  extreme. Do not fight the taper with exponents -- you will lose width to get\n"
    "  a rounded end.\n"
)
_TAPER_BULLET_EXTENDED = (
    "- Do not fight a taper or a curve with exponents -- raising e1 rounds off both\n"
    "  ends and narrows the waist. Give a tapered part a \"taper\" and a curved one a\n"
    "  \"bend_deg\", or make a curved slender part a tube.\n"
)


def _cut(text: str, heading: str, next_heading: str) -> str:
    head, _, rest = text.partition(heading)
    if not rest:
        raise RuntimeError(f"{heading!r} block not found; the prompt was edited")
    _, _, tail = rest.partition(next_heading)
    return head + next_heading + tail


def system_prompt(
    allow_families: bool = True, materials: bool = True, physics_feedback: bool = True,
    extended: bool = False,
) -> str:
    """The system prompt, with optional blocks removed for ablations.

    Restricting the model to superellipsoids is what SuperDec does, so being able
    to switch the families off is the only way to attribute a change in score to
    them rather than to the model having a different day. Materials come out
    the same way, and without physics feedback the model is not told that the
    drop test weighs anything.
    """
    text = SYSTEM
    if not allow_families:
        text = _cut(text, _FAMILIES_HEADING, _FAMILIES_NEXT)
    if not materials:
        text = _cut(text, _MATERIALS_HEADING, _MATERIALS_NEXT)
    elif not physics_feedback:
        if _MATERIALS_DROP_TEST not in text:
            raise RuntimeError("drop-test paragraph not found; the prompt was edited")
        text = text.replace(_MATERIALS_DROP_TEST, "")
    if extended:
        if _TAPER_BULLET not in text or _FAMILIES_NEXT not in text:
            raise RuntimeError("taper bullet or symmetry heading not found; the prompt was edited")
        text = text.replace(_TAPER_BULLET, _TAPER_BULLET_EXTENDED)
        text = text.replace(_FAMILIES_NEXT, _EXTENDED + _FAMILIES_NEXT, 1)
    return text


PRIMITIVE_SCHEMA: dict[str, Any] = {
    "category": "string, short noun for the object",
    "reasoning": "string, 2-4 sentences on how you placed the parts and chose exponents",
    "primitives": [
        {
            "name": "string label for this part",
            "size": "[sx, sy, sz] half-extents",
            "shape": "[e1, e2] in [0.1, 1.9]",
            "rotation_deg": "[rx, ry, rz] degrees",
            "position": "[x, y, z] centre",
            "kind": "OPTIONAL, omit for a normal solid part. One of "
            "'toroid' (then give 'hole': 1-8) for a part with a hole through "
            "it, or 'hyperboloid1' (then give 'waist': 0.05-0.95) for a part "
            "pinched in the middle.",
            "material": "one of the material keys in the system prompt",
            "form": "'solid', 'tube' or 'shell', one its material offers",
            "color": "OPTIONAL '#rrggbb', the part's colour in the photo",
        }
    ],
}

_MATERIAL_FIELDS = ("material", "form", "color")


_EXTENDED_FIELDS = {
    "taper": "OPTIONAL [t1, t2] in [-0.9, 0.9]: wider (+) or narrower (-) toward the + end of deform_axis",
    "bend_deg": "OPTIONAL 0-180: curve the deform axis into an arc; then also give bend_dir_deg",
    "bend_dir_deg": "OPTIONAL degrees: which way both ends curve (see the system prompt)",
    "deform_axis": "OPTIONAL 'x', 'y' or 'z' (default 'z'): the axis taper and bend act along",
    "repeat": "OPTIONAL {\"count\": n, \"center\": [x, y]}: n copies evenly around the vertical axis "
              "through (x, y); counts as one part",
}
_TUBE_ENTRY = {
    "name": "string label",
    "kind": "'tube'",
    "spine": "[[x, y, z] x 4] object frame: start, two control points, end",
    "profile": "[a, b] cross-section half-thickness",
    "roundness": "0.1-1.9",
    "taper": "OPTIONAL [t]: cross-section (1 + t) at the end, (1 - t) at the start",
    "repeat": _EXTENDED_FIELDS["repeat"],
}


def primitive_schema(materials: bool = True, extended: bool = False) -> dict[str, Any]:
    if materials and not extended:
        return PRIMITIVE_SCHEMA
    entry = {k: v for k, v in PRIMITIVE_SCHEMA["primitives"][0].items()
             if materials or k not in _MATERIAL_FIELDS}
    if not extended:
        return {**PRIMITIVE_SCHEMA, "primitives": [entry]}
    entry = {**entry, **_EXTENDED_FIELDS}
    entry["kind"] = entry["kind"].replace(
        "pinched in the middle.", "pinched in the middle, or 'tube' -- a tube is written "
        "differently, as in the second entry below.")
    tube = {**_TUBE_ENTRY, **({k: entry[k] for k in _MATERIAL_FIELDS} if materials else {})}
    return {**PRIMITIVE_SCHEMA, "primitives": [entry, tube]}


def analyze_prompt(*, physics_feedback: bool = True, materials: bool = True) -> str:
    schema = dict(ANALYZE_SCHEMA)
    if not physics_feedback:
        schema["support"] = schema["support"].replace(
            " Only 'free_standing' objects are checked for whether they stand up.",
            "",
        )
    if not materials:
        schema["parts"] = [{k: v for k, v in schema["parts"][0].items()
                            if k not in _MATERIAL_FIELDS}]
    return (
        "Study the photo. Work out how the object is oriented relative to the "
        "camera, then inventory its parts in the canonical object frame.\n\n"
        "Decide which way the object FACES before anything else: the azimuth "
        "you report is what lets the next step place parts correctly. If the "
        "object is bilaterally symmetric, front-left and rear-left views can "
        "look alike. Settle it HERE, because nothing downstream can: the render "
        "you will be shown is posed using the azimuth you give now, so a "
        "front-back flip produces a render that matches the photo just as well "
        "and the silhouette score cannot see it. Decide on evidence that "
        "survives mirroring -- which way seats face, where an engine intake or "
        "a handle sits, which end tapers, how the object would be used -- "
        "rather than on the outline.\n\n"
        "List every part you would need to rebuild the object, including ones "
        "hidden in this view, and merge parts a single primitive can cover.\n\n"
        "Treat the photo as a PERSPECTIVE image with a moderate field of view, "
        "not an orthographic projection. Near parts are foreshortened less than "
        "far ones, so a near leg genuinely projects longer than its identical "
        "far twin. Do not read that difference as a real size difference, and "
        "do not solve for the pose as if the projection were parallel -- it "
        "will overestimate elevation badly.\n\n"
        "Numbers: degrees to the nearest 5, proportions to 2 decimals. Do not "
        "invent precision you cannot see.\n\n"
        "Reply with JSON matching this schema (the values below describe the "
        "types to emit, not literal strings):\n"
        + json.dumps(schema, indent=2)
    )


def propose_prompt(
    analysis: dict[str, Any], max_primitives: int, materials: bool = True, extended: bool = False
) -> str:
    return (
        "Here is your own analysis of the object:\n\n"
        + json.dumps(analysis, indent=2)
        + "\n\nNow place the superquadrics. Two images are attached: the input "
        "photo again, and a reference sheet rendering what the [e1, e2] "
        "exponents look like, so you can pick them by eye. In the reference "
        "sheet each tile is viewed from the front-left-above and the "
        "primitive's local +Z points up the page.\n\n"
        f"Budget: at most {max_primitives} primitives, and fewer is better. "
        "Expand each part with count N from your analysis into N primitives.\n\n"
        "Work in the canonical object frame: Z up, +X front, sizes are "
        "HALF-extents, object centred near the origin at roughly unit scale.\n\n"
        "Before you commit, check three things. That every mirrored pair "
        "negates y, negates rx and rz, and keeps ry. That no primitive is twice "
        "the size it should be -- halve every dimension you measured. And that "
        "any part which is a tube about the object's X or Y axis carries the "
        "90 deg rotation that puts its local Z along that axis.\n\n"
        + (
            "Carry each part's material and form over from your analysis "
            "onto every primitive it becomes.\n\n"
            if materials else ""
        )
        + "You will be shown a render of this and get to correct it, so commit to "
        "your best reading now rather than hedging.\n\n"
        "Reply with JSON matching this schema (the values below describe the "
        "types to emit, not literal strings):\n"
        + json.dumps(primitive_schema(materials, extended), indent=2)
    )


def _progress_note(metrics: dict[str, Any], previous: dict[str, Any] | None) -> str:
    """Tell the model whether its last edit helped, by what the round is scored on.

    Without this the critique sees only an absolute number, so a round that made
    things worse looks exactly like one that made things better and the model
    keeps pushing in the same direction. With ground truth that number is
    Chamfer L1 against the true surface, lower being better; otherwise IoU.
    """
    if not previous:
        return ""
    if "chamfer" in metrics and "chamfer" in previous:
        before, after = previous["chamfer"]["chamfer_l1"], metrics["chamfer"]["chamfer_l1"]
        delta = after - before
        # IoU's 0.005 below, on the score's scale (agent.CHAMFER_SCALE = 4)
        if abs(delta) < 0.02:
            verdict = "left the fit to the true surface essentially unchanged"
        elif delta < 0:
            verdict = f"IMPROVED the fit to the true surface ({delta:+.3f}, lower is better)"
        else:
            verdict = (f"made the fit to the true surface WORSE ({delta:+.3f}, lower is better) -- "
                       "reconsider those edits before going further in the same direction")
        return f"Your last round took chamfer_l1 from {before:.3f} to {after:.3f}, so it {verdict}.\n\n"
    if "iou" not in previous or "iou" not in metrics:
        return ""
    delta = metrics["iou"] - previous["iou"]
    if abs(delta) < 0.005:
        verdict = "left the silhouette essentially unchanged"
    elif delta > 0:
        verdict = f"IMPROVED the silhouette by {delta:+.3f}"
    else:
        verdict = (f"made the silhouette WORSE by {delta:+.3f} -- reconsider "
                   "those edits before going further in the same direction")
    return (f"Your last round took IoU from {previous['iou']:.3f} to "
            f"{metrics['iou']:.3f}, so it {verdict}.\n\n")


def known_camera(image) -> tuple[dict, str] | None:
    """The first photo's camera, measured rather than estimated: the analysis's
    ``camera`` field and the paragraph that tells the model, or None when no
    ShapeNet ``cameras.npz`` sits beside the image.

    The azimuth is in ShapeNet's frame, whose +X is the canonical front the
    evaluator checks facing against (``evaluator.VERIFIED_FRONT``). Where a
    model's own front is not ShapeNet's +X -- a monitor modelled back to front --
    this tells the model it sees the front when it sees the back. ONet scales
    every object to a longest side of about 1, so the distance reads in those
    units.
    """
    from .imaging import choy_camera

    cam = choy_camera(image)
    if cam is None:
        return None
    az, el, dist, fov = cam
    camera = {"azimuth_deg": round(az, 1), "elevation_deg": round(el, 1), "roll_deg": 0.0, "confidence": 1.0}
    text = ("\n\n# Known camera\n"
            f"The first photo's camera is known from the capture, so do not estimate it: azimuth {az:.0f} deg, "
            f"elevation {el:.0f} deg, roll 0 deg, in the terms of the camera field above (azimuth 0 = dead-on "
            f"the object's front, 90 = its left flank). It is a perspective camera with a {fov:.0f} deg field of "
            f"view, {dist:.1f} times the object's largest dimension from its centre, aimed at the centre. Copy "
            "these numbers into \"camera\", and read the photo from this viewpoint: which parts are at the "
            "object's front or back, left or right, follows from it.")
    return camera, text


def critique_prompt(
    iteration: int,
    max_iterations: int,
    current: dict[str, Any],
    metrics: dict[str, Any],
    max_primitives: int,
    previous: dict[str, Any] | None = None,
    physics_image: bool = False,
    gt_error_image: bool = False,
    physics_feedback: bool = True,
    materials: bool = True,
    extended: bool = False,
    known_camera: bool = False,
) -> str:
    # With ground truth the metrics carry no IoU (agent._model_facing_metrics),
    # so the wording must not lean on it.
    if "iou" in metrics:
        pose_note = "'iou' is measured from the best-fitting angle in 'best_pose'"
        win_back = "iou, so never trade connectivity for silhouette"
    else:
        pose_note = "'best_pose' is the angle at which your outline fits the photos best"
        win_back = ("chamfer_l1, so never trade connectivity for a closer fit" if "chamfer" in metrics else
                    "the review, so never trade connectivity for a better grade")
    if physics_feedback:
        item2 = (
            "2. Missing or spurious parts, and parts floating apart from each "
            "other. This one is MEASURED, so trust the numbers over the render: a "
            "silhouette cannot show you a gap that is hidden behind another part. "
            "'connected_pieces' above 1 means something is attached to nothing, "
            "and it is SCORED -- each extra piece costs more than you are likely "
            f"to win back on {win_back}. "
            "Reattach the part to whatever should carry it, or delete it; "
            "'widest_gap' is how far it has to move. In 'physics' the parts were "
            "also welded where they touch, stood on the ground and released, and "
            "anything in 'parts_that_moved' had nothing holding it up -- that one "
            "is reported, not scored, because some objects genuinely do not stand "
            "up on their own, and objects you marked as not free-standing are not "
            "dropped at all. Check 'parts_just_off_the_ground' too: those nearly "
            "reach the floor and miss. Nothing needs to fall for that to be wrong "
            "-- three good legs will hold an object up while the fourth hangs in "
            "the air, and the drop test will report no movement whatsoever. Compare "
            "parts that ought to match: a bumper hanging clear is right, one leg of "
            "four hanging clear is a length you got wrong.\n"
        )
    else:
        item2 = (
            "2. Missing or spurious parts. A silhouette cannot show you a gap "
            "that is hidden behind another part, so judge from every attached "
            "view together: a component that only exists to fill one outline "
            "and vanishes in the others is spurious, and a component the photo "
            "has that none of your primitives cover is missing.\n"
        )
    return (
        f"Refinement round {iteration} of {max_iterations}.\n\n"
        + _progress_note(metrics, previous)
        + "The first image is the original photo. The second is your current "
        "decomposition rendered from several angles, each primitive in its own "
        "colour. Compare them, using the view conventions from the system "
        "prompt -- remember 'front' mirrors left and right, and in 'top' the "
        "object faces up the page.\n\n"
        "Current primitives:\n"
        + json.dumps(current, indent=2)
        + "\n\nMeasured on the render:\n"
        + json.dumps(metrics, indent=2)
        + "\n\nDiagnose what is wrong, in this order of importance:\n"
        + (
            "1. Orientation. Does the 'match' view line up with the photo? It is "
            "drawn from the photo's TRUE camera, the one you were given, while "
            f"{pose_note}. So a "
            "large 'azimuth_off_by_deg' means your SHAPE is turned or mirrored "
            "in the canonical frame: the parts do not face the way the true "
            "camera says they do. Fix the geometry, not the camera.\n"
            if known_camera else
            "1. Orientation. Does the 'match' view line up with the photo? It is "
            "drawn from YOUR camera estimate, while "
            f"{pose_note}, so the two can disagree: a large "
            "'azimuth_off_by_deg' means you misread the viewpoint, which costs you "
            "no score but does mean any left/right reasoning you did off the photo "
            "was against the wrong frame. Recheck that the parts face the way the "
            "canonical frame says, since that is what is actually delivered.\n"
        )
        + item2
        + (
            "   Instead of the drop, an object you marked as not free-standing gets "
            "the test its support calls for, in 'support_check': laid on a table "
            "it must lie still in at least one pose (lies_flat, handheld), its back "
            "must offer a face that can sit flat against a wall (wall_mounted), or, "
            "hung from a hinge along its length, it must hang level with every part "
            "staying on (airborne_or_afloat). 'ok' false means it failed and "
            "'reason' says how. Like the drop test it is reported, not scored.\n"
            if physics_feedback and "support_check" in metrics else ""
        )
        + (
            "   A THIRD IMAGE is attached showing this, because the numbers "
            "cannot tell you why. Its left panel is your decomposition as you "
            "placed it, standing on the ground; the right panel is the same "
            "thing three seconds later under gravity. RED parts are the ones "
            "the check flagged -- detached from the body, or failing to reach "
            "the floor when a part their own size does. GREEN parts are "
            "carrying the object. GREY parts are legitimately up in the air. "
            "Read the left panel to see WHY: a tilt of 44 degrees is just a "
            "number, but four legs bunched on one side with the seat "
            "overhanging is a diagnosis, and a red part floating a visible "
            "distance from anything that could hold it tells you where to move "
            "it. Name what you see there in your critique.\n"
            if physics_image else ""
        )
        + (
            "2b. TRUE 3D ERROR, in 'chamfer'. This round you are being measured "
            "against the object's actual surface, not just its outline, so "
            "trust it over anything the silhouette suggests. Read whichever "
            "half is larger: high 'completeness' means real surface you did "
            "NOT cover, so something is missing or too small; high 'accuracy' "
            "means you put surface where the object has none, so something is "
            "too big or misplaced. "
            "'worst_placed_parts' ranks your own parts, "
            "and 'uncovered_surface.toward' gives the direction, in YOUR "
            "canonical frame, that the missing material lies. "
            "A silhouette "
            "cannot see depth, and this can: if they disagree, this is right.\n"
            if "chamfer" in metrics else ""
        )
        + (
            "   AN ERROR MAP is attached for this, in your own canonical views. "
            "Grey is the surface you built; the dots are the object's true "
            "surface, coloured pale to dark red by how far they lie from yours, "
            "and only the worst third is drawn. Dark dots sitting outside the "
            "grey shape are material you did not build. Read the PATTERN, which "
            "is what the numbers cannot give you: dots in a ring all the way "
            "round an outline mean that part is uniformly too small, dots massed "
            "on one side mean it is offset or too short in that direction, and "
            "dots hugging one component mean that component alone is wrong. "
            "Those want different fixes. Say which pattern you see.\n"
            if gt_error_image and "chamfer" in metrics else ""
        )
        + (
            "2c. VLM REVIEW, in 'vlm_review'. A separate model was shown only "
            "pictures -- the photographs, and your result drawn in its materials "
            "through each photograph's camera -- and graded it 0 to 4 on "
            "proportions, placement, inventory, part_shape, identity, structure "
            "and materials, evidence first. 'overall' is their weighted sum out "
            "of 100"
            + (", averaged over its independent passes in 'samples' (the criteria "
               "shown are the first pass's),"
               if len((metrics.get("vlm_review") or {}).get("samples") or ()) > 1 else "")
            + " and COUNTS toward your score, 75 being neutral; 'orientation' "
            "is whether it thinks your result faces the way the object does. Its "
            "'photo k' is the k-th photograph above. It sees what the numbers "
            "cannot: a part missing or extra, an open part built solid, a wrong "
            "material, an object that does not read as itself. Act on every "
            "criterion below 4 whose evidence names a concrete part."
            + (" On sizes and depth the measured 3D error is exact and the review "
               "is an impression, so where the two disagree, follow the 3D error."
               if "chamfer" in metrics else "")
            + "\n"
            if (metrics.get("vlm_review") or {}).get("overall") is not None else ""
        )
        + "3. Proportions: any part too large, too small or misplaced RELATIVE to "
        "the others. Overall scale is normalised for you, so judge ratios.\n"
        "4. Exponents: flat-sided parts rendering as blobs, round parts as "
        "boxes, or a tube pointing the wrong way because its 90 deg rotation "
        "is missing.\n"
        "5. Symmetry: mirrored pairs that disagree.\n"
        f"6. Compactness: primitives you can merge or delete without losing "
        f"shape. The budget is {max_primitives} and using fewer is better.\n"
        + (
            "7. Materials: every primitive made of what the photo shows, in "
            "the right form -- poles and arms are tubes, shades and casings "
            "are shells -- with colours that match. A new primitive needs a "
            "material and form too.\n"
            if materials else ""
        )
        + "\nThen output the FULL corrected primitive list -- not a diff. Keep the "
        "parts that are already right exactly as they are, and change only what "
        "you diagnosed. If the decomposition is already good, say so in "
        "'reasoning', set 'done' to true, and return it unchanged.\n\n"
        + "Reply with JSON matching this schema:\n"
        + json.dumps(
            {
                "critique": "string, what is wrong, concretely, naming parts",
                "done": "boolean, true if no further change is worthwhile",
                **primitive_schema(materials, extended),
            },
            indent=2,
        )
    )
