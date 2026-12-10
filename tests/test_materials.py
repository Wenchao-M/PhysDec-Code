"""Materials: the schema, the masses they imply, and the drop test that uses them.

The failure this exists to fix is concrete. With one density for everything, a
lamp's shade weighs as much per litre as its base, so a cantilevered lamp falls
over however faithfully its geometry matches the photo. The test that matters
most here builds exactly that lamp and checks both halves: uniform density
knocks it over, and the materials a person would name hold it up.
"""

from dataclasses import replace

import numpy as np
import pytest

from physdec import prompts
from physdec.materials import (
    DEFAULT_DENSITY,
    FORMS,
    LIBRARY,
    canonical,
    effective_density,
    parse_color,
)
from physdec.superquadric import (
    PrimitiveSet,
    Superquadric,
    enforce_symmetry,
    merge_duplicates,
    recenter_and_scale,
)


def test_material_fields_round_trip_and_stay_absent_when_unset():
    plain = Superquadric(size=(0.2, 0.1, 0.1))
    assert not {"material", "form", "color"} & set(plain.to_dict()), \
        "a result without materials must serialise exactly as before"

    dressed = Superquadric(size=(0.2, 0.1, 0.1), material="Stainless Steel",
                           form="Tubular", color="#3a7")
    d = dressed.to_dict()
    assert d["material"] == "metal"
    assert d["form"] == "tube"
    assert d["color"] == "#33aa77"
    again = Superquadric.from_dict(d)
    assert (again.material, again.form, again.color) == \
        (dressed.material, dressed.form, dressed.color)


def test_model_vocabulary_maps_onto_the_library():
    assert canonical("marble") == "stone"
    assert canonical("Oak") == "wood"
    assert canonical("cast-iron") == "metal"
    assert canonical("foam") == "upholstery"
    assert canonical("unobtainium") is None
    assert all(canonical(k) == k for k in LIBRARY)


def test_colours_parse_from_every_form_a_model_writes():
    assert parse_color("#fff") == (1.0, 1.0, 1.0)
    assert parse_color([255, 0, 0]) == (1.0, 0.0, 0.0)
    assert parse_color([0.5, 0.5, 0.5]) == (0.5, 0.5, 0.5)
    assert parse_color("teal") is None


def test_every_weight_is_one_fixed_option_from_the_menu():
    """The model picks a material and a form; it never writes a number."""
    for m in LIBRARY.values():
        assert m.forms and all(f.name in FORMS for f in m.forms), m.key
        for f in m.forms:
            p = Superquadric(material=m.key, form=f.name)
            assert effective_density(p) == f.density, (m.key, f.name)
    metal = {f.name: f.density for f in LIBRARY["metal"].forms}
    assert metal["solid"] > metal["tube"] > metal["shell"]
    assert effective_density(Superquadric()) == DEFAULT_DENSITY


def test_a_form_the_material_lacks_falls_back_sensibly():
    # stone only comes solid, whatever is asked for
    assert effective_density(Superquadric(material="stone", form="shell")) == 2600
    # a tube and a shell are both thin walls, so each stands in for the other
    assert effective_density(Superquadric(material="wood", form="tube")) == \
        LIBRARY["wood"].form("shell").density
    # no form given: the material's first, most usual one
    assert effective_density(Superquadric(material="fabric")) == LIBRARY["fabric"].forms[0].density
    # the words a model reaches for
    assert Superquadric(form="hollow").form == "shell"
    assert Superquadric(form="pipe").form == "tube"
    assert Superquadric(form="gossamer").form is None


def test_the_prompt_menu_lists_exactly_the_weights_the_simulator_uses():
    text = prompts.system_prompt()
    for m in LIBRARY.values():
        assert f'"{m.key}"' in text
        for f in m.forms:
            assert f"{f.density:>5.0f} kg/m^3  {f.uses}" in text, (m.key, f.name)


def test_materials_survive_the_normalising_passes():
    ps = PrimitiveSet([
        Superquadric(name="left", size=(0.1, 0.1, 0.1), position=(0, 0.3, 0),
                     material="wood", form="solid"),
        Superquadric(name="right", size=(0.1, 0.1, 0.1), position=(0, -0.3, 0),
                     material="wood", form="solid"),
    ])
    for f in (recenter_and_scale, merge_duplicates, enforce_symmetry):
        out = f(ps)
        assert all(p.material == "wood" and p.form == "solid" for p in out.primitives), \
            f.__name__


def lamp(**materials) -> PrimitiveSet:
    """A floor lamp with its shade hung out on an arm, well past its base."""
    def m(name):
        return materials.get(name, {})

    return PrimitiveSet([
        Superquadric(name="base", size=(0.12, 0.12, 0.02), shape=(0.1, 1.0),
                     position=(0, 0, 0.02), **m("base")),
        Superquadric(name="pole", size=(0.012, 0.012, 0.40), shape=(0.1, 1.0),
                     position=(0, 0, 0.44), **m("pole")),
        Superquadric(name="arm", size=(0.01, 0.01, 0.25), shape=(0.1, 1.0),
                     rotation_deg=(0, 90, 0), position=(0.25, 0, 0.84), **m("arm")),
        Superquadric(name="shade", size=(0.08, 0.08, 0.07), shape=(0.6, 1.0),
                     position=(0.5, 0, 0.78), **m("shade")),
    ])


REAL_LAMP = dict(base={"material": "stone", "form": "solid"},
                 pole={"material": "metal", "form": "tube"},
                 arm={"material": "metal", "form": "tube"},
                 shade={"material": "fabric", "form": "shell"})


def test_a_cantilevered_lamp_stands_only_when_its_parts_weigh_what_they_should():
    pytest.importorskip("mujoco", reason="physics verifier is optional")
    from physdec.physics import QUIET, simulate

    uniform = simulate(lamp())
    assert uniform.n_components == 1
    assert uniform.max_tilt_deg > 20, "one density everywhere: the shade wins"

    r = simulate(lamp(**REAL_LAMP))
    assert r.max_drop < QUIET and r.max_tilt_deg < 2, (r.max_drop, r.max_tilt_deg)
    d = r.to_dict()
    assert d["heaviest_parts"][0]["name"] == "base"

    # It is where the mass sits that matters, not how much there is: the same
    # lamp all in solid metal is far heavier and falls over just the same.
    solid = lamp(**{n: {"material": "metal", "form": "solid"}
                    for n in ("base", "pole", "arm", "shade")})
    assert simulate(solid).max_tilt_deg > 20


def test_mass_is_only_reported_when_there_are_materials_to_act_on():
    pytest.importorskip("mujoco", reason="physics verifier is optional")
    from physdec.physics import simulate

    assert "heaviest_parts" not in simulate(lamp()).to_dict()
    withheld = simulate(lamp(base={"material": "stone"}), expect_standing=False).to_dict()
    assert "heaviest_parts" not in withheld


def test_parts_without_materials_simulate_exactly_as_before():
    from physdec.physics import contact_components, mujoco_xml

    ps = lamp()
    xml, _ = mujoco_xml(ps, contact_components(ps)[0])
    assert xml.count('density="1000"') == xml.count("<geom type=\"mesh\"")


def test_the_materials_ablation_removes_every_trace():
    assert "# Materials" in prompts.system_prompt()
    assert "# Materials" not in prompts.system_prompt(materials=False)
    assert "drop test" not in prompts.system_prompt(physics_feedback=False)
    assert "# Materials" in prompts.system_prompt(physics_feedback=False)
    assert "# Materials" in prompts.system_prompt(allow_families=False)
    for text in (prompts.analyze_prompt(materials=False),
                 prompts.propose_prompt({}, 10, materials=False),
                 prompts.critique_prompt(1, 3, {}, {"iou": 0.5}, 10, materials=False)):
        assert '"material"' not in text and '"form"' not in text

    from physdec.agent import PrimitiveAgent

    agent = PrimitiveAgent(client=None, materials=False, logger=None)
    ps = agent._to_primitive_set(
        {"primitives": [{"name": "a", "size": [0.2, 0.2, 0.2], "material": "stone",
                         "form": "solid", "color": "#ffffff"}]},
        {},
    )
    assert all(p.material is None and p.form is None and p.color is None
               for p in ps.primitives)


def test_the_agent_maps_the_models_words_onto_the_menu():
    from physdec.agent import PrimitiveAgent

    agent = PrimitiveAgent(client=None, logger=None)
    ps = agent._to_primitive_set(
        {"primitives": [{"name": "a", "size": [0.2, 0.2, 0.2], "material": "oak",
                         "form": "hollow"}]},
        {},
    )
    assert (ps.primitives[0].material, ps.primitives[0].form) == ("wood", "shell")


def test_the_material_render_draws_the_object_and_leaves_the_page_white():
    from physdec.textures import fit_camera, material_mesh, render_materials

    ps = lamp(**REAL_LAMP)
    cam = fit_camera(ps, resolution=96)
    img = np.asarray(render_materials(ps, cam, supersample=1))
    assert img.shape == (96, 96, 3)
    assert (img[0, 0] == 255).all(), "the background stays white"
    assert (img.min(axis=2) < 200).sum() > 100, "the object is drawn"

    # Posing every part by the identity must change nothing: that is the path
    # the drop-test animation takes, with the textures riding on their parts.
    mesh = material_mesh(ps)
    posed = render_materials(ps, cam, mesh=mesh, supersample=1,
                             poses=[(np.eye(3), np.zeros(3))] * len(ps))
    assert np.array_equal(np.asarray(posed), img)


def test_the_obj_gets_a_material_file_only_when_there_are_materials(tmp_path):
    lamp().export_obj(tmp_path / "plain.obj")
    assert not (tmp_path / "plain.mtl").exists()
    assert "mtllib" not in (tmp_path / "plain.obj").read_text()

    lamp(base={"material": "stone"}).export_obj(tmp_path / "dressed.obj")
    mtl = (tmp_path / "dressed.mtl").read_text()
    assert "newmtl m00_stone" in mtl and "mtllib dressed.mtl" in (tmp_path / "dressed.obj").read_text()
