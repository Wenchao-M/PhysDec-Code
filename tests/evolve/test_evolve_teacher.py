"""Reference labels from teacher runs: roles, majority materials, empty cells only."""

import csv
import json

import pytest

from physdec.evolve import splits, teacher
from physdec.evolve.library.priors import role_of
from physdec.superquadric import PrimitiveSet, Superquadric


def test_references_count_roles_and_take_the_majority_material():
    ps = PrimitiveSet([
        Superquadric(name="leg_fl", material="wood", form="solid"),
        Superquadric(name="leg_fr", material="wood", form="solid"),
        Superquadric(name="leg_bl", material="metal", form="tube"),
        Superquadric(name="seat", material="upholstery"),
        Superquadric(name="spoiler_blade", material="plastic"),  # role "other": left out
    ])
    parts, materials, names = teacher.references_from(ps)
    assert parts == {"leg": 3, "seat": 1}
    assert materials == {"leg": "wood/solid", "seat": "upholstery/solid"}
    assert names["leg"] == ["leg_fl", "leg_fr", "leg_bl"]


@pytest.mark.parametrize("name, role", [
    ("back_left_leg", "leg"), ("seat_back", "back"), ("back_cushion", "back"),
    ("seat_cushion_left", "seat"), ("left_arm_rest", "armrest"), ("stand_base", "base"),
    ("front_top_rail", "frame"), ("table_top", "top"), ("top_drawer_front", "drawer"),
    ("rear_body_cabin", "body"), ("lamp_shade", "shade"), ("spoiler_blade", "other"),
])
def test_roles_are_read_from_the_head_noun(name, role):
    assert role_of(name) == role


def test_fill_writes_empty_cells_only_and_samples_a_fifth(tmp_path, monkeypatch):
    if not splits.SPLITS_PATH.exists():
        pytest.skip("run scripts/fetch_objects.py --manifest data/evolve/splits_sf.json first")
    train = sorted(splits.load_objects("train"))[:10]
    monkeypatch.setattr(teacher, "TEACHER_DIR", tmp_path / "teacher")
    monkeypatch.setattr(teacher, "MATERIAL_CHECK_PATH", tmp_path / "check.csv")
    final = {"primitives": [{"name": "base", "size": [0.1, 0.1, 0.02], "material": "stone", "form": "solid"},
                            {"name": "pole", "size": [0.01, 0.01, 0.3], "material": "metal", "form": "tube"}]}
    for oid in train:
        (tmp_path / "teacher" / oid).mkdir(parents=True)
        (tmp_path / "teacher" / oid / "report.json").write_text(json.dumps({"final": final, "rounds": []}))
    labels = tmp_path / "labels.csv"
    with labels.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=splits.LABEL_COLUMNS)
        w.writeheader()
        for i, oid in enumerate(train):
            w.writerow({"obj_id": oid, "split": "train", "category": "lamp", "support": "free_standing",
                        "parts_ref": '{"leg": 4}' if i == 0 else "", "materials_ref": "",
                        "human_checked": "0", "pieces_ref": "1"})
    s = teacher.fill_auto_labels(labels_path=labels)
    rows = {r["obj_id"]: r for r in csv.DictReader(labels.open())}
    assert rows[train[0]]["parts_ref"] == '{"leg": 4}', "a value already there is kept"
    assert json.loads(rows[train[1]]["parts_ref"]) == {"base": 1, "pole": 1}
    assert json.loads(rows[train[1]]["materials_ref"]) == {"base": "stone/solid", "pole": "metal/tube"}
    assert len(s["sampled"]) == 2 and s["check_rows"] == 4
