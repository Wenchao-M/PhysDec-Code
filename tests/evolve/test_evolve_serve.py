"""Serving mode: today's round 0, nothing after it, nothing that scores.

The central check is that ``serve(SEED_CURRENT, no library, loop)`` sends the
model exactly what the agent's round 0 sends -- same system prompt, same turns,
same image labels and bytes -- and comes back with the same primitives. That
is what makes S0 a measurement of today's pipeline rather than an imitation.
"""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from physdec.evolve import prompt_blocks as pb
from physdec.evolve import serve as S
from physdec.evolve.library import LibraryContext
from physdec.llm import Image as LLMImage
from physdec.llm import OfflineClient

ROOT = Path(__file__).resolve().parents[2]


def train_object():
    from physdec.evolve import splits

    if not splits.pool_available():
        pytest.skip("the object pool is not downloaded (scripts/fetch_objects.py --manifest data/evolve/splits_sf.json)")
    o = next(o for o in splits.load_objects("train").values() if o["category"] == "chair")
    return [ROOT / v for v in o["views"]]


class Recording:
    """Wraps a client and fingerprints every request it is asked to send."""

    def __init__(self, inner):
        self.inner = inner
        self.name, self.model = "recording", "offline-template"
        self.requests = []

    def complete(self, system, turns, max_tokens=4096):
        self.requests.append((system, [(t.role, t.text, [(i.label, hashlib.sha1(i.data).hexdigest())
                                                         for i in t.images]) for t in turns]))
        return self.inner.complete(system, turns, max_tokens)


@pytest.fixture
def assets(tmp_path):
    from physdec.viz import shape_reference_sheet

    shape_reference_sheet(cache=tmp_path / "shape_reference.png")
    return tmp_path


def test_serve_s0_sends_exactly_what_the_agents_round_0_sends(assets):
    from physdec.agent import PrimitiveAgent
    from physdec.imaging import choy_companion_views

    images = train_object()
    agent_client = Recording(OfflineClient())
    agent = PrimitiveAgent(agent_client, refine_rounds=0, logger=None, assets_dir=assets)
    run = agent.run(images[0], extra_views=choy_companion_views(images[0], 3))

    serve_client = Recording(OfflineClient())
    res = S.serve(images, pb.SEED_CURRENT, None, S.ServeConfig(variant="loop", assets_dir=assets),
                  client=serve_client)

    assert len(agent_client.requests) == len(serve_client.requests) == 2
    assert serve_client.requests == agent_client.requests
    assert res.primitives == run.rounds[0].primitives.to_dict()["primitives"]
    assert res.calls == 2 and res.errors == []


def test_serve_takes_the_round_0_function_path(assets, monkeypatch):
    seen = []
    real_ask, real_post = S.ask_json, S.to_primitive_set
    monkeypatch.setattr(S, "ask_json", lambda *a, **k: (seen.append(("ask_json", a[3])), real_ask(*a, **k))[1])
    monkeypatch.setattr(S, "to_primitive_set",
                        lambda *a, **k: (seen.append(("to_primitive_set",)), real_post(*a, **k))[1])
    S.serve(train_object(), pb.SEED_CURRENT, None, S.ServeConfig(variant="loop", assets_dir=assets),
            client=OfflineClient())
    assert seen == [("ask_json", "analysis"), ("ask_json", "primitives"), ("to_primitive_set",)]


def test_serving_never_renders_or_scores(assets, monkeypatch):
    import physdec.imaging as imaging
    import physdec.render as render

    def forbidden(*_a, **_k):
        raise AssertionError("serving must not render or score")

    for mod, names in ((render, ("rasterize", "render", "render_views", "silhouette_iou")),
                       (imaging, ("best_pose_iou", "best_pose_iou_multi", "aligned_iou",
                                  "estimate_silhouette"))):
        for n in names:
            monkeypatch.setattr(mod, n, forbidden)
    res = S.serve(train_object(), pb.SEED_ROUND1, None, S.ServeConfig(assets_dir=assets),
                  client=OfflineClient())
    assert res.primitives


def test_importing_serve_loads_nothing_that_scores():
    code = ("import sys; import physdec.evolve.serve; "
            "print(','.join(sorted(m for m in sys.modules if m.split('.')[0] in "
            "('mujoco', 'physdec'))))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=ROOT, check=True).stdout.strip().split(",")
    for forbidden in ("mujoco", "physdec.chamfer", "physdec.physics", "physdec.agent",
                      "physdec.viz", "physdec.textures"):
        assert forbidden not in out, forbidden


def test_library_context_reaches_the_propose_turn_only(assets):
    class FakeLibrary:
        def context(self, analysis, images):
            img = LLMImage.from_pil(Image.new("RGB", (16, 16), "red"), "exemplar thumbnail")
            return LibraryContext(text="EXEMPLAR_TEXT", images=(img,),
                                  retrieved={"exemplars": ["ex1"], "insights": ["ins_0001"]})

    client = Recording(OfflineClient())
    res = S.serve(train_object(), pb.SEED_ROUND1, FakeLibrary(), S.ServeConfig(assets_dir=assets),
                  client=client)
    (sys0, analyse_turns), (sys1, propose_turns) = client.requests
    assert "EXEMPLAR_TEXT" not in sys0 + analyse_turns[0][1]
    assert "EXEMPLAR_TEXT" in propose_turns[-1][1] and sys0 == sys1
    assert propose_turns[-1][2][-1][0] == "exemplar thumbnail"
    assert res.retrieved == {"exemplars": ["ex1"], "insights": ["ins_0001"], "priors": []}


def test_json_repairs_are_recorded(assets):
    class Flaky:
        name, model = "flaky", "m"

        def __init__(self):
            self.inner, self.n = OfflineClient(), 0

        def complete(self, system, turns, max_tokens=4096):
            self.n += 1
            return "not json" if self.n == 1 else self.inner.complete(system, turns, max_tokens)

    res = S.serve(train_object(), pb.SEED_ROUND1, None, S.ServeConfig(assets_dir=assets), client=Flaky())
    assert res.calls == 3 and len(res.raw_responses) == 3
    assert res.errors == ["analysis attempt 1: not valid JSON"]


def test_the_cli_writes_primitives_and_a_report(tmp_path):
    from physdec.cli import main

    images = train_object()
    # an unevolved seed and no library: the default (the paper's export) also loads DINOv2 for retrieval
    assert main(["serve", *map(str, images), "--components", "seed_round1", "--backend", "offline",
                 "--out", str(tmp_path)]) == 0
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["calls"] == 2 and report["prompt"]["variant"] == "serving"
    assert report["prompt"]["frozen_hash"] == pb.frozen_hash("serving")
    assert report["prompt"]["components_hash"] == pb.components_hash(pb.SEED_ROUND1)
    assert report["library"] == "none" and (tmp_path / "primitives.json").exists()


def blank_photos(tmp_path, n=2):
    from PIL import Image

    paths = [tmp_path / f"{i:03d}.png" for i in range(n)]
    for p in paths:
        Image.new("RGB", (137, 137), "white").save(p)
    return paths


def test_a_gepa_export_brings_its_variant_and_the_cli_writes_a_preview(tmp_path):
    from physdec.cli import main

    export = tmp_path / "export.json"
    export.write_text(json.dumps({"round": 2, "variant": "serving_ext", "library": "none",
                                  "components": pb.SEED_ROUND2}))
    out = tmp_path / "out"
    assert main(["serve", *map(str, blank_photos(tmp_path)), "--components", str(export),
                 "--backend", "offline", "--out", str(out)]) == 0
    report = json.loads((out / "report.json").read_text())
    assert report["prompt"]["variant"] == "serving_ext" and report["library"] == "none"
    assert report["prompt"]["components_hash"] == pb.components_hash(pb.SEED_ROUND2)
    assert (out / "primitives.obj").exists() and (out / "materials.png").exists()


def test_a_seed_name_picks_its_variant_and_flags_override(tmp_path):
    from physdec.cli import main

    photos = list(map(str, blank_photos(tmp_path, 1)))
    assert main(["serve", *photos, "--components", "seed_round2", "--backend", "offline",
                 "--out", str(tmp_path / "a"), "--no-render"]) == 0
    assert json.loads((tmp_path / "a" / "report.json").read_text())["prompt"]["variant"] == "serving_ext"
    assert not (tmp_path / "a" / "materials.png").exists()
    assert main(["serve", *photos, "--components", "seed_round2", "--variant", "serving", "--backend", "offline",
                 "--out", str(tmp_path / "b"), "--no-render"]) == 0
    assert json.loads((tmp_path / "b" / "report.json").read_text())["prompt"]["variant"] == "serving"


def test_a_library_is_found_by_its_hash():
    from physdec.cli import _library_dir

    snapshots = sorted(p.parent.name for p in (ROOT / "library").glob("*/meta.json"))
    if not snapshots:
        pytest.skip("no library snapshot in the checkout")
    assert _library_dir(snapshots[0]).resolve() == (ROOT / "library" / snapshots[0]).resolve()
    with pytest.raises(SystemExit):
        _library_dir("no_such_snapshot")


def test_a_known_camera_is_told_to_the_model_and_kept_in_the_analysis(assets, tmp_path):
    import numpy as np

    d = tmp_path / "img_choy2016"
    d.mkdir()
    for i in range(2):
        Image.new("RGB", (64, 64), "white").save(d / f"00{i}.jpg")
    centre = np.array([0.0, 0.5, -1.0])  # ONet y-up: on the object's left (+Y ours), above it
    np.savez(d / "cameras.npz", world_mat_0=np.hstack([np.eye(3), -centre[:, None]]),
             camera_mat_0=np.array([[2.0, 0, 1.0], [0, 2.0, 1.0], [0, 0, 1.0]]),
             world_mat_1=np.hstack([np.eye(3), -centre[:, None]]))
    images = [d / "000.jpg", d / "001.jpg"]

    client = Recording(OfflineClient())
    res = S.serve(images, pb.SEED_ROUND1, None, S.ServeConfig(assets_dir=assets, known_camera=True), client=client)
    (_, analyse_turns), (_, propose_turns) = client.requests
    told = analyse_turns[0][1]
    assert "# Known camera" in told and "azimuth 90 deg, elevation 27 deg" in told and "53 deg field of view" in told
    assert res.analysis["camera"] == {"azimuth_deg": 90.0, "elevation_deg": 26.6, "roll_deg": 0.0, "confidence": 1.0}
    assert '"azimuth_deg": 90.0' in propose_turns[-1][1]  # the propose turn reads the measured camera
    assert res.prompt["known_camera"]["azimuth_deg"] == 90.0

    assert S.ServeConfig().known_camera  # on unless switched off
    plain_text = pb.assemble(pb.SEED_ROUND1, None, "serving").analyse
    plain = Recording(OfflineClient())
    S.serve(images, pb.SEED_ROUND1, None, S.ServeConfig(assets_dir=assets, known_camera=False), client=plain)
    assert plain.requests[0][1][0][1] == plain_text

    # a photo without cameras.npz has its camera estimated, as before
    Image.new("RGB", (64, 64), "white").save(tmp_path / "photo.jpg")
    bare = Recording(OfflineClient())
    res = S.serve([tmp_path / "photo.jpg"], pb.SEED_ROUND1, None, S.ServeConfig(assets_dir=assets), client=bare)
    assert bare.requests[0][1][0][1] == plain_text and "known_camera" not in res.prompt
