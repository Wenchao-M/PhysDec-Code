# Decompose, Verify, Evolve: Physically Grounded Shape Decomposition

**Wenchao Ma**<sup>1,\*</sup>, **Rui Yu**<sup>2,\*</sup>, **Fan Zhu**<sup>2</sup>, **Jiachen Liu**<sup>1</sup>, **Sharon X. Huang**<sup>1</sup><br>
<sup>1</sup>Pennsylvania State University, <sup>2</sup>University of Louisville; <sup>\*</sup>equal contribution

[Project page](https://wenchao-m.github.io/PhysDec/) · [Paper (arXiv)](https://arxiv.org/abs/2611.31924)

PhysDec is an agentic framework that predicts **material-aware superquadric decompositions** of an object from a few
images. A pretrained vision-language model (VLM) reasons about part structure and materials; code measures what the
model cannot see for itself: Chamfer distance, connectivity, and physical behaviour in MuJoCo.

- **PhysDec-Loop** proposes a decomposition and corrects it over three rounds. Each round is checked against a
  reference point cloud (Chamfer distance and an error map), for connectivity and stability (a support-specific
  physical check with per-part materials), and by a VLM reviewer. About 13 model calls per object.
- **PhysDec-Evolved** learns from the loop's corrections through self-evolution: an evolved prompt and a retrieval
  library of exemplars, insights and material priors. It predicts from images alone, with two model calls, no point
  cloud and no correction loop.

## Installation

You need Python 3.10 or later. We tested with Python 3.12 on macOS (Apple silicon).

```bash
git clone https://github.com/Wenchao-M/PhysDec-Code.git
cd PhysDec-Code
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

Install in editable mode (`-e`): the code finds the evolved prompt and library through the checkout.

Both pipelines call Claude through the Anthropic API. Set your key:

```bash
export ANTHROPIC_API_KEY=...
```

Claude Opus 5.5 analyses the object, proposes the decomposition and critiques it. PhysDec-Loop also uses Claude
Sonnet 5.5 as its reviewer. To check the installation without a key, add `--backend offline` to a command below. The
offline backend returns a fixed reply, so its output is not a real decomposition.

## Example object

The examples use ShapeNet objects as Occupancy Networks (ONet) preprocessed them: four 137×137 renders with their
cameras, and a surface point cloud. This downloads one chair from ONet's public archive. The first download also
reads the archive's index, which takes a few minutes.

```bash
python scripts/fetch_objects.py --manifest data/evolve/test_sf585.json --keys sf_chair_45
OBJ=data/evolve/shapenet/03001627/eadb3d38d02343ba4d2a756b9ed2c425
```

`$OBJ/img_choy2016/` holds the renders `000.jpg` to `003.jpg` and their cameras (`cameras.npz`), and
`$OBJ/pointcloud.npz` holds the point cloud. Leave out `--keys` to download all objects of the manifest (about
1.3 MB each).

## PhysDec-Evolved

Give it the photos of the object. The first photo is the primary view.

```bash
physdec serve $OBJ/img_choy2016/000.jpg $OBJ/img_choy2016/001.jpg $OBJ/img_choy2016/002.jpg \
    $OBJ/img_choy2016/003.jpg --out runs/demo/evolved
```

It makes two model calls: one to analyse the object and one to propose the decomposition. By default it uses the
evolved prompt (`prompts/evolved/8cab1224ae2a.json`) and library (`library/5364a739af5d/`) from the paper. Before the
second call, it retrieves similar exemplars from the library with DINOv2-small. The first run downloads DINOv2-small
(about 90 MB) from the Hugging Face Hub.

Your own photos work the same way. If a `cameras.npz` file is next to the first photo, the model gets that camera;
otherwise the model estimates the camera.

## PhysDec-Loop

Give it one photo and the object's reference point cloud. This is the configuration of the paper:

```bash
physdec run $OBJ/img_choy2016/000.jpg --gt-npz $OBJ/pointcloud.npz \
    --rounds 3 --extra-views 3 --gt-error-image --physics-image --extended-primitives \
    --no-iou-feedback --review-model claude-sonnet-5-5 --out runs/demo/loop
```

| Option | What it does |
|---|---|
| `--gt-npz PATH` | The reference point cloud. Each round gets a Chamfer distance against it, with the worst-placed parts and the direction of the missing surface. |
| `--rounds 3` | Three correction rounds after the first proposal (the default). |
| `--extra-views 3` | Also checks each round against the other three renders. This needs `cameras.npz` next to the photo. |
| `--gt-error-image` | Also shows the model the reference surface, coloured by its distance from the decomposition. |
| `--physics-image` | When the physical check fails, also shows the model a render of the failure. |
| `--extended-primitives` | Allows tapered and bent superquadrics and swept tubes, as well as plain superquadrics. |
| `--no-iou-feedback` | Scores the shape by Chamfer distance alone, without the silhouette IoU. |
| `--review-model claude-sonnet-5-5` | Has a VLM grade each round (two grades per round; change with `--review-samples`). The grade counts when the best round is selected. |

Each round also gets the physical check: whether the object is one connected piece, and a test for how it is
supported. A free-standing object is dropped on a floor and must not fall over. The model's analysis of the photo
decides the support. The run keeps the best round.

To run it on your own object, give a photo and a point cloud of the object's surface. The point cloud is an `.npz`
file with a `points` array (N×3). Centre it, put y up, and scale it to about 1 across, like the ShapeNet point
clouds. Leave out `--extra-views`, which needs ShapeNet's cameras.

## Output

Each run writes into its `--out` folder:

- `primitives.json`: the decomposition (for PhysDec-Loop, that of the best round). For each part, it gives a
  superquadric (size, shape exponents, rotation, position) with a material and a form.
- `primitives.obj`: a mesh of the decomposition, and `materials.png`, a render with the materials.
- `report.json` and `transcript.jsonl`: the run's report and every model call.
- PhysDec-Loop only: `rounds/` (the decomposition and the check results of each round) and `progress.png`.

## Many objects

The batch scripts run every object of a manifest. They use the Anthropic batch API, at half the standard price.

```bash
python scripts/fetch_objects.py --manifest data/evolve/test_sf585.json
python scripts/teacher_batch.py --manifest data/evolve/test_sf585.json --out runs/loop --yes     # PhysDec-Loop
python scripts/serve_batch.py   --manifest data/evolve/test_sf585.json --out runs/evolved --yes  # PhysDec-Evolved
```

Without `--yes`, a script only prints its plan: the objects, the number of calls and an estimated cost. If a run
stops, run the same command again to continue it. `teacher_batch.py` runs PhysDec-Loop in the configuration of the
paper. In the code, PhysDec-Loop is called the *teacher*, and PhysDec-Evolved is called *serving*.

## Notes

- **Other models.** `physdec run` and `physdec serve` also work with OpenAI-compatible endpoints
  (`--backend openai --base-url ... --model ...`). The reviewer uses the same endpoint.
- **Variation.** The models do not give the same output twice, so two runs on the same object give different
  decompositions.
- **Data licences.** ShapeNet is subject to the ShapeNet terms of use. The renders and point clouds are those of
  Occupancy Networks.

## Citation

```bibtex
@article{ma2026physdec,
  title   = {Decompose, Verify, Evolve: Physically Grounded Shape Decomposition},
  author  = {Ma, Wenchao and Yu, Rui and Zhu, Fan and Liu, Jiachen and Huang, Sharon X.},
  journal = {arXiv preprint arXiv:2611.31924},
  year    = {2026}
}
```

## License

The code is released under the MIT License; see [LICENSE](LICENSE).
