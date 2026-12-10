"""Command line entry points."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from .agent import PrimitiveAgent
from .evolve.config import TEACHER_REVIEW_SAMPLES
from .imaging import choy_companion_views
from .llm import Transcript, build_client
from .superquadric import summarize


def _add_llm_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument(
        "--backend", default=None,
        choices=["anthropic", "openai", "relay", "offline"],
        help="relay: drive the run by hand through files, no credentials needed",
    )
    ap.add_argument("--model", default=None)
    ap.add_argument("--base-url", default=None, help="another endpoint speaking the same API")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--auth-style", default=None, choices=["x-api-key", "bearer"])
    ap.add_argument("--relay-dir", default=None, help="where the relay backend exchanges files")


def _client(args, transcript_path: Path | None):
    transcript = Transcript(transcript_path) if transcript_path else None
    return build_client(
        backend=args.backend,
        model=args.model,
        base_url=args.base_url,
        api_key=args.api_key,
        auth_style=args.auth_style,
        transcript=transcript,
        relay_dir=getattr(args, "relay_dir", None),
    )


def _review_client(args, transcript_path: Path):
    """The VLM reviewer: the task model's backend and credentials, another model."""
    return build_client(backend=args.backend, model=args.review_model, base_url=args.base_url,
                        api_key=args.api_key, auth_style=args.auth_style,
                        transcript=Transcript(transcript_path))


def cmd_run(args) -> int:
    image = Path(args.image)
    if not image.exists():
        print(f"no such image: {image}", file=sys.stderr)
        return 2
    out = Path(args.out) if args.out else Path("runs") / image.stem
    out.mkdir(parents=True, exist_ok=True)

    client = _client(args, out / "transcript.jsonl")
    print(f"backend: {client.name} ({getattr(client, 'model', 'n/a')})")

    agent = PrimitiveAgent(
        client,
        max_primitives=args.max_primitives,
        refine_rounds=args.rounds,
        resolution=args.resolution,
        allow_families=args.families == "all",
        physics_image=args.physics_image,
        gt_error_image=args.gt_error_image,
        physics_feedback=not args.no_physics_feedback,
        iou_feedback=not args.no_iou_feedback,
        materials=not args.no_materials,
        extended_primitives=args.extended_primitives,
        known_camera=args.known_camera,
        review_client=_review_client(args, out / "review_transcript.jsonl") if args.review_model else None,
        review_samples=args.review_samples,
    )
    extra: list = []
    if args.extra_views:
        extra = choy_companion_views(image, args.extra_views)
        if not extra:
            print("no companion renders with known camera poses beside that image; "
                  "continuing with one view", file=sys.stderr)
    result = agent.run(image, out, extra_views=extra, gt_npz=args.gt_npz)

    print()
    print(summarize(result.best))
    print()
    print(f"metrics: {json.dumps({k: v for k, v in result.metrics.items() if k != 'note'})}")
    print(f"elapsed: {result.elapsed_s:.1f}s")
    for name, path in result.artifacts.items():
        print(f"  {name:<16} {path}")
    return 0


def cmd_serve(args) -> int:
    """Two model calls, no feedback: the self-evolution serving mode."""
    from .evolve import prompt_blocks as pb
    from .evolve.serve import ServeConfig, serve
    from .superquadric import PrimitiveSet

    images = [Path(p) for p in args.images]
    missing = [p for p in images if not p.exists()]
    if missing:
        print(f"no such image: {missing[0]}", file=sys.stderr)
        return 2
    seeds = {"seed_current": (pb.SEED_CURRENT, "loop"), "seed_current_ext": (pb.SEED_CURRENT_EXT, "loop_ext"),
             "seed_round1": (pb.SEED_ROUND1, "serving"), "seed_round2": (pb.SEED_ROUND2, "serving_ext")}
    export: dict = {}
    if args.components == "paper":
        args.components = str(_repo_file(PAPER_COMPONENTS))
    if args.components in seeds:
        components, default_variant = seeds[args.components]
    else:
        # A GEPA export (prompts/evolved/*.json) carries its variant and library;
        # a bare JSON of the four components is accepted too.
        export = json.loads(Path(args.components).read_text())
        components = export.get("components", export)
        default_variant = export.get("variant", "serving")
    variant = args.variant or default_variant
    lib = args.library if args.library is not None else export.get("library", "none")
    library = None
    if lib != "none":
        from .evolve.library import Library

        library = Library.load(_library_dir(lib))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = ServeConfig(model=args.model or ServeConfig.model, backend=args.backend,
                      variant=variant, max_primitives=args.max_primitives,
                      transcript=out / "transcript.jsonl", known_camera=args.known_camera)
    client = _client(argparse.Namespace(**{**vars(args), "model": cfg.model}),
                     out / "transcript.jsonl")
    result = serve(images, components, library, cfg, client=client)
    ps = PrimitiveSet.from_dict({"category": result.category, "primitives": result.primitives})
    ps.save(out / "primitives.json")
    (out / "report.json").write_text(json.dumps({
        "images": [str(p) for p in images], "components": args.components,
        "library": lib, "library_hash": library.hash if library else "",
        **result.to_dict()}, indent=2))
    written = ["primitives.json", "report.json"]
    if not args.no_render:
        try:  # local rendering only; a preview must not cost the result
            from .imaging import load_image
            from .viz import material_sheet

            ps.export_obj(out / "primitives.obj")
            camera = result.analysis.get("camera") if isinstance(result.analysis.get("camera"), dict) else None
            material_sheet(ps, load_image(images[0]), camera).save(out / "materials.png")
            written += ["primitives.obj", "materials.png"]
        except Exception as exc:  # noqa: BLE001
            print(f"  ! preview skipped: {type(exc).__name__}: {exc}", file=sys.stderr)
    print(f"{len(result.primitives)} primitives, {result.calls} calls, {result.seconds:.1f}s "
          f"({variant}, library {library.hash if library else 'none'}) -> {out}/: {', '.join(written)}")
    return 0


# PhysDec-Evolved as evaluated in the paper: GEPA's round-2 export, which names its library snapshot.
PAPER_COMPONENTS = "prompts/evolved/8cab1224ae2a.json"


def _repo_file(rel: str) -> Path:
    """A file shipped with the repository, from the working directory or the checkout this package lives in."""
    for p in (Path(rel), Path(__file__).resolve().parents[2] / rel):
        if p.exists():
            return p
    raise SystemExit(f"no {rel} under ./ or the repository root")


def _library_dir(spec: str) -> Path:
    """A library snapshot from a path, or from its hash under library/."""
    root = Path(__file__).resolve().parents[2]
    for p in (Path(spec), Path("library") / spec, root / spec, root / "library" / spec):
        if (p / "meta.json").exists():
            return p
    raise SystemExit(f"no library snapshot {spec!r} (looked under ./ and library/)")


def _run_slug(image: Path, base: Path) -> str:
    """A unique, readable directory name for one image in a batch.

    ShapeNet nests every rendering under ``<model_id>/img_choy2016/000.jpg``, so
    naming runs after the image's parent directory would collide on every
    single model. Use the whole relative path instead, minus the noise.
    """
    try:
        rel = image.resolve().relative_to(base.resolve())
    except ValueError:
        rel = Path(image.name)
    parts = [p for p in rel.with_suffix("").parts if p != "img_choy2016"]
    return "_".join(parts) or image.stem


def cmd_batch(args) -> int:
    base = Path(args.dir)
    images = sorted(
        p for p in base.rglob("*")
        if p.suffix.lower() in (".png", ".jpg", ".jpeg")
    )
    if args.one_view_per_model:
        seen: set[Path] = set()
        images = [p for p in images if not (p.parent in seen or seen.add(p.parent))]
    if args.limit:
        images = images[: args.limit]
    if not images:
        print(f"no images under {base}", file=sys.stderr)
        return 2
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)

    rows = []
    for i, image in enumerate(images, 1):
        print(f"\n=== [{i}/{len(images)}] {image} ===")
        out = root / _run_slug(image, base)
        out.mkdir(parents=True, exist_ok=True)
        client = _client(args, out / "transcript.jsonl")
        agent = PrimitiveAgent(
            client,
            max_primitives=args.max_primitives,
            refine_rounds=args.rounds,
            resolution=args.resolution,
        )
        try:
            result = agent.run(image, out)
        except Exception as exc:  # noqa: BLE001 - one bad image shouldn't kill the batch
            print(f"  failed: {exc}", file=sys.stderr)
            rows.append({"image": str(image), "error": str(exc)})
            continue
        rows.append(
            {
                "image": str(image),
                "category": result.best.category,
                "n_primitives": len(result.best),
                **{k: v for k, v in result.metrics.items() if k != "note"},
                "elapsed_s": round(result.elapsed_s, 1),
            }
        )
        (root / "index.json").write_text(json.dumps(rows, indent=2))

    ok = [r for r in rows if "error" not in r]
    if ok:
        print(f"\n{len(ok)}/{len(rows)} succeeded")
        print(f"mean IoU        {sum(r['iou'] for r in ok) / len(ok):.3f}")
        print(f"mean primitives {sum(r['n_primitives'] for r in ok) / len(ok):.1f}")
    print(f"index: {root / 'index.json'}")
    return 0


def cmd_sample(args) -> int:
    """Pick a rendering from the downloaded ShapeNet subset."""
    from .data.catalog import SYNSETS, resolve

    root = Path(args.data)
    if not root.exists():
        print(f"no dataset at {root}; run `physdec download` first", file=sys.stderr)
        return 2
    synsets = [resolve(args.category)] if args.category else list(SYNSETS)
    candidates: list[Path] = []
    for s in synsets:
        candidates.extend((root / s).rglob("img_choy2016/*.jpg"))
    if not candidates:
        print("no renderings found", file=sys.stderr)
        return 2
    rng = random.Random(args.seed)
    for path in rng.sample(candidates, min(args.n, len(candidates))):
        synset = path.parts[-4]
        print(f"{SYNSETS.get(synset, synset):<12} {path}")
    return 0


def cmd_download(args) -> int:
    from .data.catalog import SYNSETS
    from .data.shapenet_subset import download

    def progress(i, n, done, total, elapsed, entry):
        print(f"[{i:>4}/{n}] {entry.category:<11} {done / 1e6:7.1f}/{total / 1e6:.1f} MB", flush=True)

    models = download(
        out_dir=Path(args.out),
        categories=args.categories or list(SYNSETS.values()),
        per_category=args.per_category,
        n_views=args.views,
        progress=progress,
    )
    print(f"{len(models)} models -> {args.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="physdec", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="PhysDec-Loop: the self-correction loop on one object")
    run.add_argument("image")
    run.add_argument("--out", default=None)
    run.add_argument("--rounds", type=int, default=3, help="refinement rounds")
    run.add_argument("--max-primitives", type=int, default=14)
    run.add_argument("--resolution", type=int, default=240)
    run.add_argument(
        "--gt-npz",
        default=None,
        metavar="PATH",
        help="the reference point cloud (.npz with a 'points' array, N x 3): "
        "PhysDec-Loop scores every round by Chamfer distance against it "
        "instead of the silhouette",
    )
    run.add_argument(
        "--gt-error-image",
        action="store_true",
        help="with --gt-npz, also show the model where the 3D error is: the true "
        "surface coloured by distance from the surface it built, in its own "
        "canonical views. Numbers can say 'missing toward +Y'; they cannot tell "
        "one short side from a ring that is uniformly too small",
    )
    run.add_argument(
        "--no-physics-feedback",
        action="store_true",
        help="ablate every physics signal: hide connectivity/drop/clearance from "
        "the critique, do not charge W_SPLIT, do not veto a round that falls "
        "apart, and do not tell the model that free-standing objects are drop-"
        "tested. The checks still run for the log",
    )
    run.add_argument(
        "--no-iou-feedback",
        action="store_true",
        help="with --gt-npz, score the shape by Chamfer alone and keep the silhouette IoU out of the "
        "critique (as in the paper's PhysDec-Loop and scripts/teacher_batch.py)",
    )
    run.add_argument(
        "--no-materials",
        action="store_true",
        help="do not ask for a material, hollowness or real size per part, so "
        "the drop test weighs every part at one uniform density as it did "
        "before materials existed",
    )
    run.add_argument(
        "--extended-primitives",
        action="store_true",
        help="also offer tapering, bending and swept tubes; without it a "
        "volunteered one is converted to the nearest plain superquadric",
    )
    run.add_argument(
        "--physics-image",
        action="store_true",
        help="when the physics check fails, also show the model a render of the "
        "failure: how it was placed and where it ended up, with the flagged "
        "parts in red. The numbers say it tilted 44 degrees; the picture says "
        "the legs were all bunched on one side",
    )
    run.add_argument(
        "--extra-views",
        type=int,
        default=0,
        metavar="N",
        help="also score against N further renders of the same object, taken from "
        "the ShapeNet cameras.npz beside the image. One silhouette leaves depth "
        "free, so the pose search finds the angle that hides a wrong one; a "
        "second view has to be explained by the same object in the same pose",
    )
    run.add_argument(
        "--families",
        choices=("all", "ellipsoid"),
        default="all",
        help="'ellipsoid' restricts to superellipsoids, which is what SuperDec "
        "predicts (default: all four families)",
    )
    run.add_argument(
        "--known-camera",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="tell the model the photo's camera from the ShapeNet cameras.npz "
        "beside it, when there is one, instead of asking it to estimate one (default on)",
    )
    run.add_argument(
        "--review-model",
        default=None,
        metavar="MODEL",
        help="grade every round on the VLM rubric with this model (same backend), "
        "feed the grade back and count it in the score; off by default",
    )
    run.add_argument(
        "--review-samples",
        type=int,
        default=TEACHER_REVIEW_SAMPLES,
        metavar="N",
        help=f"independent review grades per round, the score counting their mean (default {TEACHER_REVIEW_SAMPLES})",
    )
    _add_llm_args(run)
    run.set_defaults(func=cmd_run)

    srv = sub.add_parser("serve", help="PhysDec-Evolved: two model calls, no feedback")
    srv.add_argument("images", nargs="+", help="the photos; the first is the primary view")
    srv.add_argument("--components", default="paper",
                     help="'paper' (PhysDec-Evolved as evaluated: prompts/evolved/8cab1224ae2a.json with its "
                          "library), another GEPA export, a JSON of the four components, or an unevolved "
                          "seed: seed_current, seed_current_ext, seed_round1, seed_round2 (default: paper)")
    srv.add_argument("--variant", choices=("loop", "serving", "loop_ext", "serving_ext"), default=None,
                     help="frozen-text variant (*_ext offers tapers, bends, tubes and rings); default: the "
                          "export's, else the seed's")
    srv.add_argument("--library", default=None,
                     help="snapshot dir or hash, or none; default: the export's, else none")
    srv.add_argument("--out", required=True)
    srv.add_argument("--max-primitives", type=int, default=14)
    srv.add_argument("--no-render", action="store_true",
                     help="skip primitives.obj and the materials.png preview (local rendering, no model calls)")
    srv.add_argument("--known-camera", action=argparse.BooleanOptionalAction, default=True,
                     help="tell the model the first photo's camera from the ShapeNet cameras.npz beside it, "
                     "when there is one, instead of asking it to estimate one (default on)")
    _add_llm_args(srv)
    srv.set_defaults(func=cmd_serve)

    batch = sub.add_parser("batch", help="run over a directory of images")
    batch.add_argument("dir")
    batch.add_argument("--out", default="runs/batch")
    batch.add_argument("--limit", type=int, default=None)
    batch.add_argument(
        "--one-view-per-model", action="store_true",
        help="ShapeNet ships 24 renderings per model; keep only the first",
    )
    batch.add_argument("--rounds", type=int, default=3)
    batch.add_argument("--max-primitives", type=int, default=14)
    batch.add_argument("--resolution", type=int, default=240)
    _add_llm_args(batch)
    batch.set_defaults(func=cmd_batch)

    sample = sub.add_parser("sample", help="list images from the downloaded subset")
    sample.add_argument("--data", default="data/ShapeNet")
    sample.add_argument("--category", default=None)
    sample.add_argument("-n", type=int, default=5)
    sample.add_argument("--seed", type=int, default=0)
    sample.set_defaults(func=cmd_sample)

    dl = sub.add_parser("download", help="fetch the ShapeNet subset")
    dl.add_argument("--out", default="data/ShapeNet")
    dl.add_argument("--categories", nargs="*", default=None)
    dl.add_argument("--per-category", type=int, default=20)
    dl.add_argument("--views", type=int, default=4)
    dl.set_defaults(func=cmd_download)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
