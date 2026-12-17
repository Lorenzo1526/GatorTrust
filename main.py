"""Train, evaluate or replay GatorTrust from the repository root."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from threadpoolctl import threadpool_limits

from GatorTrust import FieldInputs, fit, replay
from gatortrust.model.field_pipeline import configuration, resolve_device
from utils import load_section, sha256


def options(argv):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--demo", type=int, choices=range(2, 6), help="Number of synthetic assays to generate"
    )
    source.add_argument(
        "--modality",
        action="append",
        metavar="NAME=FILE.h5ad",
        help="Aligned assay, repeat 2 to 5 times",
    )
    source.add_argument("--inputs", type=Path, help="Trusted, processed inputs.pt")
    source.add_argument(
        "--replay", type=Path, help="Saved run directory for same-section prediction"
    )
    p.add_argument("--output", type=Path, required=True, help="New or empty output directory")
    p.add_argument("--device", help="auto, cpu, cuda or cuda:N")
    p.add_argument(
        "--reference", type=Path, help="Domain annotations in a TSV (spot_id, label) or NPZ"
    )
    p.add_argument("--annotation-key", help="AnnData obs labels (default: annotation)")
    p.add_argument(
        "--processed",
        action="store_true",
        default=None,
        help="Use already reduced features from X, skipping count preprocessing",
    )
    p.add_argument("--counts-layer", help="Raw count layer in every assay (default: X)")
    p.add_argument("--rscript", help="Rscript executable with the mclust package")
    p.add_argument("--dataset", help="Section ID for .h5ad files")
    p.add_argument(
        "--n-domains",
        type=int,
        help="Fixed K for unannotated inputs. Annotations determine K when available",
    )
    p.add_argument("--readout", choices=("mclust",), help="Spatial clustering (default: mclust)")
    p.add_argument("--seed", type=int, help="Training and default readout seed")
    p.add_argument("--readout-seed", type=int, help="Independent clustering seed")
    p.add_argument("--teacher-epochs", type=int)
    p.add_argument("--student-epochs", type=int)
    p.add_argument("--threads", type=int, help="CPU threads")
    p.add_argument("--spatial-k", type=int, help="Student and input spatial neighbors (default: 8)")
    p.add_argument("--molecular-k", type=int, help="Molecular graph k for .h5ad files (10)")
    p.add_argument("--config", type=Path, help="Partial training configuration, YAML or JSON")
    args = p.parse_args(argv)
    if args.replay:
        if any(
            v is not None
            for k, v in vars(args).items()
            if k not in {"output", "device", "reference", "replay"}
        ):
            p.error("Replay accepts only --output, --device and --reference")
    if not args.modality and (args.processed or args.counts_layer or args.annotation_key):
        p.error("Count and annotation options require --modality")
    if args.reference and args.annotation_key:
        p.error("Choose either --reference or --annotation-key")
    if args.demo and (args.reference or args.n_domains is not None or args.dataset):
        p.error("Demo generates its own labels. Use --modality for custom inputs.")
    if args.inputs and any(v is not None for v in (args.dataset, args.spatial_k, args.molecular_k)):
        p.error("A bundle already has an ID and fixed graphs")
    return args


def run(args):
    cfg = configuration(args.config)
    device = resolve_device(args.device or ("cpu" if args.demo else cfg["device"]))
    if args.replay:
        return replay(args.replay, args.output, device=device, reference=args.reference)
    cfg["device"] = device
    if args.demo:
        from Data.simulate import generate

        with TemporaryDirectory(prefix="gatortrust-demo-") as tmp:
            directory = Path(tmp)
            generate(directory)
            return _train(args, cfg, directory)
    return _train(args, cfg)


def _train(args, cfg, demo_dir=None):
    k = args.n_domains
    ro = {}
    provenance = {}
    reference = args.reference
    specs = args.modality
    if demo_dir is not None:
        specs = [
            f"{m}={demo_dir}/{m}.h5ad"
            for m in ("RNA", "ADT", "ATAC", "H3K27ac", "H3K27me3")[: args.demo]
        ]
        reference = demo_dir / "labels.tsv"
        provenance["synthetic"] = True
    if args.threads is not None:
        cfg["threads"] = args.threads
    if args.seed is not None:
        cfg["seed"] = args.seed
    for option in ["teacher_epochs", "student_epochs"]:
        if getattr(args, option) is not None:
            cfg["train"][option] = getattr(args, option)
    if args.rscript:
        ro["rscript"] = args.rscript
    if args.readout:
        ro["method"] = args.readout
    if args.readout_seed is not None:
        ro["seed"] = args.readout_seed
    if cfg["threads"] < 1:
        raise ValueError("Specify a positive thread count")
    torch.set_num_threads(cfg["threads"])
    with threadpool_limits(limits=cfg["threads"]):
        if args.inputs:
            inp = FieldInputs.load(args.inputs)
            provenance["bundle_sha256"] = sha256(args.inputs)
        else:
            if args.spatial_k is not None:
                cfg["student"]["neighbors"] = args.spatial_k
            sk = cfg["student"]["neighbors"]
            mk = 10 if args.molecular_k is None else args.molecular_k
            inp, annotation, details = load_section(
                specs,
                args.dataset or ("synthetic" if args.demo else "section"),
                sk,
                mk,
                processed=bool(args.processed or demo_dir),
                counts_layer=args.counts_layer,
                annotation_key=None if reference else (args.annotation_key or "annotation"),
                seed=cfg["seed"],
            )
            if args.annotation_key and annotation is None:
                raise ValueError("Requested annotation column is absent in all assays")
            if annotation is not None:
                reference = annotation
                provenance["annotation_key"] = args.annotation_key or "annotation"
            provenance.update(
                preprocessing=details,
                spatial_k=sk,
                molecular_k=mk,
                files_sha256={s.split("=", 1)[0]: sha256(s.split("=", 1)[1]) for s in specs},
            )
        if (
            k is None
            and reference is None
            and cfg["clustering"]["n_domains"] is None
            and (args.readout or args.readout_seed is not None)
        ):
            raise ValueError("For clustering, supply annotations or --n-domains")
        return fit(
            inp, args.output, cfg, k=k, clustering=ro, reference=reference, origin=provenance
        )


def main(argv=None):
    args = options(argv)
    result = run(args)
    print(
        json.dumps(
            {
                k: result[k]
                for k in ("model_name", "dataset", "modalities", "spots", "K", "metrics")
                if k in result
            },
            indent=2,
        )
    )
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
