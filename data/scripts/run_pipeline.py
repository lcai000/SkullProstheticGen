"""Run one resumable preprocessing or training stage at a time."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
FRACTURING_DIR = REPO_ROOT / "fracturing"
DEEPJOIN_DIR = REPO_ROOT / "deepjoin"


def run(command, cwd, env):
    print("\n$", " ".join(str(part) for part in command), flush=True)
    subprocess.run(command, cwd=cwd, env=env, check=True)


def paths(args):
    dataset = Path(args.dataset_dir).resolve()
    category = args.category
    split = dataset / "split.json"
    return dataset, category, split


def process_stage(args, operation, extra=()):
    dataset, _, split = paths(args)
    if not split.exists():
        raise SystemExit(f"missing split file: {split}; run prepare first")
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["DATADIR"] = str(dataset)
    env["DEEPJOIN_SAMPLE_POINTS"] = str(args.sample_points)
    env["DEEPJOIN_SDF_SURFACE_POINTS"] = str(args.sdf_surface_points)
    env["DEEPJOIN_SDF_CONTAINMENT_CHUNK_SIZE"] = str(
        args.sdf_containment_chunk_size
    )
    command = [
        sys.executable,
        "-u",
        "-m",
        "processor.process",
        dataset,
        split,
        operation,
        "-t",
        str(args.threads),
        "--breaks",
        str(args.breaks),
    ] + list(extra)
    if args.debug:
        command.append("--debug")
    if args.quiet:
        command.append("--quiet")
    if args.logfile:
        command.extend(["--log", str(args.logfile.resolve())])
    if args.failure_log:
        command.extend(["--failure-log", str(args.failure_log.resolve())])
    if args.overwrite:
        command.append("--overwrite")
    print(
        "Starting {} stage: {} break(s) each, {} worker(s)".format(
            operation.replace("process_", ""),
            args.breaks,
            args.threads,
        ),
        flush=True,
    )
    run(command, FRACTURING_DIR, env)


def prepare(args):
    if not args.normalized_dir:
        raise SystemExit("--normalized_dir is required for prepare")
    dataset, category, _ = paths(args)
    command = [
        sys.executable,
        REPO_ROOT / "data/scripts/prepare_dataset.py",
        "-i",
        args.normalized_dir,
        "-o",
        dataset,
        "--category",
        category,
    ]
    if args.overwrite:
        command.append("--overwrite")
    run(command, REPO_ROOT, os.environ.copy())


def repair(args):
    dataset, category, _ = paths(args)
    command = [
        sys.executable,
        REPO_ROOT / "data/scripts/watertight.py",
        "-i",
        dataset,
        "--category",
        category,
    ]
    if args.overwrite:
        command.append("--overwrite")
    run(command, REPO_ROOT, os.environ.copy())


def fracture(args):
    dataset, _, _ = paths(args)
    if not (dataset / "simplification_report.json").exists():
        raise SystemExit(
            f"fracture requires a simplified dataset: missing {dataset / 'simplification_report.json'}"
        )
    process_stage(
        args,
        "process_break",
        (
            "--min_break",
            str(args.min_break),
            "--max_break",
            str(args.max_break),
            "--defect_min_scale",
            str(args.defect_min_scale),
            "--defect_max_scale",
            str(args.defect_max_scale),
            "--defect_min_depth",
            str(args.defect_min_depth),
            "--defect_max_depth",
            str(args.defect_max_depth),
            "--defect_penetration",
            str(args.defect_penetration),
            "--surface_region",
            args.surface_region,
            "--region_height_min",
            str(args.region_height_min),
            "--region_front_axis",
            args.region_front_axis,
            "--region_front_side",
            args.region_front_side,
            "--region_front_margin",
            str(args.region_front_margin),
            "--region_front_normal_limit",
            str(args.region_front_normal_limit),
            "--region_hull_clearance",
            str(args.region_hull_clearance),
            "--region_downward_normal_limit",
            str(args.region_downward_normal_limit),
            "--defect_subdivisions",
            str(args.defect_subdivisions),
            "--defect_aspect_min",
            str(args.defect_aspect_min),
            "--defect_aspect_max",
            str(args.defect_aspect_max),
            "--break_method",
            "surface-area",
        ),
    )


def package(args):
    dataset, category, split = paths(args)
    env = os.environ.copy()
    env["DATADIR"] = str(dataset)
    run(
        [
            DEEPJOIN_DIR / "scripts/build.sh",
            dataset,
            split,
            dataset / category,
            str(args.breaks),
        ],
        DEEPJOIN_DIR,
        env,
    )


def write_specs(args):
    dataset, category, _ = paths(args)
    experiment = Path(args.experiment_dir).resolve()
    experiment.mkdir(parents=True, exist_ok=True)
    specs = {
        "Description": "DeepJoin object repair experiment",
        "DataSource": str(dataset),
        "TrainSplit": str(dataset / f"{category}_train.pkl"),
        "ValSplit": str(dataset / f"{category}_val.pkl"),
        "TestSplit": str(dataset / f"{category}_test.pkl"),
        "NetworkArch": "decoder_z_lb_both_leaky_n_sdf",
        "CodeLength": 256,
        "BreakCodeLength": 128,
        "NetworkSpecs": {"dims": [256] * 6, "latent_in": [3], "use_tanh": False},
        "SubnetSpecs": {"subnet_dims": [128, 128, 128]},
        "NumEpochs": args.epochs,
        "SnapshotFrequency": 100,
        "AdditionalSnapshots": [],
        "ValEvery": 1,
        "ScenesPerBatch": 1,
        "SamplesPerScene": 50000,
        "DataLoaderThreads": 1,
        "UniformRatio": 0.2,
        "UseNormals": True,
        "UseOccupancy": False,
        "BRLoss": True,
        "BreakLoss": True,
        "LambdaSDFLoss": 1.0,
        "LambdaNormLoss": 0.1,
        "SDFNormWarmup": 100,
        "ClampingDistance": 0.1,
        "CodeRegularization": True,
        "CodeRegularizationLambda": 1e-4,
        "CodeRegularizationWarmup": 100,
        "LearningRateSchedule": [
            {"Type": "Warmup", "Initial": 0.0001, "Final": 0.0005, "Length": 100},
            {"Type": "Warmup", "Initial": 0.001, "Final": 0.005, "Length": 100},
            {"Type": "Warmup", "Initial": 0.001, "Final": 0.005, "Length": 100},
        ],
    }
    path = experiment / "specs.json"
    path.write_text(json.dumps(specs, indent=2) + "\n")
    print(f"Training specification: {path}")


def train(args):
    env = os.environ.copy()
    env["DATADIR"] = str(Path(args.dataset_dir).resolve())
    run(
        [
            sys.executable,
            "python/train.py",
            "--experiment",
            Path(args.experiment_dir).resolve(),
            "--batch_split",
            str(args.batch_split),
        ],
        DEEPJOIN_DIR,
        env,
    )


def add_common(parser):
    parser.add_argument("--dataset_dir", default=REPO_ROOT / "data/files/objects/dataset", type=Path)
    parser.add_argument("--category", default="objects")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--breaks", type=int, default=5)
    parser.add_argument(
        "--sample_points",
        type=int,
        default=500_000,
        help="Query points per fracture sample. Existing SDF runs use the count stored in each sample file.",
    )
    parser.add_argument("--sdf_surface_points", type=int, default=500_000)
    parser.add_argument(
        "--sdf_containment_chunk_size",
        type=int,
        default=4_096,
        help="Points per inside/outside test batch. Lower values reduce peak RAM.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Show detailed per-object and per-stage processing logs.",
    )
    parser.add_argument("--quiet", action="store_true", help="Show warnings only.")
    parser.add_argument(
        "--log",
        dest="logfile",
        type=Path,
        help="Also write processor logs to this file.",
    )
    parser.add_argument(
        "--failure-log",
        dest="failure_log",
        type=Path,
        default=REPO_ROOT / "spline_failures.log",
        help="File for failed jobs (default: spline_failures.log).",
    )


def main():
    parser = argparse.ArgumentParser(description="Run independent object-data pipeline stages.")
    subparsers = parser.add_subparsers(dest="stage", required=True)
    prepare_parser = subparsers.add_parser("prepare")
    add_common(prepare_parser)
    prepare_parser.add_argument("--normalized_dir", type=Path)
    prepare_parser.set_defaults(func=prepare)
    repair_parser = subparsers.add_parser("repair")
    add_common(repair_parser)
    repair_parser.set_defaults(func=repair)
    fracture_parser = subparsers.add_parser("fracture")
    add_common(fracture_parser)
    fracture_parser.add_argument("--min_break", type=float, default=0.05)
    fracture_parser.add_argument("--max_break", type=float, default=0.10)
    fracture_parser.add_argument("--defect_min_scale", type=float, default=0.10)
    fracture_parser.add_argument("--defect_max_scale", type=float, default=0.40)
    fracture_parser.add_argument("--defect_min_depth", type=float, default=0.004)
    fracture_parser.add_argument("--defect_max_depth", type=float, default=0.018)
    fracture_parser.add_argument("--defect_penetration", type=float, default=0.10)
    fracture_parser.add_argument("--surface_region", choices=["cranial_vault", "top_sides", "all"], default="cranial_vault")
    fracture_parser.add_argument("--region_height_min", type=float, default=0.58)
    fracture_parser.add_argument("--region_front_axis", choices=["x", "y"], default="y")
    fracture_parser.add_argument("--region_front_side", choices=["min", "max"], default="min")
    fracture_parser.add_argument("--region_front_margin", type=float, default=0.45)
    fracture_parser.add_argument("--region_front_normal_limit", type=float, default=0.10)
    fracture_parser.add_argument("--region_hull_clearance", type=float, default=0.035)
    fracture_parser.add_argument("--region_downward_normal_limit", type=float, default=0.10)
    fracture_parser.add_argument("--defect_subdivisions", type=int, default=5)
    fracture_parser.add_argument("--defect_aspect_min", type=float, default=0.40)
    fracture_parser.add_argument("--defect_aspect_max", type=float, default=1.00)
    fracture_parser.set_defaults(func=fracture)
    for name, operation in (("normalize", "process_normalize"), ("sample", "process_sample"), ("sdf", "process_sdf2"), ("spline", "process_spline")):
        stage_parser = subparsers.add_parser(name)
        add_common(stage_parser)
        stage_parser.set_defaults(func=lambda args, op=operation: process_stage(args, op))
    package_parser = subparsers.add_parser("package")
    add_common(package_parser)
    package_parser.set_defaults(func=package)
    for name, func in (("specs", write_specs), ("train", train)):
        stage_parser = subparsers.add_parser(name)
        add_common(stage_parser)
        stage_parser.add_argument("--experiment_dir", default=REPO_ROOT / "deepjoin/experiments/objects", type=Path)
        stage_parser.add_argument("--epochs", type=int, default=2000)
        stage_parser.add_argument("--batch_split", type=int, default=1)
        stage_parser.set_defaults(func=func)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
