"""Prepare the skull dataset and optionally start DeepJoin training."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
PREPARE_SCRIPT = REPO_ROOT / "data/scripts/prepare_skull_dataset.py"
WATERTIGHT_SCRIPT = REPO_ROOT / "data/scripts/watertight.py"
FRACTURING_DIR = REPO_ROOT / "fracturing"
DEEPJOIN_DIR = REPO_ROOT / "deepjoin"


def run(command, cwd, env, overwrite=False):
    if overwrite and "--overwrite" not in command:
        command.append("--overwrite")
    print("\n$", " ".join(str(part) for part in command))
    subprocess.run(command, cwd=cwd, env=env, check=True)


def write_specs(experiment_dir, dataset_dir, breaks, epochs):
    experiment_dir.mkdir(parents=True, exist_ok=True)
    specs = {
        "Description": "DeepJoin skull repair experiment",
        "DataSource": str(dataset_dir),
        "TrainSplit": str(dataset_dir / "skulls_train.pkl"),
        "ValSplit": str(dataset_dir / "skulls_val.pkl"),
        "TestSplit": str(dataset_dir / "skulls_test.pkl"),
        "NetworkArch": "decoder_z_lb_both_leaky_n_sdf",
        "CodeLength": 256,
        "BreakCodeLength": 128,
        "NetworkSpecs": {
            "dims": [256, 256, 256, 256, 256, 256],
            "latent_in": [3],
            "use_tanh": False,
        },
        "SubnetSpecs": {
            "subnet_dims": [128, 128, 128],
        },
        "NumEpochs": epochs,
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
    specs_path = experiment_dir / "specs.json"
    specs_path.write_text(json.dumps(specs, indent=2) + "\n")
    return specs_path


def main(args):
    dataset_dir = Path(args.dataset_dir).resolve()
    normalized_dir = Path(args.normalized_dir).resolve()
    experiment_dir = Path(args.experiment_dir).resolve()
    dataset_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["DATADIR"] = str(dataset_dir)
    env["DEEPJOIN_SDF_SURFACE_POINTS"] = str(args.sdf_surface_points)
    python = Path(sys.executable)

    split_file = dataset_dir / "skulls_split.json"
    model_inputs = list((dataset_dir / "skulls").glob("*/models/model_normalized.obj"))
    if not split_file.exists() or not model_inputs:
        run(
            [
                python,
                PREPARE_SCRIPT,
                "-i",
                normalized_dir,
                "-o",
                dataset_dir,
            ],
            REPO_ROOT,
            env,
            args.overwrite,
        )

    run(
        [python, WATERTIGHT_SCRIPT, "-i", dataset_dir],
        REPO_ROOT,
        env,
        args.overwrite,
    )

    for operation, extra in [
        ("process_normalize", []),
        (
            "process_break",
            [
                "--breaks",
                str(args.breaks),
                "--min_break",
                "0.05",
                "--max_break",
                "0.20",
            ],
        ),
        ("process_sample", ["--breaks", str(args.breaks)]),
        ("process_sdf2", ["--breaks", str(args.breaks)]),
        ("process_spline", ["--breaks", str(args.breaks)]),
    ]:
        command = [
            python,
            "-m",
            "processor.process",
            dataset_dir,
            split_file,
            operation,
            "-t",
            str(args.threads),
        ] + extra
        run(command, FRACTURING_DIR, env, args.overwrite)

    build_command = [
        DEEPJOIN_DIR / "scripts/build.sh",
        dataset_dir,
        split_file,
        dataset_dir / "skulls",
        str(args.breaks),
    ]
    run(build_command, DEEPJOIN_DIR, env)

    specs_path = write_specs(experiment_dir, dataset_dir, args.breaks, args.epochs)
    print(f"\nTraining specification: {specs_path}")
    print("Preprocessing and dataset packaging are complete.")

    if args.train:
        train_command = [
            python,
            "python/train.py",
            "--experiment",
            experiment_dir,
            "--batch_split",
            str(args.batch_split),
        ]
        run(train_command, DEEPJOIN_DIR, env)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run skull repair, fracturing, SDF preparation, packaging, and training setup."
    )
    parser.add_argument(
        "--normalized_dir",
        default=REPO_ROOT / "data/files/skulls/normalized",
        type=Path,
    )
    parser.add_argument(
        "--dataset_dir",
        default=REPO_ROOT / "data/files/skulls/dataset",
        type=Path,
    )
    parser.add_argument(
        "--experiment_dir",
        default=REPO_ROOT / "deepjoin/experiments/skulls",
        type=Path,
    )
    parser.add_argument("--breaks", type=int, default=5)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--batch_split", type=int, default=1)
    parser.add_argument(
        "--sdf_surface_points",
        type=int,
        default=1_000_000,
        help="Surface points per SDF job; lower this if RAM is limited.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--train", action="store_true", help="Start CUDA training after setup.")
    args = parser.parse_args()
    main(args)
