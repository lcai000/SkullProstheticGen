#!/usr/bin/env python3
"""Report the current stage of the skull data-preparation pipeline."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Stage:
    name: str
    description: str
    complete: bool
    detail: str


def count_files(root: Path, pattern: str) -> int:
    return sum(1 for path in root.glob(pattern) if path.is_file())


def build_report(dataset_dir: Path, category: str, breaks: int) -> list[Stage]:
    root = dataset_dir.resolve()
    object_root = root / category
    staged = count_files(object_root, "*/models/model_normalized.obj")
    split_ready = (root / "split.json").is_file() and (root / "manifest.json").is_file()

    simplified = count_files(object_root, "*/models/model_normalized.obj")
    simplified_ready = (root / "simplification_report.json").is_file() and simplified > 0

    repaired = count_files(
        object_root, "*/derived/watertight/model_waterproofed.obj"
    )
    complete = count_files(object_root, "*/derived/complete/model_c.obj")
    expected_breaks = staged * breaks
    broken = count_files(object_root, "*/fractures/*/model_b_*.obj")
    restoration = count_files(object_root, "*/fractures/*/model_r_*.obj")
    samples = count_files(object_root, "*/samples/model_*_sampled.npz")
    complete_sdf = count_files(object_root, "*/derived/complete/model_*_sdf.npz")
    broken_sdf = count_files(object_root, "*/fractures/*/model_b_*_sdf.npz")
    restoration_sdf = count_files(object_root, "*/fractures/*/model_r_*_sdf.npz")
    spline_sdf = count_files(object_root, "*/fractures/*/model_spline_*_sdf.npz")
    packaged = all(
        (root / f"{category}_{split}.pkl").is_file()
        for split in ("train", "val", "test")
    )

    return [
        Stage("stage objects", "staged objects and split", split_ready and staged > 0, f"{staged} objects"),
        Stage("simplify", "simplified working dataset", simplified_ready, f"report={'yes' if simplified_ready else 'no'}"),
        Stage("repair", "watertight mesh copies", repaired == staged and staged > 0, f"{repaired}/{staged}"),
        Stage("normalize", "complete unit-cube meshes", complete == staged and staged > 0, f"{complete}/{staged}"),
        Stage("fracture", "broken and restoration meshes", broken == expected_breaks and restoration == expected_breaks and expected_breaks > 0, f"broken={broken}/{expected_breaks}, restoration={restoration}/{expected_breaks}"),
        Stage("sample", "query-point sets", samples == expected_breaks and expected_breaks > 0, f"{samples}/{expected_breaks}"),
        Stage("sdf", "complete, broken, and restoration SDFs", complete_sdf == expected_breaks and broken_sdf == expected_breaks and restoration_sdf == expected_breaks and expected_breaks > 0, f"complete={complete_sdf}/{expected_breaks}, broken={broken_sdf}/{expected_breaks}, restoration={restoration_sdf}/{expected_breaks}"),
        Stage("spline", "spline break features", spline_sdf == expected_breaks and expected_breaks > 0, f"{spline_sdf}/{expected_breaks}"),
        Stage("package", "train/validation/test pickle files", packaged, "complete" if packaged else "missing one or more pickle files"),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check which skull data-preparation stage is current."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("data/files/objects/skull_dataset"),
        help="Dataset directory to inspect (default: data/files/objects/skull_dataset).",
    )
    parser.add_argument("--category", default="objects")
    parser.add_argument("--breaks", type=int, default=10)
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    args = parser.parse_args()

    stages = build_report(args.dataset_dir, args.category, args.breaks)
    completed = 0
    for stage in stages:
        if stage.complete:
            completed += 1
        else:
            break

    if args.json:
        print(json.dumps({"dataset_dir": str(args.dataset_dir.resolve()), "current_stage": stages[completed].name if completed < len(stages) else "complete", "stages": [stage.__dict__ for stage in stages]}, indent=2))
        return 0

    current = stages[completed].name if completed < len(stages) else "complete"
    print(f"Dataset: {args.dataset_dir.resolve()}")
    print(f"Current stage: {current}")
    for index, stage in enumerate(stages, start=1):
        marker = "OK" if stage.complete else "--"
        print(f"{marker} {index}. {stage.name}: {stage.description} ({stage.detail})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
