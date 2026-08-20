"""Generate fractures for every staged object using waterproofed meshes.

This is the batch version of ``data/scripts/test_fracture.py``. It deliberately
does not sample points or compute SDFs. Existing fracture artifacts are skipped
unless ``--overwrite`` is supplied.
"""

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "fracturing"))

from processor.process_break import breaker  # noqa: E402
from processor.shapenet import ShapeNetObject  # noqa: E402
from processor.utils import GracefulProcessPoolExecutor  # noqa: E402


def _load_objects(dataset_dir, split_path):
    split = json.loads(split_path.read_text())
    identifiers = []
    for split_name in ("id_train_list", "id_val_list", "id_test_list"):
        identifiers.extend(split.get(split_name, []))
    if not identifiers:
        raise ValueError(f"no objects found in split file: {split_path}")
    return [
        ShapeNetObject(str(dataset_dir), class_id, instance_id)
        for class_id, instance_id in identifiers
    ]


def prepare_dataset(
    dataset_dir,
    split_path=None,
    breaks=10,
    threads=1,
    overwrite=False,
    min_break=0.05,
    max_break=0.12,
    defect_min_scale=0.10,
    defect_max_scale=0.40,
    defect_min_depth=0.008,
    defect_max_depth=0.03,
    defect_penetration=0.12,
    surface_region="cranial_vault",
    region_height_min=0.58,
    region_front_axis="y",
    region_front_side="min",
    region_front_margin=0.45,
    region_front_normal_limit=0.10,
    region_hull_clearance=0.035,
    region_downward_normal_limit=0.10,
    defect_subdivisions=5,
    defect_aspect_min=0.30,
    defect_aspect_max=0.80,
):
    """Generate the configured fractures for every object in all splits."""
    dataset_dir = Path(dataset_dir).resolve()
    split_path = Path(split_path or dataset_dir / "split.json").resolve()
    if not dataset_dir.is_dir():
        raise ValueError(f"dataset directory does not exist: {dataset_dir}")
    if not split_path.is_file():
        raise ValueError(f"split file does not exist: {split_path}")
    if breaks < 1 or threads < 1:
        raise ValueError("breaks and threads must be positive")

    objects = _load_objects(dataset_dir, split_path)
    for obj in objects:
        obj.build_dirs()
        source = Path(obj.path_waterproofed())
        complete = Path(obj.path_c())
        if not source.is_file():
            raise FileNotFoundError(f"missing waterproofed model: {source}")
        if overwrite or not complete.exists():
            shutil.copy2(source, complete)

    with GracefulProcessPoolExecutor(max_workers=threads) as executor:
        total = len(objects) * breaks
        completed = 0
        for obj in objects:
            for index in range(1, breaks + 1):
                fracture_index = index - 1
                broken = Path(obj.path_b(fracture_index))
                restoration = Path(obj.path_r(fracture_index))
                tool = Path(obj.path_tool(fracture_index))
                metadata = broken.with_suffix(".npz")
                outputs = (broken, restoration, tool, metadata)
                if overwrite or not all(path.exists() for path in outputs):
                    logging.info(
                        "Starting fracture %d/%d: %s [break %d/%d]",
                        completed + 1,
                        total,
                        obj.instance_id,
                        index,
                        breaks,
                    )
                    executor.graceful_submit(
                        breaker,
                        f_in=str(obj.path_c()),
                        f_out=str(broken),
                        f_restoration=str(restoration),
                        f_tool=str(tool),
                        save_meta=True,
                        max_break=max_break,
                        min_break=min_break,
                        num_components=None,
                        break_method="surface-area",
                        max_overall_retries=20,
                        max_single_retries=8,
                        defect_min_scale=defect_min_scale,
                        defect_max_scale=defect_max_scale,
                        defect_min_depth=defect_min_depth,
                        defect_max_depth=defect_max_depth,
                        defect_penetration=defect_penetration,
                        surface_region=surface_region,
                        region_height_min=region_height_min,
                        region_front_axis=region_front_axis,
                        region_front_side=region_front_side,
                        region_front_margin=region_front_margin,
                        region_front_normal_limit=region_front_normal_limit,
                        region_hull_clearance=region_hull_clearance,
                        region_downward_normal_limit=region_downward_normal_limit,
                        defect_subdivisions=defect_subdivisions,
                        defect_aspect_min=defect_aspect_min,
                        defect_aspect_max=defect_aspect_max,
                        overwrite=True,
                    )
                    completed += 1
                    logging.info(
                        "Completed fracture %d/%d: %s [break %d/%d]",
                        completed,
                        total,
                        obj.instance_id,
                        index,
                        breaks,
                    )
                else:
                    completed += 1
        executor.graceful_finish()

        if executor.exceptions_log:
            logging.error("Fracture failures: %s", dict(executor.exceptions_log))

    logging.info(
        "Prepared %d objects x %d fractures under %s",
        len(objects),
        breaks,
        dataset_dir,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_dir", type=Path, required=True)
    parser.add_argument("--split", dest="split_path", type=Path)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--fractures", type=int, default=10)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--min_break", type=float, default=0.05)
    parser.add_argument("--max_break", type=float, default=0.12)
    parser.add_argument("--defect_min_scale", type=float, default=0.10)
    parser.add_argument("--defect_max_scale", type=float, default=0.40)
    parser.add_argument("--defect_min_depth", type=float, default=0.008)
    parser.add_argument("--defect_max_depth", type=float, default=0.03)
    parser.add_argument("--defect_penetration", type=float, default=0.12)
    parser.add_argument("--surface_region", choices=["cranial_vault", "top_sides", "all"], default="cranial_vault")
    parser.add_argument("--region_height_min", type=float, default=0.58)
    parser.add_argument("--region_front_axis", choices=["x", "y"], default="y")
    parser.add_argument("--region_front_side", choices=["min", "max"], default="min")
    parser.add_argument("--region_front_margin", type=float, default=0.45)
    parser.add_argument("--region_front_normal_limit", type=float, default=0.10)
    parser.add_argument("--region_hull_clearance", type=float, default=0.035)
    parser.add_argument("--region_downward_normal_limit", type=float, default=0.10)
    parser.add_argument("--defect_subdivisions", type=int, default=5)
    parser.add_argument("--defect_aspect_min", type=float, default=0.30)
    parser.add_argument("--defect_aspect_max", type=float, default=0.80)
    args = parser.parse_args()
    prepare_dataset(
        dataset_dir=args.dataset_dir,
        split_path=args.split_path,
        breaks=args.fractures,
        threads=args.threads,
        overwrite=args.overwrite,
        min_break=args.min_break,
        max_break=args.max_break,
        defect_min_scale=args.defect_min_scale,
        defect_max_scale=args.defect_max_scale,
        defect_min_depth=args.defect_min_depth,
        defect_max_depth=args.defect_max_depth,
        defect_penetration=args.defect_penetration,
        surface_region=args.surface_region,
        region_height_min=args.region_height_min,
        region_front_axis=args.region_front_axis,
        region_front_side=args.region_front_side,
        region_front_margin=args.region_front_margin,
        region_front_normal_limit=args.region_front_normal_limit,
        region_hull_clearance=args.region_hull_clearance,
        region_downward_normal_limit=args.region_downward_normal_limit,
        defect_subdivisions=args.defect_subdivisions,
        defect_aspect_min=args.defect_aspect_min,
        defect_aspect_max=args.defect_aspect_max,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    main()
