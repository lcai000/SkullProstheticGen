"""Generate one defect sample for visual inspection."""

import argparse
import sys
from pathlib import Path

import numpy as np
import trimesh

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "fracturing"))

from processor.process_break import breaker, compute_tool_surface_percent


def main(args):
    dataset = Path(args.dataset_dir).resolve()
    if not (dataset / "simplification_report.json").exists():
        raise SystemExit(
            f"fracture requires a simplified dataset: missing {dataset / 'simplification_report.json'}"
        )
    inputs = []
    for filename in ("model_waterproofed.obj", "model_normalized.obj", "model_c.obj"):
        inputs = sorted(dataset.glob(f"{args.category}/*/models/{filename}"))
        if inputs:
            break
    if not inputs:
        raise SystemExit(f"no usable model meshes found under {dataset / args.category}")
    if args.instance:
        inputs = [path for path in inputs if path.parts[-3] == args.instance]
        if not inputs:
            raise SystemExit(f"instance not found: {args.instance}")

    source = inputs[args.index]
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    broken = output / "broken.obj"
    restoration = output / "restoration.obj"
    tool = output / "tool.obj"

    breaker(
        f_in=str(source),
        f_out=str(broken),
        f_restoration=str(restoration),
        f_tool=str(tool),
        save_meta=True,
        max_break=args.max_break,
        min_break=args.min_break,
        break_method="surface-area",
        max_overall_retries=20,
        max_single_retries=8,
        defect_min_scale=args.defect_min_scale,
        defect_max_scale=args.defect_max_scale,
        defect_min_depth=args.defect_min_depth,
        defect_max_depth=args.defect_max_depth,
        surface_region=args.surface_region,
        region_height_min=args.region_height_min,
        region_front_axis=args.region_front_axis,
        region_front_side=args.region_front_side,
        region_front_margin=args.region_front_margin,
        region_hull_clearance=args.region_hull_clearance,
        region_downward_normal_limit=args.region_downward_normal_limit,
        defect_subdivisions=args.defect_subdivisions,
        overwrite=True,
    )
    complete_mesh = trimesh.load(str(source), force="mesh")
    metadata = output / "broken.npz"
    replicator = dict(np.load(metadata))
    print(f"Covered original surface ratio: {compute_tool_surface_percent(complete_mesh, replicator):.4f}")
    print(f"Surface point: {replicator['surface_point']}")
    print(f"Surface normal: {replicator['surface_normal']}")
    broken_mesh = trimesh.load(str(broken), force="mesh")
    print(
        f"Faces: source={len(complete_mesh.faces)}, broken={len(broken_mesh.faces)}; "
        f"area: source={complete_mesh.area:.6f}, broken={broken_mesh.area:.6f}"
    )
    print(f"Source: {source}")
    print(f"Broken: {broken}")
    print(f"Restoration: {restoration}")
    print(f"Tool: {tool}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate one localized defect sample.")
    parser.add_argument("--dataset_dir", default=REPO_ROOT / "data/files/objects/dataset", type=Path)
    parser.add_argument("--category", default="objects")
    parser.add_argument("--instance", default=None)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--output_dir", default=REPO_ROOT / "output/test_fracture", type=Path)
    parser.add_argument("--min_break", type=float, default=0.05)
    parser.add_argument("--max_break", type=float, default=0.10)
    parser.add_argument("--defect_min_scale", type=float, default=0.08)
    parser.add_argument("--defect_max_scale", type=float, default=0.20)
    parser.add_argument("--defect_min_depth", type=float, default=0.004)
    parser.add_argument("--defect_max_depth", type=float, default=0.018)
    parser.add_argument("--surface_region", choices=["cranial_vault", "top_sides", "all"], default="cranial_vault")
    parser.add_argument("--region_height_min", type=float, default=0.48)
    parser.add_argument("--region_front_axis", choices=["x", "y"], default="y")
    parser.add_argument("--region_front_side", choices=["min", "max"], default="max")
    parser.add_argument("--region_front_margin", type=float, default=0.18)
    parser.add_argument("--region_hull_clearance", type=float, default=0.035)
    parser.add_argument("--region_downward_normal_limit", type=float, default=-0.25)
    parser.add_argument("--defect_subdivisions", type=int, default=4)
    main(parser.parse_args())
