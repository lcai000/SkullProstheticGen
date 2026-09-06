"""Generate defect samples for visual inspection."""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import trimesh

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "fracturing"))

from processor.process_break import breaker, compute_tool_surface_percent


def main(args):
    logging.basicConfig(level=logging.DEBUG, format="%(levelname)s: %(message)s")
    dataset = Path(args.dataset_dir).resolve()
    if not (dataset / "simplification_report.json").exists():
        raise SystemExit(
            f"fracture requires a simplified dataset: missing {dataset / 'simplification_report.json'}"
        )
    inputs = []
    for filename, relative in (
        ("model_waterproofed.obj", "derived/watertight"),
        ("model_normalized.obj", "models"),
        ("model_c.obj", "derived/complete"),
    ):
        inputs = sorted(dataset.glob(f"{args.category}/*/{relative}/{filename}"))
        if inputs:
            break
    if not inputs:
        raise SystemExit(f"no usable model meshes found under {dataset / args.category}")
    if args.instance:
        inputs = [
            path
            for path in inputs
            if path.parents[len(relative.split("/"))].name == args.instance
        ]
        if not inputs:
            raise SystemExit(f"instance not found: {args.instance}")

    source = inputs[args.index]
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    complete_mesh = trimesh.load(str(source), force="mesh")
    for fracture_index in range(1, args.fractures + 1):
        fracture_output = output / f"fracture_{fracture_index}"
        fracture_output.mkdir(parents=True, exist_ok=True)
        broken = fracture_output / "broken.obj"
        restoration = fracture_output / "restoration.obj"
        tool = fracture_output / "tool.obj"

        breaker(
            f_in=str(source),
            f_out=str(broken),
            f_restoration=str(restoration),
            f_tool=str(tool),
            save_meta=True,
            max_break=args.max_break,
            min_break=args.min_break,
            num_components=None,
            break_method="surface-area",
            max_overall_retries=20,
            max_single_retries=8,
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
            overwrite=True,
        )
        metadata = fracture_output / "broken.npz"
        replicator = dict(np.load(metadata))
        print(
            f"Fracture {fracture_index}: covered original surface ratio: "
            f"{compute_tool_surface_percent(complete_mesh, replicator):.4f}"
        )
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
    parser = argparse.ArgumentParser(description="Generate localized defect samples.")
    parser.add_argument("--dataset_dir", default=REPO_ROOT / "data/files/objects/dataset", type=Path)
    parser.add_argument("--category", default="objects")
    parser.add_argument("--instance", default=None)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--fractures", type=int, default=10)
    parser.add_argument("--output_dir", default=REPO_ROOT / "output/test_fracture", type=Path)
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
    main(parser.parse_args())
