"""Decimate normalized object meshes while preserving the dataset layout."""

import argparse
import json
import shutil
from pathlib import Path

import trimesh


def simplify_mesh(mesh, target_faces):
    if len(mesh.faces) <= target_faces:
        return mesh.copy()
    try:
        return mesh.simplify_quadric_decimation(face_count=target_faces)
    except TypeError:
        return mesh.simplify_quadric_decimation(target_faces)


def simplify_dataset(input_dir, output_dir, target_faces, overwrite, in_place, category):
    source_root = Path(input_dir)
    destination_root = source_root if in_place else Path(output_dir)
    inputs = sorted(source_root.glob(f"{category}/*/models/model_normalized.obj"))
    if not inputs:
        raise ValueError(f"no staged meshes found under {source_root / category}")
    if in_place and output_dir is not None:
        raise ValueError("do not combine --in-place with --output_dir")

    report = []
    for source in inputs:
        relative = source.relative_to(source_root)
        destination = destination_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists() and not overwrite and not in_place:
            raise FileExistsError(f"destination exists: {destination}")

        mesh = trimesh.load(str(source), force="mesh")
        faces_before = len(mesh.faces)
        simplified = simplify_mesh(mesh, target_faces)
        simplified.remove_unreferenced_vertices()
        simplified.fix_normals()
        simplified.export(str(destination), file_type="obj")

        report.append(
            {
                "mesh": str(relative),
                "faces_before": int(faces_before),
                "faces_after": int(len(simplified.faces)),
                "vertices_after": int(len(simplified.vertices)),
                "watertight_after": bool(simplified.is_watertight),
            }
        )
        print(
            f"{relative}: {faces_before} -> {len(simplified.faces)} faces, "
            f"watertight={simplified.is_watertight}"
        )

    if not in_place:
        destination_root.mkdir(parents=True, exist_ok=True)
        for metadata in ("split.json", "manifest.json"):
            source_metadata = source_root / metadata
            destination_metadata = destination_root / metadata
            if source_metadata.exists() and source_metadata.resolve() != destination_metadata.resolve():
                shutil.copy2(source_metadata, destination_root / metadata)

    report_path = destination_root / "simplification_report.json"
    report_path.write_text(
        json.dumps({"target_faces": target_faces, "meshes": report}, indent=2)
        + "\n"
    )
    print(f"\nReport: {report_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Simplify normalized staged object meshes."
    )
    parser.add_argument("-i", "--input_dir", required=True)
    parser.add_argument("-o", "--output_dir", default=None)
    parser.add_argument("--target_faces", type=int, default=50000)
    parser.add_argument("--category", default="objects")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--in-place", action="store_true", help="Replace input normalized meshes."
    )
    args = parser.parse_args()
    if not args.in_place and args.output_dir is None:
        raise SystemExit("specify --output_dir or use --in-place")
    simplify_dataset(
        args.input_dir,
        args.output_dir,
        args.target_faces,
        args.overwrite,
        args.in_place,
        args.category,
    )
