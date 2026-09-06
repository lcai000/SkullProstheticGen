"""Correct 180-degree orientation errors in normalized OBJ meshes."""

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree


ROTATIONS = {
    "identity": np.eye(3),
    "x180": np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]),
    "y180": np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]),
    "z180": np.array([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]]),
}


def rotation_error(vertices, reference_tree, rotation):
    rotated = vertices @ rotation
    distances, _ = reference_tree.query(rotated)
    return float(np.mean(distances**2))


def rotate_files(files, reference_path, output_dir=None, in_place=False):
    if output_dir is not None and in_place:
        raise ValueError("choose either --output_dir or --in-place, not both")
    if output_dir is None and not in_place:
        raise ValueError("specify --output_dir or --in-place")

    reference = trimesh.load(str(reference_path), force="mesh")
    reference_tree = cKDTree(np.asarray(reference.vertices, dtype=np.float64))
    destination_root = Path(output_dir) if output_dir else None
    if destination_root is not None:
        destination_root.mkdir(parents=True, exist_ok=True)

    manifest_path = (Path(files[0]).parent if in_place else destination_root) / "transforms.json"
    manifest = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())

    for file_path in files:
        source = Path(file_path)
        mesh = trimesh.load(str(source), force="mesh")
        vertices = np.asarray(mesh.vertices, dtype=np.float64)
        scores = {
            name: rotation_error(vertices, reference_tree, rotation)
            for name, rotation in ROTATIONS.items()
        }
        best_name = min(scores, key=scores.get)
        rotation = ROTATIONS[best_name]
        mesh.vertices = vertices @ rotation

        destination = source if in_place else destination_root / source.name
        mesh.export(str(destination), file_type="obj")
        print(f"{source.name}: selected {best_name} rotation ({scores[best_name]:.6g})")
        if best_name != "identity":
            print(f"  wrote: {destination}")

        key = source.name
        if key in manifest and "rotation" in manifest[key]:
            previous = np.asarray(manifest[key]["rotation"], dtype=np.float64)
            manifest[key]["rotation"] = (previous @ rotation).tolist()

    if manifest:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"Updated: {manifest_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fix 180-degree OBJ orientation errors using a reference mesh."
    )
    parser.add_argument("files", nargs="+", help="Normalized OBJ files to correct.")
    parser.add_argument(
        "-r",
        "--reference",
        required=True,
        help="Normalized reference OBJ, such as MedicalScan_Skull_TN.obj.",
    )
    parser.add_argument(
        "-o", "--output_dir", help="Write corrected files to this directory."
    )
    parser.add_argument(
        "--in-place", action="store_true", help="Replace the input OBJ files."
    )
    args = parser.parse_args()
    rotate_files(args.files, args.reference, args.output_dir, args.in_place)
