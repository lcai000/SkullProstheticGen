"""Normalize OBJ meshes to the coordinate convention used by DeepJoin.

Each mesh is centered at the center of its axis-aligned bounding box and
scaled so its largest bounding-box dimension is 1.0. The original mesh is
never modified. A JSON manifest stores the inverse transform for restoring
predicted geometry to the source coordinate system.
"""

import argparse
import json
import itertools
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree


def normalize_mesh(mesh):
    """Return a normalized mesh and the source-space inverse-transform data."""
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.vertices) == 0:
        raise ValueError("mesh has no vertices")

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    if not np.isfinite(vertices).all():
        raise ValueError("mesh contains non-finite vertex coordinates")

    mesh_min = vertices.min(axis=0)
    mesh_max = vertices.max(axis=0)
    size = mesh_max - mesh_min
    scale = float(size.max())
    if scale <= 0:
        raise ValueError("mesh has zero bounding-box size")

    center = (size / 2.0) + mesh_min
    normalized = mesh.copy()
    normalized.vertices = (vertices - center) / scale

    return normalized, {"center": center.tolist(), "scale": scale}


def principal_axes(vertices):
    """Return deterministic PCA axes for a centered point set."""
    _, _, vh = np.linalg.svd(vertices - vertices.mean(axis=0), full_matrices=False)
    return vh


def rotation_candidates(target_axes, reference_axes):
    """Generate all proper rotations matching PCA axes to the reference."""
    candidates = []
    for permutation in itertools.permutations(range(3)):
        permutation_matrix = np.zeros((3, 3))
        for row, column in enumerate(permutation):
            permutation_matrix[row, column] = 1.0
        for signs in itertools.product((-1.0, 1.0), repeat=3):
            sign_matrix = np.diag(signs)
            axis_mapping = permutation_matrix @ sign_matrix
            rotation = target_axes.T @ axis_mapping @ reference_axes
            if np.linalg.det(rotation) > 0:
                candidates.append(rotation)
    return candidates


def refine_rotation(points, reference_points, rotation, iterations=20):
    """Refine a rigid rotation using closest-point correspondences."""
    reference_tree = cKDTree(reference_points)
    current = rotation.copy()
    for _ in range(iterations):
        transformed = points @ current
        _, indices = reference_tree.query(transformed)
        matched = reference_points[indices]
        source_center = transformed.mean(axis=0)
        target_center = matched.mean(axis=0)
        u, _, vh = np.linalg.svd(
            (transformed - source_center).T @ (matched - target_center)
        )
        correction = np.diag([1.0, 1.0, np.linalg.det(u @ vh)])
        update = u @ correction @ vh
        current = current @ update

    return current


def orient_mesh(mesh, reference):
    """Orient a normalized mesh to the normalized reference direction."""
    points = np.asarray(mesh.vertices, dtype=np.float64)
    reference_points = np.asarray(reference.vertices, dtype=np.float64)
    target_axes = principal_axes(points)
    reference_axes = principal_axes(reference_points)
    reference_tree = cKDTree(reference_points)

    # Compare a fixed sample for speed while testing all PCA axis mappings.
    points = points[:: max(1, len(points) // 5000)]
    best_rotation = None
    best_error = np.inf
    for candidate in rotation_candidates(target_axes, reference_axes):
        transformed = points @ candidate
        distances, _ = reference_tree.query(transformed)
        error = float(np.mean(distances**2))
        if error < best_error:
            best_error = error
            best_rotation = candidate

    best_rotation = refine_rotation(points, reference_points, best_rotation)
    oriented = mesh.copy()
    oriented.vertices = np.asarray(mesh.vertices) @ best_rotation
    return oriented, best_rotation


def normalize_directory(input_dir, output_dir, recursive=False, overwrite=False):
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    if not input_path.is_dir():
        raise ValueError(f"input directory does not exist: {input_path}")

    output_path.mkdir(parents=True, exist_ok=True)
    pattern = "**/*.obj" if recursive else "*.obj"
    files = sorted(input_path.glob(pattern))
    manifest = {}
    normalized_meshes = {}
    normalized_count = 0
    reference_key = "MedicalScan_Skull_TN.obj"
    reference_path = output_path / reference_key
    existing_reference = None
    if reference_path.exists():
        existing_reference = trimesh.load(str(reference_path), force="mesh")

    for source in files:
        relative = source.relative_to(input_path)
        destination = output_path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        key = relative.as_posix()

        if destination.exists() and not overwrite and key != reference_key:
            print(f"Skipping existing file: {destination}")
            continue

        try:
            loaded = trimesh.load(str(source), force="mesh")
            normalized, transform = normalize_mesh(loaded)
            normalized_meshes[key] = (normalized, transform, destination)
            normalized_count += 1
        except Exception as exc:
            print(f"Failed: {source}: {exc}")

    if reference_key not in normalized_meshes:
        raise ValueError(
            f"reference mesh must be present in input directory: {reference_key}"
        )
    reference = (
        existing_reference
        if existing_reference is not None
        else normalized_meshes[reference_key][0]
    )

    for key, (normalized, transform, destination) in normalized_meshes.items():
        if key == reference_key:
            rotation = np.eye(3)
            oriented = (
                existing_reference
                if existing_reference is not None
                else normalized
            )
        else:
            oriented, rotation = orient_mesh(normalized, reference)
        if not (key == reference_key and existing_reference is not None):
            oriented.export(str(destination), file_type="obj")
        transform["rotation"] = rotation.tolist()
        manifest[key] = transform
        print(f"Normalized and oriented: {destination}")

    manifest_path = output_path / "transforms.json"
    if overwrite or not manifest_path.exists():
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    print(f"\nNormalized {normalized_count}/{len(files)} OBJ files.")
    print(f"Transforms: {manifest_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Normalize OBJ meshes to the DeepJoin unit-cube convention."
    )
    parser.add_argument(
        "-i", "--input_dir", required=True, help="Directory containing OBJ files."
    )
    parser.add_argument(
        "-o",
        "--output_dir",
        default=None,
        help="Output directory (default: sibling directory named normalized).",
    )
    parser.add_argument(
        "-r", "--recursive", action="store_true", help="Search subdirectories."
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace existing normalized files."
    )
    args = parser.parse_args()

    input_path = Path(args.input_dir)
    output_dir = args.output_dir or str(input_path.parent / "normalized")
    normalize_directory(input_path, output_dir, args.recursive, args.overwrite)
