"""Repair staged object meshes and write watertight copies."""

import argparse
import json
from pathlib import Path

import numpy as np
import pymeshfix
import trimesh


def repair_mesh(mesh):
    """Apply lightweight cleanup followed by PyMeshFix repair."""
    mesh = mesh.copy()
    faces = np.asarray(mesh.faces)
    if len(faces):
        # Remove zero-area and duplicate triangles without deprecated Trimesh APIs.
        edge_a = mesh.vertices[faces[:, 1]] - mesh.vertices[faces[:, 0]]
        edge_b = mesh.vertices[faces[:, 2]] - mesh.vertices[faces[:, 0]]
        nondegenerate = np.linalg.norm(np.cross(edge_a, edge_b), axis=1) > 1e-12
        _, unique_indices = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
        unique = np.zeros(len(faces), dtype=bool)
        unique[unique_indices] = True
        mesh.update_faces(nondegenerate & unique)
    mesh.remove_unreferenced_vertices()
    mesh.fill_holes()
    mesh.fix_normals()
    if mesh.is_watertight:
        return mesh

    fixer = pymeshfix.MeshFix(mesh.vertices, mesh.faces)
    fixer.repair(joincomp=True, remove_smallest_components=False)
    if hasattr(fixer, "return_arrays"):
        vertices, faces = fixer.return_arrays()
    else:
        vertices = next(
            getattr(fixer, name, None)
            for name in ("v", "points", "vertices")
            if getattr(fixer, name, None) is not None
        )
        faces = next(
            getattr(fixer, name, None)
            for name in ("f", "faces", "triangles")
            if getattr(fixer, name, None) is not None
        )
    repaired = trimesh.Trimesh(vertices, faces, process=True)
    repaired.remove_unreferenced_vertices()
    repaired.fix_normals()
    return repaired


def repair_dataset(dataset_dir, category="objects", overwrite=False):
    root = Path(dataset_dir)
    inputs = sorted(root.glob(f"{category}/*/models/model_normalized.obj"))
    if not inputs:
        raise ValueError(f"no staged meshes found under {root / category}")

    report = []
    for source in inputs:
        destination = (
            source.parents[1]
            / "derived"
            / "watertight"
            / "model_waterproofed.obj"
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "source": str(source.relative_to(root)),
            "output": str(destination.relative_to(root)),
        }
        try:
            mesh = trimesh.load(str(source), force="mesh")
            entry["watertight_before"] = bool(mesh.is_watertight)
            if entry["watertight_before"]:
                repaired = mesh
                entry["repair"] = "not_needed"
            else:
                repaired = repair_mesh(mesh)
                entry["repair"] = "attempted"
            entry["watertight_after"] = bool(repaired.is_watertight)
            if not repaired.is_watertight:
                entry["status"] = "failed"
                entry["error"] = "repair did not produce a watertight mesh"
            elif destination.exists() and not overwrite:
                entry["status"] = "skipped"
            else:
                repaired.export(str(destination), file_type="obj")
                entry["status"] = "written"
        except Exception as exc:
            entry["status"] = "failed"
            entry["error"] = f"{type(exc).__name__}: {exc}"
        report.append(entry)
        if entry["status"] == "failed":
            print(f"{entry['source']}: failed: {entry['error']}")
        else:
            print(f"{entry['source']}: {entry['status']}")

    report_path = root / "watertight_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    succeeded = sum(bool(item.get("watertight_after", False)) for item in report)
    print(f"\nWatertight after repair: {succeeded}/{len(report)}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Repair staged object meshes without changing model_normalized.obj."
    )
    parser.add_argument("-i", "--dataset_dir", required=True)
    parser.add_argument("--category", default="objects")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    repair_dataset(args.dataset_dir, args.category, args.overwrite)
