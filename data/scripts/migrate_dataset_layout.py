"""Migrate a legacy DeepJoin dataset into the organized artifact layout."""

import argparse
import json
import re
import shutil
from pathlib import Path


def organized_path(dataset, category, instance_id, basename):
    """Return the new location for a legacy models-file basename."""
    instance_root = dataset / category / instance_id
    if basename == "model_normalized.obj":
        folder = Path("models")
    elif basename == "model_waterproofed.obj":
        folder = Path("derived/watertight")
    elif basename == "model_c.obj" or basename.startswith("model_c_"):
        folder = Path("derived/complete")
    elif basename.endswith("_sampled.npz"):
        folder = Path("samples")
    else:
        match = re.match(
            r"model_(?:b|r|tool|spline|full_spline|primitive)_(\d+)", basename
        )
        folder = Path("fractures") / f"{int(match.group(1)):03d}" if match else Path("derived")
    return instance_root / folder / basename


def migrate(dataset_dir, category="objects"):
    dataset = Path(dataset_dir).resolve()
    category_root = dataset / category
    moved = 0

    for instance_root in sorted(p for p in category_root.iterdir() if p.is_dir()):
        models = instance_root / "models"
        normalized = models / "model_normalized.obj"
        if not normalized.is_file():
            continue
        for source in sorted(models.iterdir()):
            if not source.is_file() or source.name == "model_normalized.obj":
                continue
            destination = organized_path(dataset, category, instance_root.name, source.name)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                raise FileExistsError(f"migration target already exists: {destination}")
            shutil.move(str(source), str(destination))
            moved += 1

    valid_ids = {
        p.name
        for p in category_root.iterdir()
        if p.is_dir() and (p / "models" / "model_normalized.obj").is_file()
    }

    def organized_relative(relative):
        parts = Path(relative).parts
        if len(parts) < 4 or parts[0] != category or parts[2] != "models":
            return relative
        instance_id, basename = parts[1], parts[3]
        if instance_id not in valid_ids:
            return relative
        destination = organized_path(dataset, category, instance_id, basename)
        return str(destination.relative_to(dataset))

    def update_report(filename, list_report=False):
        path = dataset / filename
        if not path.is_file():
            return
        data = json.loads(path.read_text())
        if list_report:
            filtered = []
            for item in data:
                source = item.get("source", "")
                instance_id = Path(source).parts[1] if len(Path(source).parts) > 1 else None
                if instance_id in valid_ids:
                    for key in ("source", "output"):
                        if key in item:
                            item[key] = organized_relative(item[key])
                    filtered.append(item)
            data = filtered
        else:
            meshes = []
            for item in data.get("meshes", []):
                mesh = item.get("mesh", "")
                instance_id = Path(mesh).parts[1] if len(Path(mesh).parts) > 1 else None
                if instance_id in valid_ids:
                    item["mesh"] = organized_relative(mesh)
                    meshes.append(item)
            data["meshes"] = meshes
        path.write_text(json.dumps(data, indent=2) + "\n")

    manifest_path = dataset / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        manifest["records"] = [
            record
            for record in manifest.get("records", [])
            if record.get("instance_id") in valid_ids
        ]
        for record in manifest["records"]:
            record["normalized_path"] = organized_relative(record["normalized_path"])
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    split_path = dataset / "split.json"
    if split_path.is_file():
        split = json.loads(split_path.read_text())
        for key, entries in split.items():
            split[key] = [entry for entry in entries if len(entry) == 2 and entry[1] in valid_ids]
        split_path.write_text(json.dumps(split, indent=2) + "\n")

    update_report("simplification_report.json")
    update_report("watertight_report.json", list_report=True)

    for instance_root in sorted(p for p in category_root.iterdir() if p.is_dir()):
        if instance_root.name not in valid_ids and not any(
            child.is_file() for child in instance_root.rglob("*")
        ):
            for directory in sorted(
                (child for child in instance_root.rglob("*") if child.is_dir()),
                key=lambda child: len(child.parts),
                reverse=True,
            ):
                directory.rmdir()
            instance_root.rmdir()

    print(f"Migrated {moved} files; retained {len(valid_ids)} valid instances.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("--category", default="objects")
    args = parser.parse_args()
    migrate(args.dataset_dir, args.category)
