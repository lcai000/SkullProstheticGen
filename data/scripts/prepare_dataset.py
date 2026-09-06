"""Stage normalized object meshes for the DeepJoin data pipeline."""

import argparse
import json
import random
import re
import shutil
from pathlib import Path

import trimesh


def safe_instance_id(index, source):
    stem = source.stem.lower()
    stem = re.sub(r"[^a-z0-9]+", "_", stem).strip("_")
    return f"{index:04d}_{stem or 'mesh'}"


def prepare_dataset(input_dir, output_dir, category, train_ratio, val_ratio, seed, overwrite):
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    if not input_path.is_dir():
        raise ValueError(f"input directory does not exist: {input_path}")
    if train_ratio <= 0 or val_ratio < 0 or train_ratio + val_ratio >= 1:
        raise ValueError("train_ratio must be > 0 and train_ratio + val_ratio must be < 1")

    sources = sorted(input_path.glob("*.obj"))
    if not sources:
        raise ValueError(f"no OBJ files found in {input_path}")

    records = []
    for index, source in enumerate(sources):
        mesh = trimesh.load(str(source), force="mesh")
        if len(mesh.vertices) == 0:
            raise ValueError(f"mesh has no vertices: {source}")

        instance_id = safe_instance_id(index, source)
        models_dir = output_path / category / instance_id / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        destination = models_dir / "model_normalized.obj"
        if destination.exists() and not overwrite:
            raise FileExistsError(
                f"destination exists: {destination}; use --overwrite to replace it"
            )
        shutil.copy2(source, destination)
        records.append(
            {
                "source": source.name,
                "class_id": category,
                "instance_id": instance_id,
                "normalized_path": str(destination.relative_to(output_path)),
                "watertight": bool(mesh.is_watertight),
                "vertices": int(len(mesh.vertices)),
                "faces": int(len(mesh.faces)),
            }
        )

    random.Random(seed).shuffle(records)
    train_count = max(1, int(len(records) * train_ratio))
    val_count = max(1, int(len(records) * val_ratio))
    if train_count + val_count >= len(records):
        val_count = 1
        train_count = len(records) - 2
    train = records[:train_count]
    val = records[train_count : train_count + val_count]
    test = records[train_count + val_count :]

    split = {
        "id_train_list": [[r["class_id"], r["instance_id"]] for r in train],
        "id_val_list": [[r["class_id"], r["instance_id"]] for r in val],
        "id_test_list": [[r["class_id"], r["instance_id"]] for r in test],
    }
    (output_path / "split.json").write_text(json.dumps(split, indent=2) + "\n")
    (output_path / "manifest.json").write_text(
        json.dumps(
            {
                "input_dir": str(input_path),
                "class_id": category,
                "seed": seed,
                "train_ratio": train_ratio,
                "val_ratio": val_ratio,
                "records": records,
            },
            indent=2,
        )
        + "\n"
    )

    print(f"Staged {len(records)} objects in {output_path}")
    print(f"Train: {len(train)}, validation: {len(val)}, test: {len(test)}")
    print(f"Split: {output_path / 'split.json'}")
    print(f"Manifest: {output_path / 'manifest.json'}")
    non_watertight = [r["source"] for r in records if not r["watertight"]]
    if non_watertight:
        print(f"Warning: {len(non_watertight)} meshes are not watertight.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Stage normalized object OBJ files for DeepJoin preprocessing."
    )
    parser.add_argument("-i", "--input_dir", required=True)
    parser.add_argument("-o", "--output_dir", required=True)
    parser.add_argument("--category", default="objects")
    parser.add_argument("--train_ratio", type=float, default=0.7)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    prepare_dataset(
        args.input_dir,
        args.output_dir,
        args.category,
        args.train_ratio,
        args.val_ratio,
        args.seed,
        args.overwrite,
    )
