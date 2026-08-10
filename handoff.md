# Skull Training Handoff

## Current Goal

Prepare the 20 normalized and consistently oriented skull meshes for a rough
DeepJoin model. The intended output is approximately 70% complete, with later
human refinement rather than clinical-grade automatic reconstruction.

## Data State

- Source normalized meshes: `data/files/skulls/normalized`
- Staged ShapeNet-style dataset: `data/files/skulls/dataset`
- Dataset contains 20 skulls split into 14 train, 3 validation, and 3 test.
- Each staged mesh is under:
  `skulls/<four_digit_id_and_name>/models/model_normalized.obj`
- All 20 original staged meshes passed the watertight check.
- `model_waterproofed.obj` files were generated for the staged dataset.
- Five fracture samples per skull were generated successfully.
- Point sampling completed successfully: 100/100 breaks.

## Important Scripts

- `data/scripts/normalize_obj.py`: unit-cube normalization and reference orientation.
- `data/scripts/rotate.py`: fixes remaining 180-degree orientation errors.
- `data/scripts/prepare_skull_dataset.py`: creates ShapeNet-style staging and splits.
- `data/scripts/watertight.py`: creates `model_waterproofed.obj` copies.
- `data/scripts/simplify_skull_dataset.py`: creates a separate simplified dataset.
- `data/scripts/run_skull_pipeline.py`: orchestrates repair, preprocessing, packaging, and optional training.

## Recent Code Fixes

- `process_break.py` no longer relies on legacy `pymesh.form_mesh` or PyMesh boolean operations.
- Fracturing now uses Trimesh meshes and the Manifold3D boolean backend.
- `requirements.txt` uses `trimesh>=4.0`, `manifold3d`, and `fast-simplification`.
- `process_sdf2.py` falls back to `mesh.contains()` when `libmesh` is unavailable.
- SDF containment checks are chunked.
- SDF surface-point default was reduced from 10,000,000 to 1,000,000.
- Pipeline option `--sdf_surface_points` allows further reduction.

## Latest Failure

The pipeline reached `process_sdf2` but a worker terminated after roughly eight
minutes with `BrokenProcessPool`. The likely cause is CPU/RAM pressure from the
legacy 10-million surface-point default. The code now defaults to 1 million,
but the latest run occurred before or during that adjustment.

## Recommended Next Step

Do not simplify the existing dataset in place. Create a separate simplified
dataset first:

```bash
pip install -U "trimesh>=4.0" manifold3d fast-simplification

python data/scripts/simplify_skull_dataset.py \
  -i data/files/skulls/dataset \
  -o data/files/skulls/dataset_simplified \
  --target_faces 50000
```

Then repair and resume the pipeline with lower SDF memory use:

```bash
python data/scripts/watertight.py \
  -i data/files/skulls/dataset_simplified \
  --overwrite

python data/scripts/run_skull_pipeline.py \
  --dataset_dir data/files/skulls/dataset_simplified \
  --sdf_surface_points 500000
```

The simplifier writes `simplification_report.json`; inspect its watertight
flags before continuing. If SDF workers still terminate, reduce
`--sdf_surface_points` to `250000` and keep `--threads 1`.

## Training Context

- The RTX 5060 Ti will help with CUDA training, but SDF preprocessing is CPU/RAM-bound.
- The pipeline creates `deepjoin/experiments/skulls/specs.json` after packaging.
- Training is not started unless `--train` is supplied.
- Do not use the mug checkpoint.
- Inspect generated broken and restoration meshes before training.
