# Data Preparation and Packaging

This document contains the complete skull-data workflow. Commands are written to be run from the repository root unless stated otherwise.

This repository adapts [DeepJoin](https://github.com/Terascale-All-sensing-Research-Studio/DeepJoin) for research on repairing fractured 3D skull meshes. DeepJoin learns a joint complete-shape, break-shape, signed-distance, normal-field, and spline representation. A trained category-specific model can predict a complete shape and a restoration/prosthesis for a fractured input mesh.

This is research software. Generated geometry must be inspected by a qualified person before fabrication. This repository does not provide a clinically validated or regulatory-approved medical-device workflow.

## Supported workflow

The skull data path is:

```text
raw 3D files
  -> convert supported formats to OBJ
  -> normalize and orient OBJ meshes
  -> stage objects and create object-level train/val/test split
  -> simplify into a separate lower-memory working dataset
  -> repair / waterproof meshes
  -> normalize repaired meshes into DeepJoin's unit-cube convention
  -> generate synthetic fractures and restorations
  -> sample query points
  -> compute complete/broken/restoration SDFs and normals
  -> compute spline break representations
  -> package train/val/test pickle files
```

The final training-ready products are written inside the dataset directory you pass to the packaging stage. For the unsimplified dataset they are:

```text
data/files/objects/skull_dataset/objects_train.pkl
data/files/objects/skull_dataset/objects_val.pkl
data/files/objects/skull_dataset/objects_test.pkl
```

The recommended lower-memory workflow writes the same three files under `data/files/objects/skull_dataset_simplified/` instead. The path is controlled by `DATASET_DIR`.

The repository also contains a cup demo. It uses a mug checkpoint and is useful for checking inference setup, but it is not a skull model and must not be used for skull data.

The commands below use `data/files/skulls/` for raw/intermediate meshes and `data/files/objects/skull_dataset/` for the staged/generated dataset. Replace these paths consistently if you choose another location.

## Repository map

```text
data/scripts/convert_to_obj.py            STL/3MF/PLY/OFF/GLTF/GLB/DAE -> OBJ
data/scripts/normalize_obj.py            Normalize and orient source OBJ meshes
data/scripts/prepare_dataset.py          Create staged objects and split.json
data/scripts/simplify_dataset.py         Optional out-of-place decimation
data/scripts/watertight.py               Write repaired watertight copies
data/scripts/run_pipeline.py             Run resumable preprocessing stages
data/scripts/test_fracture.py            Generate fractures for visual review
data/scripts/prepare_fracture_dataset.py Direct fracture-only helper
data/scripts/migrate_dataset_layout.py   Migrate older generated layouts

fracturing/processor/                    Fracture, sample, SDF, spline stages
deepjoin/python/build_n.py               Package samples into pickle databases
deepjoin/scripts/build.sh                Build train/val/test pickle files
deepjoin/python/train.py                 DeepJoin training entry point
deepjoin/python/reconstruct_single.py    Single fractured-object reconstruction
```

The scripts use `objects` as the category name by default. The category is a directory name, so change it only if you update it consistently in every command and split file.

## Requirements and installation

Use Linux or macOS, Python 3.10, a working C/C++ toolchain, matching Python development headers, and enough disk/RAM for dense meshes and SDF arrays. CUDA is not required for data preparation. The current trainer calls `.cuda()` and therefore expects a CUDA-capable PyTorch installation for training.

The pinned legacy environment is most reliable on Python 3.10. The lighter `requirements-demo-linux.txt` and `requirements-demo-macos.txt` files are for cup inference; use `requirements.txt` for skull preprocessing/training.

Linux system packages:

```bash
sudo apt update
sudo apt install build-essential python3.10-dev
```

Linux or macOS `venv` setup from the repository root:

```bash
python3.10 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
export PYTHON="$(command -v python)"
source setup.sh
```

Conda setup:

```bash
conda create -n skullprosthetic python=3.10
conda activate skullprosthetic
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
export PYTHON="$(command -v python)"
source setup.sh
```

`setup.sh` adds `fracturing/` and `deepjoin/python/` to `PYTHONPATH`; it does not install packages. Export `PYTHON` because `deepjoin/scripts/build.sh` otherwise defaults to `venv/bin/python`.

Verify the environment:

```bash
"$PYTHON" -c "import numpy, scipy, trimesh, manifold3d, fast_simplification, torch; print('core imports OK')"
"$PYTHON" -c "import processor, core; print('local modules OK')"
```

The organized skull path uses Trimesh, Manifold3D, and a chunked Trimesh containment fallback. `libmesh` is optional and can reduce inside/outside-test cost. The legacy `install.sh` builds optional `inside_mesh` and `mesh-fusion` libraries under ignored `libs/`; it is not required for the pipeline below. The older PyMesh/ShapeNet workflow is retained in [`../fracturing/README.md`](../fracturing/README.md).

## Directory variables

Run from the repository root:

```bash
export REPO_DIR="$PWD"
export RAW_DIR="$REPO_DIR/data/files/skulls/raw"
export OBJ_DIR="$REPO_DIR/data/files/skulls/obj"
export NORMALIZED_DIR="$REPO_DIR/data/files/skulls/normalized"
export DATASET_DIR="$REPO_DIR/data/files/objects/skull_dataset"
export CATEGORY="objects"
export BREAKS=5
export THREADS=1

mkdir -p "$RAW_DIR" "$OBJ_DIR" "$NORMALIZED_DIR"
```

`THREADS=1` is the safe default. Increase it only after confirming the machine has enough RAM; SDF processing can multiply memory use across workers.

## 1. Raw data and conversion to OBJ

Place source files directly in `RAW_DIR`:

```text
data/files/skulls/raw/
├── MedicalScan_Skull_TN.obj
├── another_skull.stl
├── scan_03.3mf
└── ...
```

Use one closed, triangular surface mesh per object. Remove duplicates, empty exports, point clouds, and unrelated scene assets. Preserve source provenance and physical-unit information separately; the converter does not infer or standardize units.

`convert_to_obj.py` scans only immediate children and converts:

```text
.stl  .3mf  .ply  .off  .gltf  .glb  .dae
```

It deliberately skips existing OBJ files. The output name is the source stem, so stems must be unique: `skull.stl` and `skull.ply` would both produce `skull.obj`.

Convert supported files:

```bash
"$PYTHON" data/scripts/convert_to_obj.py \
  -i "$RAW_DIR" \
  -o "$OBJ_DIR"
```

Copy existing OBJ inputs separately after checking for collisions:

```bash
find "$RAW_DIR" -maxdepth 1 -type f -iname '*.obj' -exec cp -n {} "$OBJ_DIR"/ \;
find "$OBJ_DIR" -maxdepth 1 -type f -iname '*.obj' -print | sort
```

The converter is non-destructive and skips an output when a same-stem file already exists. Nested inputs must be copied into the immediate input directory or converted separately; this script does not recurse.

## 2. Normalize and orient OBJ meshes

`normalize_obj.py` centers each mesh at its axis-aligned bounding-box center, scales its largest bounding-box dimension to 1.0, and estimates a consistent orientation from a reference. It writes `transforms.json` containing the source-space center, scale, and rotation.

The reference must be present in the input directory with this exact filename:

```text
MedicalScan_Skull_TN.obj
```

Choose a representative skull and rename/copy it to that name if necessary. The reference itself is normalized but not rotated; other meshes are oriented to its principal-axis convention.

```bash
"$PYTHON" data/scripts/normalize_obj.py \
  -i "$OBJ_DIR" \
  -o "$NORMALIZED_DIR" \
  --overwrite
```

Add `--recursive` only when the OBJ inputs are nested, and keep the output outside the input tree.

Review the normalized meshes in a 3D viewer. Confirm common anatomical front/back, left/right, and superior/inferior axes; no mirroring or 180-degree errors; non-empty surfaces; and a largest dimension near 1.0 around the origin. Correct a small number of 180-degree errors with:

```bash
"$PYTHON" data/scripts/rotate.py \
  --reference "$NORMALIZED_DIR/MedicalScan_Skull_TN.obj" \
  --in-place \
  "$NORMALIZED_DIR/skull_that_needs_review.obj"
```

Keep `transforms.json`; it is needed to map a normalized prediction back to source coordinates.

## 3. Stage objects and make the split

`prepare_dataset.py` creates the ShapeNet-style input layout, `manifest.json`, and an object-level `split.json`. The split is created before synthetic fractures, so all fractures from one skull stay in one split.

```bash
"$PYTHON" data/scripts/prepare_dataset.py \
  -i "$NORMALIZED_DIR" \
  -o "$DATASET_DIR" \
  --category "$CATEGORY" \
  --train_ratio 0.70 \
  --val_ratio 0.15 \
  --seed 42 \
  --overwrite
```

For 20 inputs this normally produces 14 train, 3 validation, and 3 test objects. Inspect the printed counts and the split file.

```text
data/files/objects/skull_dataset/
├── manifest.json
├── split.json
└── objects/
    └── 0000_some_skull/
        └── models/model_normalized.obj
```

`manifest.json` records source filename, instance ID, vertex/face counts, and initial watertight status. `split.json` contains `id_train_list`, `id_val_list`, and `id_test_list` as `[category, instance_id]` pairs. Never split individual fracture files independently.

## 4. Create a simplified working dataset

Dense skull meshes can make fracture and SDF processing expensive. Keep the staged source dataset intact and create a separate working dataset:

```bash
export WORKING_DATASET="$REPO_DIR/data/files/objects/skull_dataset_simplified"

"$PYTHON" data/scripts/simplify_dataset.py \
  -i "$DATASET_DIR" \
  -o "$WORKING_DATASET" \
  --category "$CATEGORY" \
  --target_faces 50000

export DATASET_DIR="$WORKING_DATASET"
```

`50000` faces is a rough-model starting point, not a quality guarantee. Use a higher target when preserving anatomy matters and RAM permits it. Inspect `simplification_report.json` and representative meshes: decimation can create holes, inverted normals, disconnected components, or unacceptable detail loss.

The current fracture wrapper requires `simplification_report.json`. If you do not want to reduce face counts, create an unchanged working copy with a sufficiently high target so this report exists. The documented out-of-place workflow is safer than `--in-place --overwrite`; use in-place simplification only after making a backup.

## 5. Repair and verify watertightness

Fracturing and SDF sign computation require closed meshes. `watertight.py` preserves `models/model_normalized.obj` and writes repaired copies to `derived/watertight/model_waterproofed.obj`:

```bash
"$PYTHON" data/scripts/watertight.py \
  -i "$DATASET_DIR" \
  --category "$CATEGORY" \
  --overwrite
```

Inspect `$DATASET_DIR/watertight_report.json`. Every record should have `watertight_after: true` and a successful status. Stop on failures and inspect repaired meshes; technically watertight does not necessarily mean geometrically correct.

## 6. Create the complete unit-cube mesh

The `normalize` stage of `run_pipeline.py` is different from the source normalization in step 2. It reads the repaired mesh and writes `derived/complete/model_c.obj` in DeepJoin’s unit-cube convention:

```bash
"$PYTHON" data/scripts/run_pipeline.py normalize \
  --dataset_dir "$DATASET_DIR" \
  --category "$CATEGORY" \
  --threads "$THREADS" \
  --breaks "$BREAKS"
```

Use `--overwrite` only when intentionally regenerating it. `model_c.obj` is the canonical source for synthetic fractures; do not fracture `model_normalized.obj` directly in the standard workflow.

## 7. Generate synthetic fractures

The generator creates a localized irregular defect using a shallow surface-aligned tool. `run_pipeline.py fracture` defaults to the `cranial_vault` region, removed surface-area fraction `0.05`–`0.10`, tangent scale `0.10`–`0.40` normalized units, depth `0.004`–`0.018`, and five tool subdivisions.

```bash
"$PYTHON" data/scripts/run_pipeline.py fracture \
  --dataset_dir "$DATASET_DIR" \
  --category "$CATEGORY" \
  --threads "$THREADS" \
  --breaks "$BREAKS"
```

With `BREAKS=5`, break index `0` is stored in `fractures/000`, index `1` in `fractures/001`, etc. The standard training path writes the broken and restoration meshes:

```text
fractures/000/
├── model_b_0.obj       broken/observed shape
└── model_r_0.obj       removed/restoration ground truth
```

Review fractures before SDF computation. The optional `prepare_fracture_dataset.py` helper and `test_fracture.py` inspection workflow also save a tool mesh and fracture metadata, but those files are not required by `deepjoin/scripts/build.sh`.

Generate an isolated visual test for one object with:

```bash
"$PYTHON" data/scripts/test_fracture.py \
  --dataset_dir "$DATASET_DIR" \
  --category "$CATEGORY" \
  --instance 0000_some_skull \
  --fractures 5 \
  --output_dir "$REPO_DIR/output/test_fracture"
```

Replace the instance ID with one from `split.json`. If the coordinate convention makes region selection wrong, fix orientation or inspect all options with `run_pipeline.py fracture --help`. For defects anywhere on the surface, add `--surface_region all`.

Existing complete fracture outputs are skipped unless `--overwrite` is supplied. Investigate failed breaks rather than silently accepting them.

## 8. Sample query points

The sample stage creates a shared query-point set per fracture: half surface-near points and half uniform points around the unit cube. The intended default is 500,000 points:

```bash
"$PYTHON" data/scripts/run_pipeline.py sample \
  --dataset_dir "$DATASET_DIR" \
  --category "$CATEGORY" \
  --threads "$THREADS" \
  --breaks "$BREAKS" \
  --sample_points 500000
```

For a smoke test only, use `--breaks 1 --sample_points 50000`; regenerate with final settings before packaging. Output is `objects/<instance>/samples/model_0_sampled.npz` containing `xyz` with shape `(N, 3)`.

## 9. Compute SDFs and normals

The SDF stage uses the shared query points and computes signed distances and nearest-surface normals for complete, broken, and restoration meshes. NPZ outputs contain float16 `sdf` and `n` arrays:

```bash
"$PYTHON" data/scripts/run_pipeline.py sdf \
  --dataset_dir "$DATASET_DIR" \
  --category "$CATEGORY" \
  --threads "$THREADS" \
  --breaks "$BREAKS" \
  --sample_points 500000 \
  --sdf_surface_points 500000 \
  --sdf_containment_chunk_size 4096
```

`--sdf_surface_points` is a major memory/time control. `--sdf_containment_chunk_size` controls inside/outside-test batch size. If a worker exits with `BrokenProcessPool` or RAM is exhausted, retry with one thread and lower values:

```bash
"$PYTHON" data/scripts/run_pipeline.py sdf \
  --dataset_dir "$DATASET_DIR" --category "$CATEGORY" \
  --threads 1 --breaks "$BREAKS" --sample_points 500000 \
  --sdf_surface_points 250000 --sdf_containment_chunk_size 1024
```

`50000` surface points is useful for a smoke test, not necessarily final quality. Without `libmesh`, the code falls back to chunked `trimesh.Trimesh.contains`; this is slower and more memory-sensitive.

Expected examples:

```text
objects/<instance>/derived/complete/model_c_0_sdf.npz
objects/<instance>/fractures/000/model_b_0_sdf.npz
objects/<instance>/fractures/000/model_r_0_sdf.npz
```

## 10. Compute spline break features

Packaging uses `--use_spline`, so every valid fracture needs a spline SDF:

```bash
"$PYTHON" data/scripts/run_pipeline.py spline \
  --dataset_dir "$DATASET_DIR" \
  --category "$CATEGORY" \
  --threads "$THREADS" \
  --breaks "$BREAKS"
```

This creates `model_spline_0_sdf.npz`, `model_spline_0_plane.ply`, and `model_spline_0_mesh.ply` in each fracture directory. It requires broken/restoration meshes, their SDFs, and sampled points.

Failed fractures are skipped so the remaining dataset can continue processing.
Failures are appended to `spline_failures.log` by default. For detailed progress
and timings, add `--debug`; to keep a persistent processor log, also add
`--log spline.log`:

```bash
"$PYTHON" data/scripts/run_pipeline.py spline \
  --dataset_dir "$DATASET_DIR" \
  --category "$CATEGORY" \
  --threads "$THREADS" \
  --breaks "$BREAKS" \
  --debug --log spline.log \
  --failure-log spline_failures.log
```

The logs report input mesh sizes, RBF fitting, plane sampling, spline occupancy,
surface sampling, SDF construction, skipped inputs, and total time per fracture.

## 11. Verify completeness

For `M` objects and `B` breaks, expect `M` normalized/repaired/complete meshes and `M × B` sampled point sets, broken meshes, restoration meshes, complete SDFs, broken SDFs, restoration SDFs, and spline SDFs:

```bash
echo "normalized: $(find "$DATASET_DIR/$CATEGORY" -path '*/models/model_normalized.obj' -type f | wc -l)"
echo "waterproofed: $(find "$DATASET_DIR/$CATEGORY" -path '*/derived/watertight/model_waterproofed.obj' -type f | wc -l)"
echo "complete: $(find "$DATASET_DIR/$CATEGORY" -path '*/derived/complete/model_c.obj' -type f | wc -l)"
echo "sample sets: $(find "$DATASET_DIR/$CATEGORY" -path '*/samples/model_*_sampled.npz' -type f | wc -l)"
echo "broken meshes: $(find "$DATASET_DIR/$CATEGORY" -path '*/fractures/*/model_b_*.obj' -type f | wc -l)"
echo "broken SDFs: $(find "$DATASET_DIR/$CATEGORY" -path '*/fractures/*/model_b_*_sdf.npz' -type f | wc -l)"
echo "restoration SDFs: $(find "$DATASET_DIR/$CATEGORY" -path '*/fractures/*/model_r_*_sdf.npz' -type f | wc -l)"
echo "spline SDFs: $(find "$DATASET_DIR/$CATEGORY" -path '*/fractures/*/model_spline_*_sdf.npz' -type f | wc -l)"
```

The complete SDF is repeated once per break because the packager indexes complete samples by break. Do not remove duplicate-looking complete SDF files before packaging.

## 12. Package final training-ready data

The package wrapper reads the split and loads complete, broken, restoration, sampled, SDF, normal, and spline artifacts:

```bash
"$PYTHON" data/scripts/run_pipeline.py package \
  --dataset_dir "$DATASET_DIR" \
  --category "$CATEGORY" \
  --threads "$THREADS" \
  --breaks "$BREAKS"
```

It calls `deepjoin/scripts/build.sh` with `--use_spline`, `--use_normals`, `--load_models`, and `--fix_distance_normals`. The final files are:

```text
$DATASET_DIR/
├── objects_train.pkl
├── objects_train_index.json
├── objects_val.pkl
├── objects_val_index.json
├── objects_test.pkl
└── objects_test_index.json
```

The packager includes only valid samples for which every required artifact exists. Fewer samples than expected means an earlier stage is incomplete.

## Concise end-to-end sequence

After setup and after placing raw files in `RAW_DIR`:

```bash
export REPO_DIR="$PWD"
export RAW_DIR="$REPO_DIR/data/files/skulls/raw"
export OBJ_DIR="$REPO_DIR/data/files/skulls/obj"
export NORMALIZED_DIR="$REPO_DIR/data/files/skulls/normalized"
export DATASET_DIR="$REPO_DIR/data/files/objects/skull_dataset"
export WORKING_DATASET="$REPO_DIR/data/files/objects/skull_dataset_simplified"
export CATEGORY="objects"; export BREAKS=5; export THREADS=1
export PYTHON="$(command -v python)"

mkdir -p "$RAW_DIR" "$OBJ_DIR" "$NORMALIZED_DIR"
"$PYTHON" data/scripts/convert_to_obj.py -i "$RAW_DIR" -o "$OBJ_DIR"
find "$RAW_DIR" -maxdepth 1 -type f -iname '*.obj' -exec cp -n {} "$OBJ_DIR"/ \;
"$PYTHON" data/scripts/normalize_obj.py -i "$OBJ_DIR" -o "$NORMALIZED_DIR" --overwrite
"$PYTHON" data/scripts/prepare_dataset.py -i "$NORMALIZED_DIR" -o "$DATASET_DIR" --category "$CATEGORY" --train_ratio 0.70 --val_ratio 0.15 --seed 42 --overwrite
"$PYTHON" data/scripts/simplify_dataset.py -i "$DATASET_DIR" -o "$WORKING_DATASET" --category "$CATEGORY" --target_faces 50000
export DATASET_DIR="$WORKING_DATASET"
"$PYTHON" data/scripts/watertight.py -i "$DATASET_DIR" --category "$CATEGORY" --overwrite
"$PYTHON" data/scripts/run_pipeline.py normalize --dataset_dir "$DATASET_DIR" --category "$CATEGORY" --threads "$THREADS" --breaks "$BREAKS"
"$PYTHON" data/scripts/run_pipeline.py fracture --dataset_dir "$DATASET_DIR" --category "$CATEGORY" --threads "$THREADS" --breaks "$BREAKS"
"$PYTHON" data/scripts/run_pipeline.py sample --dataset_dir "$DATASET_DIR" --category "$CATEGORY" --threads "$THREADS" --breaks "$BREAKS" --sample_points 500000
"$PYTHON" data/scripts/run_pipeline.py sdf --dataset_dir "$DATASET_DIR" --category "$CATEGORY" --threads "$THREADS" --breaks "$BREAKS" --sample_points 500000 --sdf_surface_points 500000 --sdf_containment_chunk_size 4096
"$PYTHON" data/scripts/run_pipeline.py spline --dataset_dir "$DATASET_DIR" --category "$CATEGORY" --threads "$THREADS" --breaks "$BREAKS"
"$PYTHON" data/scripts/run_pipeline.py package --dataset_dir "$DATASET_DIR" --category "$CATEGORY" --threads "$THREADS" --breaks "$BREAKS"
```

Run stages separately while debugging. Each stage skips existing outputs by default; add `--overwrite` only to the stage being intentionally regenerated. Changing face count, fracture parameters, or sample settings requires regenerating dependent downstream stages.

## Optional training

Packaging is the end of data preparation. Training is separate and GPU-dependent.

Generate a skull-specific experiment specification:

```bash
export EXPERIMENT_DIR="$REPO_DIR/deepjoin/experiments/skulls"
"$PYTHON" data/scripts/run_pipeline.py specs \
  --dataset_dir "$DATASET_DIR" --category "$CATEGORY" \
  --experiment_dir "$EXPERIMENT_DIR" --epochs 2000
```

Check CUDA:

```bash
"$PYTHON" -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no CUDA device')"
```

Make sure proper path was set
```bash
export PYTHONPATH="$PWD/fracturing:$PWD/deepjoin/python${PYTHONPATH:+:$PYTHONPATH}"
```

Start training:

```bash
"$PYTHON" data/scripts/run_pipeline.py train \
  --dataset_dir "$DATASET_DIR" \
  --experiment_dir "$EXPERIMENT_DIR" \
  --batch_split 1
```

The trainer writes checkpoints under `deepjoin/experiments/skulls/ModelParameters/`. Experiment directories are ignored by Git and must be backed up separately. Do not use `deepjoin/experiments/mugs/` for skull data. To continue manually:

```bash
(
  cd deepjoin
  "$PYTHON" python/train.py --experiment "$EXPERIMENT_DIR" --continue latest --batch_split 1
)
```

After a compatible `ModelParameters/2000.pth` exists, the current launcher can process a fractured skull OBJ:

```bash
./run.sh -i path/to/fractured_skull.obj -e deepjoin/experiments/skulls/specs.json -o output/skull_inference
```

## Cup demo

The mug experiment must exist at `deepjoin/experiments/mugs/specs.json` with `ModelParameters/2000.pth`:

```bash
./run_linux.sh -i example_files/fractured_mug.obj
# macOS:
./run_macos.sh -i example_files/fractured_mug.obj
```

Fast preview:

```bash
./run_linux.sh -i example_files/fractured_mug.obj -n 400 -s 4000 -r 128 -p
```

Output is under `output/<input-stem>/`, including `fixed/joined.obj`, `fixed/fix.obj`, debug files, and an optional comparison GIF. See [`../docs/SETUP.md`](../docs/SETUP.md) for the shorter demo reference.

## Legacy layout migration

Older versions used stale names such as `prepare_skull_dataset.py`, `run_skull_pipeline.py`, and `simplify_skull_dataset.py`. The current names are `prepare_dataset.py`, `run_pipeline.py`, and `simplify_dataset.py`.

Older generated files may also be directly under each instance’s `models/` directory. Make a backup and migrate them:

```bash
cp -a data/files/objects/skull_dataset data/files/objects/skull_dataset.backup
"$PYTHON" data/scripts/migrate_dataset_layout.py data/files/objects/skull_dataset --category objects
```

The migration moves files and does not merge conflicting destinations. Inspect the result and regenerate stale reports. The legacy `fracturing/scripts/fracture.sh` and `fracturing/scripts/run.sh` assume the original ShapeNet layout; use `data/scripts/run_pipeline.py` for the organized dataset.

## Troubleshooting

### `reference mesh must be present in input directory`

`normalize_obj.py` requires exactly `MedicalScan_Skull_TN.obj` in its input directory. Rename/copy the chosen reference and rerun normalization.

### `no OBJ files found`

The converter scans one directory level and skips OBJ inputs. Confirm converted files are directly under the directory passed to `normalize_obj.py`, and copy existing OBJ files there explicitly.

### `missing simplification_report.json`

The fracture wrapper requires a dataset produced by `simplify_dataset.py`. Create an out-of-place working copy, even if the meshes are already small:

```bash
"$PYTHON" data/scripts/simplify_dataset.py -i data/files/objects/skull_dataset -o data/files/objects/skull_dataset_simplified --target_faces 50000
```

### `MeshNotClosedError`, failed waterproofing, or empty SDFs

Inspect `watertight_report.json` and the corresponding repaired OBJ. Common causes are open boundaries, self-intersections, non-manifold edges, duplicate faces, disconnected components, empty exports, or point clouds. Do not skip watertight checks for final data because SDF signs depend on inside/outside classification.

### SDF workers terminate or RAM is exhausted

Use `--threads 1`, lower `--sdf_surface_points`, and lower `--sdf_containment_chunk_size`. The current wrapper uses 500,000 surface points by default, but dense meshes may require less. Without `libmesh`, the fallback is slower.

### Spline files are missing

The spline stage requires broken/restoration meshes, their SDFs, and sampled points. Rerun the missing sample or SDF stage. Packaging uses `--use_spline`, so incomplete fractures are excluded.

### `build.sh` uses the wrong Python

Export the active interpreter before packaging: `export PYTHON="$(command -v python)"`. The wrapper uses `$PYTHON` when set and otherwise defaults to `venv/bin/python`.

### CUDA errors during training

The trainer calls `.cuda()` while constructing the network. Install compatible CUDA-enabled PyTorch, confirm `torch.cuda.is_available()`, and adjust `--batch_split` for GPU memory. Data preparation can run on CPU.

### Mirrored or incorrectly scaled predictions

Check orientation against `MedicalScan_Skull_TN.obj` and retain `data/files/skulls/normalized/transforms.json`. The model operates in normalized coordinates; use the saved center, scale, and rotation to map predictions back to source coordinates.

## Reproducibility checklist

Retain raw meshes and provenance, converted OBJ files, normalized meshes and `transforms.json`, `manifest.json`, `split.json`, simplification and watertight reports, exact fracture parameters, sample/SDF settings, generated OBJ/NPZ/PLY files, final pickles, `specs.json`, checkpoints, and the Python/package environment. The split is deterministic for a fixed filename inventory and seed; changing filenames or adding/removing meshes changes it.

## DeepJoin citation

```bibtex
@article{lamb2022deepjoin,
  title={DeepJoin: Learning a Joint Occupancy, Signed Distance, and Normal Field Function for Shape Repair},
  author={Lamb, Nikolas and Banerjee, Sean and Banerjee, Natasha Kholgade},
  journal={ACM Transactions on Graphics (TOG)},
  volume={41},
  number={6},
  pages={1--10},
  year={2022},
  publisher={ACM New York, NY, USA}
}
```
