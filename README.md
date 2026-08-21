# Skull Prosthetic Generator

This project is an early-stage skull prosthetics generator built on
[DeepJoin](https://github.com/Terascale-All-sensing-Research-Studio/DeepJoin).
DeepJoin learns a joint occupancy, signed-distance, and normal-field
representation for repairing a fractured 3D shape. The current repository
contains the original cup-repair demo and initial skull mesh data; a trained
skull-specific model and skull inference workflow have not been added yet.

## Current Status

- The cup demo is the supported end-to-end workflow.
- Skull meshes are currently input data only.
- A DeepJoin model is not zero-shot: a trained experiment is required for
  each object category, including skulls.
- The existing cup experiment is stored locally under
  `deepjoin/experiments/mugs`. Because experiment files are ignored by Git,
  a fresh checkout needs that experiment copied in separately.

## Setup

See [`docs/SETUP.md`](docs/SETUP.md) for the complete setup instructions.

### macOS with venv

Run these commands from the repository root:

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements-demo-macos.txt
python -m pip install Cython
cd libs/inside_mesh
../../venv/bin/python setup.py build_ext --inplace
cd ../..
source setup.sh
```

The native `libmesh` extension is required for the SDF sign computation. The
build may use the prebuilt macOS extension when it matches the active Python,
or compile a local extension for the current environment.

### Linux with venv

Install the compiler and Python development headers first. The development
package must match the Python version used to create the virtual environment.
For Python 3.12 on Ubuntu:

```bash
sudo apt update
sudo apt install build-essential python3.12-dev
```

Then run these commands from the repository root:

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements-demo-linux.txt
python -m pip install Cython
cd libs/inside_mesh
../../venv/bin/python setup.py build_ext --inplace
cd ../..
source setup.sh
```

Confirm that the native extension loads before running the demo:

```bash
venv/bin/python -c "import libmesh; print(libmesh.__file__)"
```

If this import fails, do not run the demo yet. Without `libmesh`, Trimesh's
fallback containment implementation can use excessive memory on dense meshes.

### macOS with Conda

Create and activate a Conda environment from the repository root:

```bash
conda create -n skullprosthetic python=3.12
conda activate skullprosthetic
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements-demo-macos.txt
python -m pip install Cython
cd libs/inside_mesh
python setup.py build_ext --inplace
cd ../..
source setup.sh
```

### Linux with Conda

Install the system compiler and Python headers before creating the Conda
environment:

```bash
sudo apt update
sudo apt install build-essential python3.12-dev
```

Create and activate the Conda environment from the repository root:

```bash
conda create -n skullprosthetic python=3.12
conda activate skullprosthetic
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements-demo-linux.txt
python -m pip install Cython
cd libs/inside_mesh
python setup.py build_ext --inplace
cd ../..
source setup.sh
```

Confirm that the native extension loads:

```bash
python -c "import libmesh; print(libmesh.__file__)"
```

`setup.sh` configures the local Python modules. When using Conda, activate the
Conda environment first; the project setup then adds the local modules and
native libraries to `PYTHONPATH`.

`requirements-demo.txt` is the recommended dependency set for cup inference.
The older, fully pinned `requirements.txt` is retained for the original
DeepJoin training/data-preparation environment. Use Python 3.10 or 3.11 with
that legacy file if you need to reproduce training. Do not mix packages from
another virtual environment with this project.

## Cup Demo

Once setup is complete, run the bundled fractured-cup example with the default
settings from the project root:

```bash
./run_linux.sh -i example_files/fractured_mug.obj  # Linux
# or: ./run_macos.sh -i example_files/fractured_mug.obj  # macOS
```

The default experiment is
`deepjoin/experiments/mugs/specs.json`, and the default checkpoint is epoch
`2000`. To use another experiment:

```bash
./run.sh \
  -i path/to/fractured_mesh.obj \
  -e path/to/experiment/specs.json \
  -o path/to/output \
  -n 1600
```

Run `./run.sh -h` for all options. Preprocessing is performed automatically:
the input is normalized, sampled, and converted to SDF data before latent-code
optimization and mesh reconstruction.

For the default cup input, results are written to:

```text
output/fractured_mug/
├── original/                   copied input mesh
├── fixed/joined.obj           complete reconstructed shape
├── fixed/predicted_original.obj
├── fixed/fix.obj              predicted restoration/prosthetic portion
├── debug/                      normalized mesh, samples, SDF, and latent code
└── comparison.gif              fractured input and predicted restoration
```

The default run uses the faster, lower-quality preview settings:

```bash
./run_linux.sh -i example_files/fractured_mug.obj -n 400 -s 4000 -r 128 -p
```

Use `-n` first: it is the strongest quality/speed tradeoff. `-s` reduces the
number of SDF samples per iteration, `-r` lowers mesh detail, and `-p` skips
the comparison render.

The reconstruction is an ML output and must be inspected for geometry quality
before fabrication or clinical use.

## Mesh Conversion

The initial skull data includes STL and 3MF files. Convert supported meshes to
OBJ before using a mesh as a DeepJoin input:

```bash
python data/scripts/convert_to_obj.py data/skulls
```

Converted files are placed in `data/skulls/converted_obj/` by default. The
converter supports STL, 3MF, PLY, OFF, GLTF, GLB, and DAE files. Existing OBJ
files are not reconverted.

This conversion step does not create a skull prosthesis. A skull experiment,
training dataset, and model checkpoint are still required.

To prepare OBJ files for DeepJoin training, normalize and orient them into the
unit-cube coordinate convention used by the sampler and SDF code. The script
uses `MedicalScan_Skull_TN.obj` as the canonical direction:

```bash
python data/scripts/normalize_obj.py \
  -i data/files/skulls/obj \
  -o data/files/skulls/normalized \
  --overwrite
```

The script writes new files to `data/files/skulls/normalized` and leaves the
source OBJ files unchanged. It also writes `transforms.json`, which contains
the center and scale needed to map normalized predictions back to the original
skull dimensions.

If a normalized mesh has the correct axes but is flipped by 180 degrees, use
the reference-based correction script:

```bash
python data/scripts/rotate.py \
  --reference data/files/skulls/normalized/MedicalScan_Skull_TN.obj \
  --in-place \
  "data/files/skulls/normalized/Natural+Skull+size.obj" \
  "data/files/skulls/normalized/obj_1_real human skull.obj"
```

The script compares the original orientation with 180-degree rotations around
each principal axis and keeps the lowest-distance result.

Stage the normalized skulls for the legacy DeepJoin preprocessing pipeline:

```bash
python data/scripts/prepare_skull_dataset.py \
  -i data/files/skulls/normalized \
  -o data/files/skulls/dataset
```

This creates the ShapeNet-style layout expected by the fracturing code, plus
`skulls_split.json` and `manifest.json`. The split is by skull, not by fracture.
The `manifest.json` file also reports which source meshes are not watertight.

The staged structure should look like this:

```text
dataset/
└── skulls/
    └── 0000_skull_name/
        └── models/
            └── model_normalized.obj
```

The four-digit prefix is an instance ID. Repair the non-watertight meshes before
fracturing; this writes `model_waterproofed.obj` beside the normalized source:

For a lower-memory rough model, simplify the normalized meshes into a separate
dataset before repairing or fracturing them:

```bash
pip install fast-simplification
python data/scripts/simplify_skull_dataset.py \
  -i data/files/skulls/dataset \
  -o data/files/skulls/dataset_simplified \
  --target_faces 50000
```

Then use `data/files/skulls/dataset_simplified` as the pipeline dataset:

```bash
python data/scripts/watertight.py \
  -i data/files/skulls/dataset_simplified \
  --overwrite
```

Review `data/files/skulls/dataset_simplified/watertight_report.json` and inspect repaired
meshes before continuing. The repair script never overwrites
`model_normalized.obj`.

Fractures can be generated for every object in one resumable command. It
deliberately uses each object's `model_waterproofed.obj` rather than the
normalized mesh. This command only creates fracture meshes and metadata; defer
sampling and SDF generation until the fracture set has been reviewed:

```bash
python3 data/scripts/prepare_fracture_dataset.py \
  --dataset_dir data/files/objects/skull_dataset \
  --fractures 10 \
  --threads 1
```

For reference, the underlying legacy stages are:

```bash
python -m processor.process "$PWD/../data/files/skulls/dataset" \
  "$PWD/../data/files/skulls/dataset/skulls_split.json" \
  process_waterproof2 -t 1
python -m processor.process "$PWD/../data/files/skulls/dataset" \
  "$PWD/../data/files/skulls/dataset/skulls_split.json" \
  process_normalize -t 1
python -m processor.process "$PWD/../data/files/skulls/dataset" \
  "$PWD/../data/files/skulls/dataset/skulls_split.json" \
  process_break --breaks 5 -t 1
python -m processor.process "$PWD/../data/files/skulls/dataset" \
  "$PWD/../data/files/skulls/dataset/skulls_split.json" \
  process_sample -b 5 -t 1
python -m processor.process "$PWD/../data/files/skulls/dataset" \
  "$PWD/../data/files/skulls/dataset/skulls_split.json" \
  process_sdf2 -b 5 -t 1
python -m processor.process "$PWD/../data/files/skulls/dataset" \
  "$PWD/../data/files/skulls/dataset/skulls_split.json" \
  process_spline -b 5 -t 1
```

The preprocessing commands may require the optional native dependencies
described in `fracturing/README.md`. After these stages, build the train/val/test
pickle files with `deepjoin/scripts/build.sh`, then create a skull-specific
`specs.json` before starting training. Do not use the mug checkpoint.

The complete preparation and training setup can be run with:

```bash
pip install manifold3d
python data/scripts/run_skull_pipeline.py
```

For the simplified dataset, pass its directory explicitly:

```bash
python data/scripts/run_skull_pipeline.py \
  --dataset_dir data/files/skulls/dataset_simplified \
  --sdf_surface_points 500000
```

This runs repair, preprocessing, fracture generation, data packaging, and
creates `deepjoin/experiments/skulls/specs.json`. It does not start training by
default. Add `--train` only after reviewing the generated data and confirming
that CUDA is available:

```bash
python data/scripts/run_skull_pipeline.py --train
```

Use `--overwrite` to regenerate existing stages. The default is five fractures
per skull, one preprocessing thread, and one million SDF surface points per
mesh. Lower the SDF memory use further with, for example,
`--sdf_surface_points 500000`.

For five fractures per skull:

```bash
cd deepjoin
./scripts/build.sh \
  ../data/files/skulls/dataset \
  ../data/files/skulls/dataset/skulls_split.json \
  ../data/files/skulls/dataset/skulls \
  5
```

## Training and Data Preparation

The original DeepJoin training and ShapeNet preprocessing code remains under
`deepjoin/` and `fracturing/`. It is not required to run the bundled cup
inference demo when the mug experiment is available.

For the legacy research workflow, start with [`fracturing/README.md`](fracturing/README.md).
That workflow requires ShapeNet, Linux-oriented PyMesh dependencies, and a
trained category-specific experiment. Training is run from `deepjoin` with an
experiment directory containing `specs.json`.

## DeepJoin Citation

If you use the underlying method, cite:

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
