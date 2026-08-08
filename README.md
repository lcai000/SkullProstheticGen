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
The short version is:

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements-demo.txt
source setup.sh
```

`setup.sh` activates the repository virtual environment and configures the
local Python modules. It no longer contains a machine-specific absolute path.

`requirements-demo.txt` is the recommended dependency set for cup inference.
The older, fully pinned `requirements.txt` is retained for the original
DeepJoin training/data-preparation environment. Use Python 3.10 or 3.11 with
that legacy file if you need to reproduce training. Do not mix packages from
another virtual environment with this project.

## Cup Demo

Once setup is complete, run the bundled fractured-cup example with the default
settings from the project root:

```bash
./run.sh -i example_files/fractured_mug.obj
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
./run.sh -i example_files/fractured_mug.obj -n 400 -s 4000 -r 128 -p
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
