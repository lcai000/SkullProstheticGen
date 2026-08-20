# Setup and Demo Reference

## Requirements

- macOS or Linux
- Python 3.10 or 3.11 recommended for the pinned dependencies
- Git
- A working C/C++ build toolchain for packages that compile native code
- Enough disk space for Python packages, the model checkpoint, and generated
  meshes

GPU acceleration is optional for the single-object demo. The current runtime
selects CUDA when it is available and otherwise runs on CPU. CPU inference can
take a substantial amount of time and memory.

## Create the Environment

Run these commands from the repository root:

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
```

On Linux, install the shared demo dependencies with:

```bash
python -m pip install -r requirements-demo-linux.txt
```

On macOS, install them with:

```bash
python -m pip install -r requirements-demo-macos.txt
```

Confirm that the important imports work:

```bash
python -c "import numpy, torch, trimesh, skimage; print('dependencies imported')"
```

The demo requirements are intentionally unpinned so pip can choose wheels for
the active Python version. The older, fully pinned `requirements.txt` is for
the original DeepJoin training/data-preparation environment and is more likely
to require Python 3.10 or 3.11.

## Activate Project Paths

From the repository root, run:

```bash
source setup.sh
```

The script checks for `venv`, activates it, and adds these directories to
`PYTHONPATH`:

- `fracturing`
- `deepjoin/python`
- Optional libraries under `libs/`, when installed

Every invocation of `run.sh` sources this setup automatically, so manually
sourcing it is only necessary when calling Python modules directly.

## Cup Experiment Artifact

The cup demo requires this layout:

```text
deepjoin/experiments/mugs/
├── specs.json
└── ModelParameters/
    └── 2000.pth
```

The experiment is ignored by `.gitignore` because trained experiments and
generated outputs are generally large. If it is not present in a checkout,
obtain the project cup experiment separately and copy it to that path, or pass
another compatible `specs.json` with `run.sh -e`.

Before running inference, verify it:

```bash
test -f deepjoin/experiments/mugs/specs.json
test -f deepjoin/experiments/mugs/ModelParameters/2000.pth
```

The launcher performs the same validation and reports which artifact is
missing.

## Run the Cup Demo

Run from the repository root:

```bash
./run_linux.sh -i example_files/fractured_mug.obj  # Linux
# or
./run_macos.sh -i example_files/fractured_mug.obj  # macOS
```

Useful options:

```text
-i FILE       required fractured OBJ input
-e FILE       experiment specs.json
-o DIRECTORY  output root, default: ./output
-n ITERATIONS latent optimization iterations, default: 1600
-s SAMPLES    optimization samples per iteration, default: 4000
-r RESOLUTION mesh extraction resolution per axis, default: 256
-p            skip comparison image rendering
-h            show help
```

The script uses checkpoint `2000`, normalizes the input, creates point and SDF
samples, reconstructs three meshes, and renders a comparison GIF.

For a faster preview, reduce the optimization work and mesh resolution:

```bash
./run_linux.sh -i example_files/fractured_mug.obj -n 400 -s 4000 -r 128 -p
```

The lower iteration count and sample count can reduce reconstruction quality;
the lower mesh resolution mainly reduces extraction time and surface detail.

Output for the bundled input is:

```text
output/fractured_mug/original/fractured_mug.obj
output/fractured_mug/fixed/joined.obj
output/fractured_mug/fixed/predicted_original.obj
output/fractured_mug/fixed/fix.obj
output/fractured_mug/debug/model_normalized_oriented_scaled.obj
output/fractured_mug/debug/pts.npz
output/fractured_mug/debug/sdf.npz
output/fractured_mug/debug/code_test.pth
output/fractured_mug/comparison.gif
```

The OS-specific launchers use conservative preprocessing defaults. Override
them with `DEEPJOIN_SAMPLE_POINTS`, `DEEPJOIN_SDF_SURFACE_POINTS`, or
`DEEPJOIN_DEVICE=cpu|cuda|mps|auto` when needed. The `-s` option controls
optimization samples; it does not control preprocessing memory.

Use `-o` to keep generated files outside the repository:

```bash
./run.sh -i example_files/fractured_mug.obj -o /tmp/deepjoin-output
```

## Skull Data

The current skull contribution is data preparation only. To convert the
bundled skull files:

```bash
python data/scripts/convert_to_obj.py data/skulls
```

This produces OBJ files but does not train or select a skull model. A skull
workflow will require a skull training dataset, preprocessing decisions,
`specs.json`, and compatible checkpoint weights. Do not use the cup checkpoint
for skull reconstruction.

## Optional Native Libraries

The normal cup inference path does not require running `install_pymesh.sh`.
That script builds PyMesh and is intended for the legacy ShapeNet fracturing
pipeline. Its commands are Linux/Ubuntu-oriented and may require system
packages and administrative access.

The top-level `install.sh` similarly builds optional `inside_mesh` and
`mesh-fusion` libraries. Install these only when using a workflow that imports
them; do not run them as a prerequisite for the bundled cup demo.

## Troubleshooting

### `Virtual environment not found`

Create `venv` from the repository root and source `setup.sh`, or follow the
environment steps above.

### `experiment specs file ... not found`

Restore the cup experiment under `deepjoin/experiments/mugs`, or pass a valid
experiment with `-e`.

### `checkpoint .../2000.pth not found`

The selected experiment does not contain the checkpoint selected by `run.sh`.
Install the matching trained artifact or update the launcher and experiment
configuration together.

### Mesh preprocessing fails

Use a triangular OBJ mesh and check that it loads in a mesh viewer. For STL or
3MF inputs, convert them to OBJ first with the conversion utility. The demo
explicitly skips the watertight check, but malformed or empty meshes can still
fail during sampling or SDF computation.

### Rendering fails

Mesh reconstruction and output OBJ files may still be usable if GIF rendering
fails. Check the warning in the terminal and inspect the files under `fixed/`.
