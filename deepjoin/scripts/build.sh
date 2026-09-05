#!/usr/bin/env bash
set -euo pipefail
# Build train/val/test files

ROOTDIR="$1"    # Path to the root of a fractured shapenet dataset
SPLITSFILE="$2" # Path to a splits file
OUTFILE="$3"    # Path to an output file (no extension)
NUMBREAKS="$4"  # Number of break to load
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
PYTHON="${PYTHON:-$ROOT_DIR/venv/bin/python}"

# build_n.py imports DeepJoin's core package and the shared fracture-processing
# package. Keep these imports working when the script is launched from any
# directory or through data/scripts/run_pipeline.py.
export PYTHONPATH="$ROOT_DIR/deepjoin/python:$ROOT_DIR/fracturing${PYTHONPATH:+:$PYTHONPATH}"

"$PYTHON" "$SCRIPT_DIR/../python/build_n.py" \
    "$ROOTDIR" \
    "$SPLITSFILE" \
    --train_out "$OUTFILE"_train.pkl \
    --val_out "$OUTFILE"_val.pkl \
    --test_out "$OUTFILE"_test.pkl \
    --breaks "$NUMBREAKS" \
    --use_pointer \
    --use_normals \
    --use_spline \
    --load_models \
    --fix_distance_normals
