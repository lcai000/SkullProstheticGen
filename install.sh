#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON="${PYTHON:-$SCRIPT_DIR/venv/bin/python}"
if [ ! -x "$PYTHON" ]; then
    echo "Python environment not found at $PYTHON. Create venv first." >&2
    exit 1
fi

# Make libs
if [ ! -d "$SCRIPT_DIR/libs" ]
then
    mkdir "$SCRIPT_DIR/libs"
fi
cd "$SCRIPT_DIR/libs"

# Install cython first
"$PYTHON" -m pip install cython cmake

# Clone inside mesh
git clone https://github.com/nikwl/inside_mesh.git
cd inside_mesh

# Install inside mesh
"$PYTHON" setup.py build_ext --inplace &&
"$PYTHON" -m pip install .

cd .. && \
    git clone https://github.com/davidstutz/mesh-fusion.git && \
    cd mesh-fusion && \
    cd libfusioncpu && \
    mkdir build && \
    cd build && \
    cmake .. && \
    make && \
    cd .. && \
    "$PYTHON" setup.py build_ext --inplace && \
    "$PYTHON" -m pip install . && \
    cd .. && \
    cd librender && \
    "$PYTHON" setup.py build_ext --inplace --force && \
    "$PYTHON" -m pip install .

# librender messes with the installed version of pyrender
"$PYTHON" -m pip install --upgrade pyrender
