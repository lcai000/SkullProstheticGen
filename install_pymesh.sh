#!/usr/bin/env bash
set -euo pipefail
if [ "$(uname -s)" != "Linux" ]; then
    echo "PyMesh installation is supported only on Linux." >&2
    exit 1
fi

# Make libs
if [ ! -d "$SCRIPT_DIR/libs" ]
then
    mkdir "$SCRIPT_DIR/libs"
fi
cd "$SCRIPT_DIR/libs"

python3 -m pip install cmake

# Install CGAL
sudo apt-get install -y \
    libeigen3-dev \
    libgmp-dev \
    libgmpxx4ldbl \
    libmpfr-dev \
    libboost-dev \
    libboost-thread-dev \
    libtbb-dev \
    python3-dev \
    libcgal-dev

# Clone and install
git clone https://github.com/PyMesh/PyMesh.git && \
cd PyMesh && \
git submodule update --init && \
./setup.py build && \
./setup.py install
