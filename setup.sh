#!/usr/bin/env bash

# Resolve paths from this checkout instead of the machine that created it.
if [ -n "${BASH_SOURCE[0]:-}" ]; then
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
else
    SCRIPT_DIR="$(pwd)"
fi

if [ -n "${CONDA_PREFIX:-}" ]; then
    echo "Using active Conda environment: $CONDA_PREFIX"
elif [ -f "$SCRIPT_DIR/venv/bin/activate" ]; then
    source "$SCRIPT_DIR/venv/bin/activate"
else
    echo "No project venv or active Conda environment found" >&2
    echo "Create one with: python3 -m venv $SCRIPT_DIR/venv" >&2
    echo "or activate a Conda environment first" >&2
    return 1 2>/dev/null || exit 1
fi
if [ -f "$SCRIPT_DIR/constants.sh" ]; then
    source "$SCRIPT_DIR/constants.sh"
fi
if [[ x$DATADIR != "x" ]]; then
    echo "The primary data directory is located at: "$DATADIR
fi

# Add local libraries to pythonpath
export PYTHONPATH="$SCRIPT_DIR/fracturing:$SCRIPT_DIR/deepjoin/python${PYTHONPATH:+:$PYTHONPATH}"

# Add dependancies to pythonpath
if [ -d "$SCRIPT_DIR/libs" ]; then
    for library in "$SCRIPT_DIR/libs/mesh-fusion" "$SCRIPT_DIR/libs/inside_mesh"; do
        if [ -d "$library" ]; then
            export PYTHONPATH="$library${PYTHONPATH:+:$PYTHONPATH}"
        fi
    done
    if [ -d "$SCRIPT_DIR/libs/mesh-fusion/librender" ]; then
        export LIBRENDERPATH="$SCRIPT_DIR/libs/mesh-fusion/librender"
    fi
    if [ -d "$SCRIPT_DIR/libs/PyMesh" ]; then
        export PYMESH_PATH="$SCRIPT_DIR/libs/PyMesh"
    fi
else
    echo "Library directory not found, cannot add libraries"
fi
