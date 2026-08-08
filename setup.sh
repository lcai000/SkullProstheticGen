#!/usr/bin/env bash

# Resolve paths from this checkout instead of the machine that created it.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ ! -f "$SCRIPT_DIR/venv/bin/activate" ]; then
    echo "Virtual environment not found at $SCRIPT_DIR/venv" >&2
    echo "Create it with: python3 -m venv $SCRIPT_DIR/venv" >&2
    return 1 2>/dev/null || exit 1
fi

source "$SCRIPT_DIR/venv/bin/activate"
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
    export PYTHONPATH="$SCRIPT_DIR/libs/mesh-fusion:$SCRIPT_DIR/libs/inside_mesh${PYTHONPATH:+:$PYTHONPATH}"
    export LIBRENDERPATH=$SCRIPT_DIR/libs/mesh-fusion/librender
    export PYMESH_PATH=$SCRIPT_DIR/libs/PyMesh
else
    echo "Library directory not found, cannot add libraries"
fi
