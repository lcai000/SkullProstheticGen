SCRIPT_DIR="/Users/lcai/Developer/AI3D/DeepJoin"

source "$SCRIPT_DIR/venv/bin/activate"
if [ -f "$SCRIPT_DIR/constants.sh" ]; then
    source "$SCRIPT_DIR/constants.sh"
fi
if [[ x$DATADIR != "x" ]]; then
    echo "The primary data directory is located at: "$DATADIR
fi

unset PYTHONPATH

# Add local libraries to pythonpath
export PYTHONPATH=$PYTHONPATH:$SCRIPT_DIR/fracturing
export PYTHONPATH=$PYTHONPATH:$SCRIPT_DIR/deepjoin/python

# Add dependancies to pythonpath
if [ -d "$SCRIPT_DIR/libs" ]; then
    export PYTHONPATH=$PYTHONPATH:$SCRIPT_DIR/libs/mesh-fusion
    export PYTHONPATH=$PYTHONPATH:$SCRIPT_DIR/libs/inside_mesh
    export LIBRENDERPATH=$SCRIPT_DIR/libs/mesh-fusion/librender
    export PYMESH_PATH=$SCRIPT_DIR/libs/PyMesh
else
    echo "Library directory not found, cannot add libraries"
fi
