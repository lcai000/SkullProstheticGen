#!/usr/bin/env bash
set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

EXPERIMENT="$SCRIPT_DIR/deepjoin/experiments/mugs/specs.json"
CHK="2000"
NUMITS="400"
NUMSAMPLES="4000"
MESH_RESOLUTION="128"
LREG="0.0001"
LR="0.005"
LAMBDA1="1.0"
LAMBDA2="0.0"
LAMBDA3="1.0"
UNIFORM_RATIO="0.2"
INPUT_FILE=""
OUTPUT_DIR="$SCRIPT_DIR/output"
SAMPLE_POINTS="${DEEPJOIN_SAMPLE_POINTS:-250000}"
SURFACE_POINTS="${DEEPJOIN_SDF_SURFACE_POINTS:-250000}"
DEVICE="${DEEPJOIN_DEVICE:-auto}"
if [ -n "${DEEPJOIN_PYTHON:-}" ]; then
    PYTHON="$DEEPJOIN_PYTHON"
elif [ -n "${CONDA_PREFIX:-}" ]; then
    PYTHON="$(command -v python)"
else
    PYTHON="$SCRIPT_DIR/venv/bin/python"
fi

if [ ! -x "$PYTHON" ]; then
    PYTHON="$(command -v python)"
fi

usage() {
    echo "Usage: $0 -i <input.obj> [-e <specs.json>] [-o <output_dir>] [-n <iters>] [-s <samples>] [-r <resolution>] [-p] [-h]"
    echo ""
    echo "  -i <file>      Input OBJ file (required)"
    echo "  -e <file>      Experiment specs.json (default: deepjoin/experiments/mugs/specs.json)"
    echo "  -o <dir>       Output root directory (default: ./output)"
    echo "  -n <iters>     Number of latent optimization iterations (default: 400)"
    echo "  -s <samples>   SDF samples per iteration (default: 4000)"
    echo "  -r <resolution> Mesh resolution per axis (default: 128)"
    echo "  -p             Skip comparison image rendering (default)"
    echo "  Environment: DEEPJOIN_DEVICE, DEEPJOIN_SAMPLE_POINTS, DEEPJOIN_SDF_SURFACE_POINTS"
    echo "  -h             Show this help"
    exit 1
}

SKIP_RENDER="true"

while getopts "i:e:o:n:s:r:ph" opt; do
    case $opt in
        i) INPUT_FILE="$OPTARG" ;;
        e) EXPERIMENT="$OPTARG" ;;
        o) OUTPUT_DIR="$OPTARG" ;;
        n) NUMITS="$OPTARG" ;;
        s) NUMSAMPLES="$OPTARG" ;;
        r) MESH_RESOLUTION="$OPTARG" ;;
        p) SKIP_RENDER="true" ;;
        h) usage ;;
        *) usage ;;
    esac
done

if [ -z "$INPUT_FILE" ]; then
    echo "Error: -i <input.obj> is required"
    usage
fi

if [ ! -f "$INPUT_FILE" ]; then
    echo "Error: input file '$INPUT_FILE' not found"
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# Resolve to absolute paths
INPUT_FILE="$(cd "$(dirname "$INPUT_FILE")" 2>/dev/null && pwd)/$(basename "$INPUT_FILE")"
OUTPUT_DIR="$(mkdir -p "$OUTPUT_DIR" && cd "$OUTPUT_DIR" && pwd)"

if [[ "$EXPERIMENT" != /* ]]; then
    EXPERIMENT="$SCRIPT_DIR/$EXPERIMENT"
fi

if [ ! -f "$EXPERIMENT" ]; then
    echo "Error: experiment specs file '$EXPERIMENT' not found" >&2
    echo "Provide a trained DeepJoin experiment with -e <path/to/specs.json>." >&2
    exit 1
fi

EXPERIMENT_DIR="$(dirname "$EXPERIMENT")"
CHECKPOINT_FILE="$EXPERIMENT_DIR/ModelParameters/$CHK.pth"
if [ ! -f "$CHECKPOINT_FILE" ]; then
    echo "Error: checkpoint '$CHECKPOINT_FILE' not found" >&2
    echo "The selected experiment must contain ModelParameters/$CHK.pth." >&2
    exit 1
fi

# Source setup to activate venv and set PYTHONPATH
source "$SCRIPT_DIR/setup.sh"

INPUT_STEM="$(basename "$INPUT_FILE" .obj)"
echo "Input:        $INPUT_FILE"
echo "Output:       $OUTPUT_DIR/$INPUT_STEM/"
echo "Experiment:   $EXPERIMENT"
echo "Iterations:   $NUMITS"
echo ""

cd "$SCRIPT_DIR/deepjoin"

"$PYTHON" python/reconstruct_single.py \
    -e "$EXPERIMENT" \
    -c "$CHK" \
    --input_mesh "$INPUT_FILE" \
    --output_dir "$OUTPUT_DIR" \
    --num_iters "$NUMITS" \
    --num_samples "$NUMSAMPLES" \
    --mesh_resolution "$MESH_RESOLUTION" \
    --device "$DEVICE" \
    --sample_points "$SAMPLE_POINTS" \
    --surface_points "$SURFACE_POINTS" \
    --lambda_reg "$LREG" \
    --learning_rate "$LR" \
    --render_threads 1 \
    --uniform_ratio "$UNIFORM_RATIO" \
    --lambda1 "$LAMBDA1" \
    --lambda2 "$LAMBDA2" \
    --lambda3 "$LAMBDA3" \
    --debug --overwrite \
    $(if [ "$SKIP_RENDER" = "true" ]; then printf '%s' "--skip_render"; else printf '%s' "--gif"; fi)

echo ""
echo "Done! Output: $OUTPUT_DIR/$INPUT_STEM/"
echo "  Meshes:      $OUTPUT_DIR/$INPUT_STEM/fixed/"
echo "  Debug files: $OUTPUT_DIR/$INPUT_STEM/debug/"
echo "  Comparison:  $OUTPUT_DIR/$INPUT_STEM/comparison.gif"
