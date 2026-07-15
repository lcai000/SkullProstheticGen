#!/bin/bash
set -e

EXPERIMENT="deepjoin/experiments/mugs/specs.json"
CHK="2000"
NUMITS="1600"
LREG="0.0001"
LR="0.005"
LAMBDA1="1.0"
LAMBDA2="0.0"
LAMBDA3="1.0"
UNIFORM_RATIO="0.2"
INPUT_FILE=""
OUTPUT_DIR="./output"

usage() {
    echo "Usage: $0 -i <input.obj> [-e <specs.json>] [-o <output_dir>] [-n <iters>] [-h]"
    echo ""
    echo "  -i <file>      Input OBJ file (required)"
    echo "  -e <file>      Experiment specs.json (default: deepjoin/experiments/mugs/specs.json)"
    echo "  -o <dir>       Output root directory (default: ./output)"
    echo "  -n <iters>     Number of latent optimization iterations (default: 1600)"
    echo "  -h             Show this help"
    exit 1
}

while getopts "i:e:o:n:h" opt; do
    case $opt in
        i) INPUT_FILE="$OPTARG" ;;
        e) EXPERIMENT="$OPTARG" ;;
        o) OUTPUT_DIR="$OPTARG" ;;
        n) NUMITS="$OPTARG" ;;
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

# Source setup to activate venv and set PYTHONPATH
source "$SCRIPT_DIR/setup.sh"

INPUT_STEM="$(basename "$INPUT_FILE" .obj)"
echo "Input:        $INPUT_FILE"
echo "Output:       $OUTPUT_DIR/$INPUT_STEM/"
echo "Experiment:   $EXPERIMENT"
echo "Iterations:   $NUMITS"
echo ""

cd "$SCRIPT_DIR/deepjoin"

python python/reconstruct_single.py \
    -e "$EXPERIMENT" \
    -c "$CHK" \
    --input_mesh "$INPUT_FILE" \
    --output_dir "$OUTPUT_DIR" \
    --num_iters "$NUMITS" \
    --lambda_reg "$LREG" \
    --learning_rate "$LR" \
    --render_threads 1 \
    --uniform_ratio "$UNIFORM_RATIO" \
    --lambda1 "$LAMBDA1" \
    --lambda2 "$LAMBDA2" \
    --lambda3 "$LAMBDA3" \
    --debug --overwrite --gif

echo ""
echo "Done! Output: $OUTPUT_DIR/$INPUT_STEM/"
echo "  Meshes:      $OUTPUT_DIR/$INPUT_STEM/fixed/"
echo "  Debug files: $OUTPUT_DIR/$INPUT_STEM/debug/"
echo "  Comparison:  $OUTPUT_DIR/$INPUT_STEM/comparison.gif"
