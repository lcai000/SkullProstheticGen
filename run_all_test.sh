#!/usr/bin/env bash

# Run DeepJoin inference on every fractured remainder mesh belonging to an
# object in split.json's id_test_list.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATASET_DIR="${DATASET_DIR:-$SCRIPT_DIR/data/files/objects/skull_dataset}"
SPLIT_FILE="${SPLIT_FILE:-$DATASET_DIR/split.json}"
EXPERIMENT="${EXPERIMENT:-$SCRIPT_DIR/deepjoin/experiments/skulls/specs.json}"
CHECKPOINT="${CHECKPOINT:-${DEEPJOIN_CHECKPOINT:-2000}}"
OUTPUT_DIR="${OUTPUT_DIR:-$SCRIPT_DIR/output/skull_inference}"
INFERENCES_PER_OBJECT="${INFERENCES_PER_OBJECT:-1}"
GENERATE_GIF="false"
RENDER_ONLY="false"

usage() {
    cat <<EOF
Usage: $0 [-d dataset_dir] [-j split.json] [-e specs.json] [-c checkpoint] [-o output_dir] [-f count] [-g|-R] [-- run.sh options]

Runs up to count fractured meshes per object in id_test_list (default: 1).
Use -g to generate a comparison GIF for each inference.
Use -R to render GIFs from existing results without running inference.
Any arguments after -- are forwarded to run.sh (for example: -- -n 100 -r 64).

Environment alternatives: DATASET_DIR, SPLIT_FILE, EXPERIMENT, CHECKPOINT, OUTPUT_DIR, INFERENCES_PER_OBJECT
EOF
}

while getopts ":d:j:e:c:o:f:gRh" opt; do
    case "$opt" in
        d) DATASET_DIR="$OPTARG" ;;
        j) SPLIT_FILE="$OPTARG" ;;
        e) EXPERIMENT="$OPTARG" ;;
        c) CHECKPOINT="$OPTARG" ;;
        o) OUTPUT_DIR="$OPTARG" ;;
        f) INFERENCES_PER_OBJECT="$OPTARG" ;;
        g) GENERATE_GIF="true" ;;
        R) RENDER_ONLY="true" ;;
        h) usage; exit 0 ;;
        :) echo "Error: -$OPTARG requires an argument" >&2; usage >&2; exit 2 ;;
        \?) echo "Error: unknown option -$OPTARG" >&2; usage >&2; exit 2 ;;
    esac
done
shift $((OPTIND - 1))
if [[ "${1:-}" == "--" ]]; then
    shift
fi
RUN_ARGS=("$@")

for required_file in "$SPLIT_FILE" "$SCRIPT_DIR/run.sh"; do
    if [[ ! -f "$required_file" ]]; then
        echo "Error: required file not found: $required_file" >&2
        exit 1
    fi
done

if [[ "$RENDER_ONLY" != "true" && ! -f "$EXPERIMENT" ]]; then
    echo "Error: required file not found: $EXPERIMENT" >&2
    exit 1
fi

mapfile -t TEST_OBJECTS < <(
    python3 - "$SPLIT_FILE" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as stream:
    split = json.load(stream)

for entry in split.get("id_test_list", []):
    if not isinstance(entry, list) or len(entry) != 2:
        raise SystemExit(f"Invalid id_test_list entry: {entry!r}")
    print(f"{entry[0]}\t{entry[1]}")
PY
)

if (( ${#TEST_OBJECTS[@]} == 0 )); then
    echo "Error: id_test_list is empty in $SPLIT_FILE" >&2
    exit 1
fi

if [[ -z "$CHECKPOINT" || "$CHECKPOINT" == */* ]]; then
    echo "Error: checkpoint must be a non-empty name/number, not a path" >&2
    exit 1
fi

if [[ ! "$INFERENCES_PER_OBJECT" =~ ^[1-9][0-9]*$ ]]; then
    echo "Error: inference count must be a positive integer" >&2
    exit 1
fi

total=0
succeeded=0
failed=0

for object_entry in "${TEST_OBJECTS[@]}"; do
    IFS=$'\t' read -r category instance_id <<< "$object_entry"
    fracture_root="$DATASET_DIR/$category/$instance_id/fractures"

    mapfile -t meshes < <(find "$fracture_root" -mindepth 2 -maxdepth 2 -type f -name 'model_r_*.obj' -print 2>/dev/null | sort)
    if (( ${#meshes[@]} == 0 )); then
        echo "Warning: no fractured meshes found for $category/$instance_id" >&2
        continue
    fi
    meshes=("${meshes[@]:0:INFERENCES_PER_OBJECT}")

    for mesh in "${meshes[@]}"; do
        fracture_id="$(basename "$(dirname "$mesh")")"
        result_root="$OUTPUT_DIR/checkpoint_$CHECKPOINT/$category/$instance_id/fractures/$fracture_id"
        ((total += 1))
        if [[ "$RENDER_ONLY" == "true" ]]; then
            echo "[$total] Rendering $category/$instance_id fracture $fracture_id"
        else
            echo "[$total] Running $category/$instance_id fracture $fracture_id"
        fi

        render_args=()
        if [[ "$RENDER_ONLY" == "true" ]]; then
            render_args=(-R)
        elif [[ "$GENERATE_GIF" == "true" ]]; then
            render_args=(-g)
        fi

        if "$SCRIPT_DIR/run.sh" \
            -i "$mesh" \
            -e "$EXPERIMENT" \
            -c "$CHECKPOINT" \
            -o "$result_root" \
            "${render_args[@]}" \
            "${RUN_ARGS[@]}"; then
            ((succeeded += 1))
        else
            ((failed += 1))
            echo "Failed: $mesh" >&2
        fi
    done
done

echo
echo "Finished: $succeeded succeeded, $failed failed, $total total"
echo "Results:  $OUTPUT_DIR/checkpoint_$CHECKPOINT"

(( failed == 0 ))
