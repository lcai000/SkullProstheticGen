#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export DEEPJOIN_DEVICE="${DEEPJOIN_DEVICE:-auto}"
export DEEPJOIN_SAMPLE_POINTS="${DEEPJOIN_SAMPLE_POINTS:-250000}"
export DEEPJOIN_SDF_SURFACE_POINTS="${DEEPJOIN_SDF_SURFACE_POINTS:-250000}"
exec "$SCRIPT_DIR/run.sh" "$@"
