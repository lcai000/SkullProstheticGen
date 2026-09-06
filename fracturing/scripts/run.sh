#!/usr/bin/env bash
set -euo pipefail
# Fracture the ShapeNet dataset
#

# Set the input arguments
ROOTDIR="$1" 
if [ -z "$1" ]; then
    echo "Must pass: ROOTDIR"; exit
fi
SPLITSFILE="$2" 
if [ -z "$2" ]; then
    echo "Must pass: SPLITSFILE"; exit
fi
NUMBREAKS="$3" 
if [ -z "$3" ]; then
    NUMBREAKS="10"
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

for i in {1..8}
do
    "$SCRIPT_DIR/fracture.sh" \
        $ROOTDIR \
        $SPLITSFILE \
        $i \
        $NUMBREAKS
done
