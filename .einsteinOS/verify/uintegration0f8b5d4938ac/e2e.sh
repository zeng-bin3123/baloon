#!/bin/bash
# End-to-end run of the forward on the model in $MODEL_DIR; the kernel reads the "generated:" line.
set -uo pipefail
MODEL_DIR="${MODEL_DIR:-/tmp/model}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT"
[ -d "$MODEL_DIR" ] || { echo "e2e: MODEL_DIR=$MODEL_DIR does not exist"; exit 2; }
[ -x build/generate_model ] || { echo "e2e: build/generate_model missing"; exit 3; }
exec build/generate_model --model "$MODEL_DIR" --bench
