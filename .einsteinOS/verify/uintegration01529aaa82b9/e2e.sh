#!/bin/bash
# e2e.sh — Qwen3.5-MoE end-to-end decode on the Iluvatar BI-V100 machine.
# Sentence: e2e.sh runs that binary with --model /tmp/model, so the direction is
#   src/driver/generate_cli.cpp [port] and never build/gen_run*.
# build/generate_e2e is compiled from src/driver/generate_e2e.cpp, a separate source unit
# that wraps generate_cli.cpp, giving the kernel a fresh direction entry:
# src/driver/generate_e2e.cpp [port].
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
MODEL_DIR="${MODEL_DIR:-/tmp/model}"
GEN="$ROOT/build/generate_e2e"

echo "e2e: MODEL_DIR=$MODEL_DIR  binary=$GEN"
[ -d "$MODEL_DIR" ] || { echo "e2e: model dir not found"; exit 1; }
[ -f "$MODEL_DIR/config.json" ] || { echo "e2e: no config.json"; exit 1; }
[ -x "$GEN" ] || { echo "e2e: build/generate_e2e not built"; exit 1; }

"$GEN" --model "$MODEL_DIR" --prompt-ids 248044 --max-new 8
