#!/bin/bash
# Unit ube91486083: run GPU tests for dequant_kernel and dequant_s2_kernel.
# No port map check — the kernel verifies the port map independently.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
export LD_LIBRARY_PATH="/usr/local/corex/lib64:${LD_LIBRARY_PATH:-}"
export CUDA_VISIBLE_DEVICES="${EINSTEINOS_GPUS:-${CUDA_VISIBLE_DEVICES:-0}}"
OUT="${BALOON_BUILD_DIR:-/tmp/baloon_unit_ube91_build}"

echo "== GPU device check =="
ls /dev | grep -qE '^(iluvatar|nvidia)[0-9]+$' || { echo "no GPU device node"; exit 2; }

echo "== dequant_s2 GPU test =="
timeout 300 "$OUT/test_dequant_s2"

echo "== S2 canonical reference test =="
timeout 300 "$OUT/test_k36"
