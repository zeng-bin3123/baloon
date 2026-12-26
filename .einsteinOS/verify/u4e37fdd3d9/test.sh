#!/bin/bash
# test.sh for unit u4e37fdd3d9
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
export LD_LIBRARY_PATH="/usr/local/corex/lib64:${LD_LIBRARY_PATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${EINSTEINOS_GPUS:-0}}"
BIN="$ROOT/build/test_u4e37fdd3d9"
[ -x "$BIN" ] || { echo "$BIN missing — run build.sh first"; exit 1; }
timeout 300 "$BIN" 2>&1; r=$?
[ $r -eq 0 ] && echo "ALL U4E37FDD3D9 TESTS PASSED" || echo "FAIL (exit $r)"
exit $r
