#!/bin/bash
# Unit u8f88bbe0ea smoke: runs the host+GPU test on the usable devices, then the overlap benchmark.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUT="${BALOON_BUILD_DIR:-/tmp/baloon_unit_u8f88_build}"
[ -x "$OUT/test_u8f88" ] || bash "$ROOT/.einsteinOS/verify/u8f88bbe0ea/build.sh"
export CUDA_VISIBLE_DEVICES="${EINSTEINOS_GPUS:-${CUDA_VISIBLE_DEVICES:-0}}"
export LD_LIBRARY_PATH="/usr/local/corex/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OVERLAP_BIN="$OUT/overlap_main"
"$OUT/test_u8f88"
"$OUT/overlap_main" 0 1024
