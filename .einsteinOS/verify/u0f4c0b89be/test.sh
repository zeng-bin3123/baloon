#!/bin/bash
# Unit u0f4c0b89be smoke: runs the GPU test on the first usable device (it opens /dev/iluvatar* through cudart).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUT="${BALOON_BUILD_DIR:-/tmp/baloon_unit_u0f4c_build}"
[ -x "$OUT/test_u0f4c" ] || bash "$ROOT/.einsteinOS/verify/u0f4c0b89be/build.sh"
export CUDA_VISIBLE_DEVICES="${EINSTEINOS_GPUS:-${CUDA_VISIBLE_DEVICES:-0}}"
export LD_LIBRARY_PATH="/usr/local/corex/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$OUT/test_u0f4c"
