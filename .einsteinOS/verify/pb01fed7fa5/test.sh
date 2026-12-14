#!/bin/bash
# Unit pb01fed7fa5: device invariants of weighted RMS norm, qsa gate/norm, and s2_gemv_fast against host references.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT"
OUT="${BALOON_BUILD_DIR:-/tmp/baloon_unit_pb01_build}"; T="$OUT/test_pb01"
[ -x "$T" ] || { bash .einsteinOS/verify/pb01fed7fa5/build.sh || exit 2; }
"$T" || { echo "TEST FAILED"; exit 1; }
echo "TEST OK"
