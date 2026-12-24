#!/bin/bash
# Unit p33fd5fee34 smoke test: opens /dev/iluvatar0 (cudaSetDevice), exercises six new kernels.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUT="${BALOON_BUILD_DIR:-/tmp/baloon_unit_p33f_build}"
[ -x "$OUT/test_p33f" ] || { echo "test binary not found; run build.sh first"; exit 1; }
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:/usr/local/corex/lib"
echo "running test_p33f..."
"$OUT/test_p33f"
echo "smoke: ok"
