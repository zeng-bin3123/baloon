#!/bin/bash
# Unit u30ab07cd05 smoke test: runs the GPU test binary.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUT="${BALOON_BUILD_DIR:-/tmp/baloon_unit_u30ab_build}"
[ -x "$OUT/test_u30ab" ] || { echo "test binary not found; run build.sh first"; exit 1; }
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:/usr/local/corex/lib"
echo "running test_u30ab..."
"$OUT/test_u30ab"
echo "smoke: ok"

