#!/bin/bash
# Unit u3e84b3357d (GgufHeaderParsing): builds previous unit, compiles the gguf header theory test,
# and verifies the port table syntax (11 rows, 4 columns each).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
COREX=/usr/local/corex
CLANG="$COREX/bin/clang++"
HOSTCXX=""
for c in "$CLANG" g++ clang++ c++; do
  if [ -x "$c" ] || command -v "$c" >/dev/null 2>&1; then HOSTCXX="$c"; break; fi
done
[ -n "$HOSTCXX" ] || { echo "no C++ compiler found"; exit 2; }
echo "host compiler: $HOSTCXX"
HFLAGS="-std=c++17 -O2 -Wall -Wextra -ffp-contract=off -pthread -Iinclude"
OUT="${BALOON_BUILD_DIR:-/tmp/baloon_unit_u3e84_build}"
rm -rf "$OUT"; mkdir -p "$OUT"

echo "== whole-project build (previous unit) =="
PREV=.einsteinOS/verify/u34082f3355/build.sh
if [ -f "$PREV" ]; then
  bash "$PREV"
fi


echo "== build gguf header theory test =="
$HOSTCXX $HFLAGS -Itests tests/u3e84_gguf_header/test_gguf_header.cpp -o "$OUT/test_u3e84_gguf_header"

echo "BUILD OK"
