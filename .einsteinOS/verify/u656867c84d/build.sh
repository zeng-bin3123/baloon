#!/bin/bash
# Unit u656867c84d (GdnLayerComposition) build: Lean module gate + host objects + the unit's tests.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="${BALOON_BUILD_DIR:-/tmp/baloon_unit_u6568_build}"
rm -rf "$OUT"; mkdir -p "$OUT"

echo "== lean modules =="
f=lean/u6568/GdnLayerComposition.lean
[ -s "$f" ] || { echo "missing $f"; exit 1; }
if grep -qwE 'sorry|native_decide|admit' "$f"; then echo "unproved step in $f"; exit 1; fi

echo "== host compiler =="
HOSTCXX=""
for c in g++ clang++ c++ /usr/local/corex/bin/clang++; do if command -v "$c" >/dev/null 2>&1; then HOSTCXX="$c"; break; fi; done
[ -n "$HOSTCXX" ] || { echo "no host C++ compiler"; exit 2; }
echo "$HOSTCXX"
HF="-std=c++17 -O2 -Wall -ffp-contract=off -pthread -Iinclude -Isrc -Itests"

echo "== host objects =="
"$HOSTCXX" $HF -c src/core/layer.cpp -o "$OUT/layer.o"

echo "== tests =="
"$HOSTCXX" $HF tests/u6568/test_gdn_layer_composition.cpp "$OUT/layer.o" -o "$OUT/test_u6568_layer" -lm
"$HOSTCXX" $HF tests/k40_u649/test_activation_contract.cpp "$OUT/layer.o" -o "$OUT/test_u649_activation" -lm
echo "build: ok"
