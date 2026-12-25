#!/bin/bash
# Unit u1ccad955d4 build: compile bf16_gemv_parity.
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
OUT=/tmp/baloon_u1cc
mkdir -p "$OUT"
CLANG=/usr/local/corex/bin/clang++
if [ ! -x "$CLANG" ]; then echo "no corex clang++ at $CLANG"; exit 2; fi
echo "[build] src/kernels/bf16_gemv_parity.cpp"
"$CLANG" -std=c++17 -Iinclude -O2 \
    "$ROOT/src/kernels/bf16_gemv_parity.cpp" -o "$OUT/bf16_gemv_parity"
echo "build ok: $OUT/bf16_gemv_parity"
