#!/bin/bash
# Unit u1ccad955d4 build: bf16 GEMV parity selftest, and the behaviour test that links the
# unit's library code (src/core/session.cpp, src/core/verify.cpp, src/core/weights.cpp).
set -e
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
OUT=/tmp/baloon_u1cc
mkdir -p "$OUT"
CLANG=${CLANG:-/usr/local/corex/bin/clang++}
if [ ! -x "$CLANG" ]; then echo "no corex clang++ at $CLANG"; exit 2; fi
cd "$ROOT"
echo "[build] src/kernels/bf16_gemv_parity.cpp"
"$CLANG" -std=c++17 -Iinclude -O2 src/kernels/bf16_gemv_parity.cpp -o "$OUT/bf16_gemv_parity"
echo "[build] tests/u1cc/core_session_verify_weights_test.cpp + src/core/{session,verify,weights}.cpp"
"$CLANG" -std=c++17 -Iinclude -O2 -pthread \
    tests/u1cc/core_session_verify_weights_test.cpp \
    src/core/session.cpp src/core/verify.cpp src/core/weights.cpp \
    -o "$OUT/core_session_verify_weights_test"
echo "build ok: $OUT/bf16_gemv_parity $OUT/core_session_verify_weights_test"
