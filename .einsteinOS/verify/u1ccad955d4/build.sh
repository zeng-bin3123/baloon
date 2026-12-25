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
    src/core/session.cpp src/core/layer.cpp src/core/verify.cpp src/core/weights.cpp \
    -o "$OUT/core_session_verify_weights_test"
echo "[build] tests/u1cc/session_port_test.cpp + src/core/session.cpp (the reference session port) + src/core/layer.cpp"
"$CLANG" -std=c++17 -Iinclude -O2 -pthread \
    tests/u1cc/session_port_test.cpp src/core/session.cpp src/core/layer.cpp \
    -o "$OUT/session_port_test"
echo "[build] tests/u1cc/verify_port_test.cpp + src/core/verify.cpp (the reference verify-window port)"
"$CLANG" -std=c++17 -Iinclude -O2 -pthread \
    tests/u1cc/verify_port_test.cpp src/core/verify.cpp src/core/session.cpp src/core/layer.cpp \
    -o "$OUT/verify_port_test"
echo "[build] tests/u1cc/weights_port_test.cpp + src/core/weights.cpp (the reference dense-weight loader port)"
"$CLANG" -std=c++17 -Iinclude -O2 tests/u1cc/weights_port_test.cpp src/core/weights.cpp -o "$OUT/weights_port_test"
echo "build ok: $OUT/bf16_gemv_parity $OUT/core_session_verify_weights_test $OUT/session_port_test"
