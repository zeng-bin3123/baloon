#!/bin/bash
# Unit ua6e71eabeb build: the SessionTokenLoop / SpeculativeVerifyWindow behaviour test, linking the library code
# src/core/session.cpp, src/core/verify.cpp and src/core/layer.cpp.
set -e
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
OUT=/tmp/baloon_ua6e
mkdir -p "$OUT"
CLANG=${CLANG:-/usr/local/corex/bin/clang++}
if [ ! -x "$CLANG" ]; then echo "no corex clang++ at $CLANG"; exit 2; fi
cd "$ROOT"
echo "[build] tests/ua6e/session_verify_unit_test.cpp + src/core/{session,verify,layer}.cpp"
"$CLANG" -std=c++17 -Iinclude -O2 -pthread \
    tests/ua6e/session_verify_unit_test.cpp src/core/session.cpp src/core/verify.cpp src/core/layer.cpp \
    -o "$OUT/session_verify_unit_test"
echo "build ok: $OUT/session_verify_unit_test"
