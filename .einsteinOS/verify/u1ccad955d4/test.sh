#!/bin/bash
# Unit u1ccad955d4 smoke: run bf16 gemv parity selftest.
OUT=/tmp/baloon_u1cc
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
if [ ! -x "$OUT/bf16_gemv_parity" ]; then
    bash "$ROOT/.einsteinOS/verify/u1ccad955d4/build.sh"
fi
"$OUT/bf16_gemv_parity" --selftest
