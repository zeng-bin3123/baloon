#!/bin/bash
# Unit u1ccad955d4 smoke: bf16 GEMV parity selftest, then the session/verify/weights behaviour test.
OUT=/tmp/baloon_u1cc
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
if [ ! -x "$OUT/bf16_gemv_parity" ] || [ ! -x "$OUT/core_session_verify_weights_test" ] || [ ! -x "$OUT/session_port_test" ] || [ ! -x "$OUT/verify_port_test" ] || [ ! -x "$OUT/weights_port_test" ]; then
    bash "$ROOT/.einsteinOS/verify/u1ccad955d4/build.sh" || exit 1
fi
rc=0
"$OUT/bf16_gemv_parity" --selftest || rc=1
"$OUT/core_session_verify_weights_test" || rc=1
"$OUT/session_port_test" || rc=1
"$OUT/verify_port_test" || rc=1
"$OUT/weights_port_test" || rc=1
exit $rc
