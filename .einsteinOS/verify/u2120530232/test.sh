#!/bin/bash
# Unit u2120530232: run the CPU expert path tests (AVX-512 kernels, pool, table, parity) and earlier regressions.
# The kernel checks the port table itself; this script tests the code.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
B="${BALOON_BUILD_DIR:-/tmp/baloon_unit_u2120_build}"
W="$(mktemp -d)"; trap 'rm -rf "$W"' EXIT
[ -x "$B/test_unit" ] || { echo "FAIL: $B/test_unit not found (run build.sh first)"; exit 1; }
rc=0
run() { local name="$1"; shift; echo "== $name"; "$@" || { echo "$name FAILED"; rc=1; }; }
run "unit host checks" "$B/test_unit"
run "forced AVX2 path" env REF_FORCE_AVX2=1 "$B/test_unit" --force-avx2
run "multi-token bitwise" "$B/expert_multi_test"
PACK="${BALOON_EXPERTS:-}"
if [ -z "$PACK" ] || [ ! -r "$PACK" ]; then PACK="$W/experts.bin"; "$B/make_pack" "$PACK" 11 || { echo "make_pack FAILED"; exit 1; }; echo "(synthetic pack)"; fi
run "expert pool" "$B/pool_test" "$PACK" 0
run "expert parity" "$B/expert_parity" "$PACK" 0 3
run "k14 cpu kernels" "$B/test_k14_cpu"
run "k43 pool/cache" "$B/test_k43"
run "unit9 controller" "$B/test_unit9"
[ $rc -eq 0 ] && echo "ALL UNIT TESTS PASSED" || echo "UNIT TESTS FAILED"
exit $rc
