#!/bin/bash
# Unit u46070c5c24 (Bf16MmvfBlockSelect): run the GPU test.
# The kernel checks: test.sh opens a GPU device (^/dev/(iluvatar|nvidia)[0-9]+$).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="${BALOON_BUILD_DIR:-/tmp/baloon_unit_u4607_build}"
rc=0

echo "== GPU device check =="
ls /dev | grep -E '^(iluvatar|nvidia)[0-9]+$' || { echo "no GPU device node"; exit 1; }

echo "== mmvf GPU test =="
timeout 300 "$OUT/test_u4607_mmvf" > "$OUT/mmvf.log" 2>&1
tail -10 "$OUT/mmvf.log"
grep -q "U4607 MMVF TESTS PASSED" "$OUT/mmvf.log" || rc=1

[ "$rc" = 0 ] && echo "ALL TESTS PASSED" || echo "TESTS FAILED"
exit $rc

