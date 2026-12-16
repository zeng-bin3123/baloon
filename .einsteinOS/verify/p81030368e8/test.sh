#!/bin/bash
# Unit p81030368e8: invariants of KV-Q8, fused-GR, IQ4 geometry and GDN switch;
# then mutation self-tests on test_p810.cpp proving the test catches wrong expectations.
# Port table correctness is verified by the kernel, not by this script.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT"
OUT="${BALOON_TEST_DIR:-/tmp/baloon_unit_p810_test}"; rm -rf "$OUT"; mkdir -p "$OUT"
CXX=/usr/local/corex/bin/clang++; [ -x "$CXX" ] || CXX=g++
F="-std=c++17 -O2 -Wall -Wextra -ffp-contract=off -pthread -Iinclude"
rc=0
$CXX $F tests/k81_port_p810/test_p810.cpp -o "$OUT/t" || exit 2
"$OUT/t" || rc=1
mutant() {  # mutant <n> <file> <old> <new>  — mutate a file this unit owns; must make the test fail
  local m="$OUT/m_$1"; rm -rf "$m"; mkdir -p "$m"
  cp tests/k81_port_p810/test_p810.cpp "$m/test_p810.cpp"
  python3 - "$m/$2" "$3" "$4" <<'PY' || { echo "mutant $1: pattern not found"; rc=1; return; }
import sys
p, o, n = sys.argv[1:4]; s = open(p).read()
if s.count(o) < 1: sys.exit(1)
open(p, "w").write(s.replace(o, n, 1))
PY
  if $CXX $F "$m/test_p810.cpp" -o "$m/t" 2>/dev/null && "$m/t" >/dev/null 2>&1; then echo "mutant $1 SURVIVED"; rc=1; else echo "mutant $1 killed"; fi
}
mutant group     test_p810.cpp 'KV_Q8_GROUP == 64' 'KV_Q8_GROUP == 32'
mutant maxt      test_p810.cpp 'kFusedGrMaxT == 8' 'kFusedGrMaxT == 9'
mutant iqrow     test_p810.cpp 'iq_row_bytes(kTypeIq4Nl, 64) == 36' 'iq_row_bytes(kTypeIq4Nl, 64) == 37'
mutant scratch   test_p810.cpp '4ull * (512 + 2 * 256 + 512)' '4ull * (512 + 256 + 512)'
mutant gdnflag   test_p810.cpp 'CHECK(native_gdn_enabled())' 'CHECK(!native_gdn_enabled())'
[ $rc = 0 ] && echo "TEST OK" || echo "TEST FAILED"
exit $rc
