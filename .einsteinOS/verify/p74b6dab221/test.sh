#!/bin/bash
# Unit p74b6dab221: traits/backend + native-expert surface invariants (tests k31, k53, k20).
# Port table is checked by the kernel.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="${BALOON_TEST_DIR:-/tmp/baloon_unit_p74b6_test}"
rm -rf "$OUT"; mkdir -p "$OUT"
CXX=""
for c in /usr/local/corex/bin/clang++ g++ clang++ c++; do
  if [ -x "$c" ] || command -v "$c" >/dev/null 2>&1; then CXX="$c"; break; fi
done
[ -n "$CXX" ] || { echo "no C++ compiler"; exit 2; }
F="-std=c++17 -O1 -Wall -Wextra -ffp-contract=off -pthread"
ISA512="-mavx512bw -mavx512dq -mavx512f -mavx512vbmi -mavx512vl -mavx512vnni -mf16c -mfma"
rc=0

build_run() {  # build_run <root> <test.cpp> <exe> <logname>
  local R="$1" T="$2" E="$3" L="$4"
  ( cd "$ROOT" && $CXX $F $ISA512 -I"$R/include" "$T" "$R/src/cpu/native_expert.cpp" src/cpu/expert_q2.cpp src/cpu/iq_rows_avx512.cpp -o "$E" ) 2>"$OUT/$L.cc" || return 2
  ( cd "$ROOT" && "$E" ) >"$OUT/$L.run" 2>&1
}
echo "== unit 31 (traits + backend) =="
build_run "$ROOT" tests/k31_native_traits/test_traits.cpp "$OUT/t31" t31 || { tail -20 "$OUT/t31.cc" "$OUT/t31.run"; rc=1; }
tail -1 "$OUT/t31.run"; grep -q "UNIT 31 TESTS PASSED" "$OUT/t31.run" || rc=1
echo "== unit 53 (native expert surface) =="
build_run "$ROOT" tests/k53_native_port/test_native_port.cpp "$OUT/t53" t53 || { tail -20 "$OUT/t53.cc" "$OUT/t53.run"; rc=1; }
tail -2 "$OUT/t53.run"; [ -s "$OUT/t53.run" ] || rc=1
grep -q "FAIL" "$OUT/t53.run" && rc=1
echo "== unit 20 still passes =="
$CXX $F -Iinclude $ISA512 tests/k20_native/test_native.cpp src/cpu/expert_q2.cpp src/cpu/iq_rows_avx512.cpp -o "$OUT/t20" && "$OUT/t20" | tail -1 || rc=1

[ "$rc" = 0 ] && echo "ALL TESTS PASSED" || echo "TESTS FAILED"
exit $rc
