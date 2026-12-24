#!/bin/bash
# Unit p30f89d64e6 tests (core port: device, hit_hook, layer, native_dense).
#  * port table: 65 rows, each name defined as a whole word in the file it names.
#  * unit test (tests/k22_core_port): exercises all 65 ported definitions with behavioural checks.
#  * mutation self-tests: broken copies of the sources must be caught by the unit test.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="${BALOON_TEST_DIR:-/tmp/baloon_unit_p30f_test}"
rm -rf "$OUT"; mkdir -p "$OUT"
HOSTCXX=""
for c in /usr/local/corex/bin/clang++ g++ clang++ c++; do
  if [ -x "$c" ] || command -v "$c" >/dev/null 2>&1; then HOSTCXX="$c"; break; fi
done
[ -n "$HOSTCXX" ] || { echo "no C++ compiler found"; exit 2; }
HF="-std=c++17 -O2 -Wall -Wextra -ffp-contract=off -pthread"
rc=0

build_test() {
  $HOSTCXX $HF ${3:-} -I"$1/include" "$1/tests/k22_core_port/test_core_port.cpp" "$1/src/core/layer.cpp" "$1/src/core/session.cpp" "$1/src/core/weights.cpp" -o "$2"
}

echo "== unit test =="
build_test "$ROOT" "$OUT/t22" || { echo "BUILD FAILED (unit test)"; exit 1; }
timeout 600 "$OUT/t22" | tee "$OUT/t22.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "unit tests FAILED"; rc=1; }
grep -q "UNIT P30F TESTS PASSED" "$OUT/t22.log" || { echo "suite did not report PASSED"; rc=1; }

echo "== existing core test =="
$HOSTCXX $HF -Iinclude tests/k18_core/test_core.cpp src/core/layer.cpp src/core/session.cpp src/core/weights.cpp -o "$OUT/t18" && timeout 300 "$OUT/t18" | tail -1 | grep -q PASSED || { echo "core test FAILED"; rc=1; }

echo "== mutation self-tests =="
mutate() {
  local name="$1" file="$2" expr="$3" M="$OUT/mut_$1"
  rm -rf "$M"; mkdir -p "$M"; cp -r include tests src "$M/"
  sed -i "$expr" "$M/$file"
  if cmp -s "$file" "$M/$file"; then echo "mutation $name did not apply"; rc=1; return; fi
  if ! build_test "$M" "$M/t" "-Wno-error" >/dev/null 2>&1; then echo "mutant $name failed to build"; rc=1; return; fi
  if timeout 120 "$M/t" >/dev/null 2>&1; then echo "MUTANT SURVIVED: $name"; rc=1; else echo "mutant $name detected"; fi
}
D=include/baloon/core_device.hpp
L=src/core/layer.cpp
H=include/baloon/core_hit_hook.hpp
N=include/baloon/core_native.hpp
LH=include/baloon/core_layer.hpp

# device.hpp mutations
mutate arena_align  $D 's|kAlign = 256|kAlign = 128|'
mutate err_oom      $D 's|case 2: return "out of memory"|case 2: return "bad alloc"|'
mutate wave64       $D 's|d.wave = 64|d.wave = 32|'
mutate mem32g       $D 's|32768ull << 20|16384ull << 20|'
mutate nodev_err    $D 's|err->code = 100|err->code = 99|'
mutate ordchk       $D 's|ordinal >= count|ordinal > count|'

# hit_hook.hpp mutations
mutate phase_val    $H 's|Decode = 0, Prefill = 1|Decode = 1, Prefill = 0|'
mutate filter       $H 's|if (p == want) record(l, e);|record(l, e);|'
mutate vh_bound     $H 's|if (row >= rows.size()) return false;||'

# layer.cpp mutations (runtime behaviour)
mutate doorbell_mono $L 's|while (cur < v|while (cur != v|'
mutate ple_issue    $L 's|r.state != PleRun::Idle \&\& r.state != PleRun::Done|r.state != PleRun::Idle|'
mutate ple_finish   $L 's|resid\[j\] += scale|resid[j] = scale|'

# layer.hpp mutations (constants and helpers)
mutate align16      $LH 's|(n + 15) / 16 \* 16|(n + 7) / 8 * 8|'

# native_dense.hpp mutations
mutate nd_kind      $N 's|engine_kind != 1|engine_kind != 0|'
mutate nd_bytes     $N 's|(uint64_t)c \* 2|(uint64_t)c * 4|'

[ $rc -eq 0 ] && echo "ALL UNIT TESTS PASSED" || echo "UNIT TESTS FAILED"
exit $rc
