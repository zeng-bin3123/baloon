#!/bin/bash
# Unit p7849260046: suffix drafter out-of-class definitions (src/spec/suffix_drafter.cpp) —
# mix, reset, key_at, find_slot, append, propose — plus the inline constructor in the header.
# Port-table correctness (.einsteinOS/port/p7849260046.tsv, 7 rows) is verified by the kernel.
# This script: (1) verifies src/spec/suffix_drafter.cpp compiles as a standalone object;
# (2) runs the unit9 suffix-drafter suite; (3) runs the unit13 theory + port suite;
# (4) runs the integration suffix_drafter_test (k39 legacy + k60 port layer);
# (5) mutation self-tests on include/baloon/suffix_drafter.hpp that the integration test catches.
# There is intentionally NO in-script port-count or name check here.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="${BALOON_TEST_DIR:-/tmp/baloon_unit_p784_test}"
rm -rf "$OUT"; mkdir -p "$OUT"
HOSTCXX=""
for c in /usr/local/corex/bin/clang++ g++ clang++ c++; do
  if [ -x "$c" ] || command -v "$c" >/dev/null 2>&1; then HOSTCXX="$c"; break; fi
done
[ -n "$HOSTCXX" ] || { echo "no C++ compiler found"; exit 2; }
HF="-std=c++17 -O2 -Wall -Wextra -ffp-contract=off -pthread"
rc=0

build_u9()  { (cd "$1" && $HOSTCXX $HF -Iinclude -Itests/unit9  tests/unit9/*.cpp  -o "$2"); }
build_u13() { (cd "$1" && $HOSTCXX $HF -Iinclude -Itests/unit13 tests/unit13/*.cpp -o "$2"); }
build_int() {
  (cd "$1" && $HOSTCXX $HF -Iinclude -Itests/unit9 -Itests/k39_integration -Itests/k60_integration \
      tests/k60_integration/suffix_drafter_test.cpp \
      tests/unit9/test_suffix_drafter.cpp \
      tests/unit9/test_spec_theory.cpp \
      tests/unit13/test_suffix_theory.cpp \
      tests/unit13/test_spec_port.cpp \
      -o "$2")
}

echo "== compile src/spec/suffix_drafter.cpp as standalone object =="
$HOSTCXX $HF -Iinclude -c src/spec/suffix_drafter.cpp -o "$OUT/suffix_drafter.o" \
  || { echo "COMPILE FAILED: src/spec/suffix_drafter.cpp"; exit 1; }
echo "suffix_drafter.cpp compiled OK"

echo "== unit9 test (suffix drafter) =="
build_u9 "$ROOT" "$OUT/t9" || { echo "BUILD FAILED (unit9)"; exit 1; }
"$OUT/t9" | tee "$OUT/t9.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "unit9 tests FAILED"; rc=1; }
grep -q "UNIT9 TESTS PASSED" "$OUT/t9.log" || { echo "unit9 did not report PASSED"; rc=1; }

echo "== unit13 test (suffix theory + port-layer) =="
build_u13 "$ROOT" "$OUT/t13" || { echo "BUILD FAILED (unit13)"; exit 1; }
"$OUT/t13" | tee "$OUT/t13.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "unit13 tests FAILED"; rc=1; }
grep -q "UNIT13 TESTS PASSED" "$OUT/t13.log" || { echo "unit13 did not report PASSED"; rc=1; }

echo "== integration suffix_drafter_test (k60 port layer + k39 legacy) =="
build_int "$ROOT" "$OUT/t_int" || { echo "BUILD FAILED (integration)"; exit 1; }
"$OUT/t_int" | tee "$OUT/t_int.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "integration test FAILED"; rc=1; }
grep -q "port layer PASS" "$OUT/t_int.log" || { echo "port layer did not report PASS"; rc=1; }
grep -q "suffix_drafter_test PASSED" "$OUT/t_int.log" || { echo "suffix_drafter_test did not report PASSED"; rc=1; }

echo "== mutation self-tests (include/baloon/suffix_drafter.hpp) =="
# Each mutation changes exactly one behaviour; the integration test must catch it.
# Note: mutations are on the header (the out-of-class definitions in src/spec/suffix_drafter.cpp
# provide the same logic; the header's inline definitions are what the test suite exercises).
mutate() {
  local name="$1" expr="$2" M="$OUT/mut_$1"
  rm -rf "$M"; mkdir -p "$M"; cp -r include src tests "$M/"
  sed -i "$expr" "$M/include/baloon/suffix_drafter.hpp"
  if cmp -s include/baloon/suffix_drafter.hpp "$M/include/baloon/suffix_drafter.hpp"; then
    echo "mutation $name did not apply"; rc=1; return
  fi
  if ! build_int "$M" "$M/t" >/dev/null 2>&1; then
    echo "mutant $name failed to build"; rc=1; return
  fi
  if timeout 120 "$M/t" >/dev/null 2>&1; then
    echo "MUTANT SURVIVED: $name"; rc=1
  else
    echo "mutant $name detected"
  fi
}
# mix: strip the xorshift-29 fold (the third line of the hash round)
mutate mix_fold     's|x \^= x >> 29; return x;|return x;|'
# mix: use a wrong FNV prime (0x...b5 instead of 0x...b3)
mutate mix_prime    's|x \*= 0x100000001b3ull;|x *= 0x100000001b5ull;|'
# key_at: start the trigram loop one position later (only 2 tokens hashed, not 3)
mutate key_at_start 's|for (uint64_t j = i - 2; j <= i; ++j)|for (uint64_t j = i - 1; j <= i; ++j)|'
# reset: skip clearing the history vector
mutate reset_hist   's|hist_.clear();|// hist_.clear();|'
# reset: skip clearing the slot table
mutate reset_slots  's|for (Slot\& s : slots_) s = Slot{};|// for (Slot\& s : slots_) s = Slot{};|'
# find_slot: remove the key-equality check (slot is never returned)
mutate find_slot_match 's|if (slots_\[i\].key == key) return \&slots_\[i\];||'
# append: skip shifting older positions out (ways always has pos[0] only)
mutate append_shift 's|for (uint32_t w = std::min<uint32_t>(s.n, WAYS - 1); w > 0; --w) s.pos\[w\] = s.pos\[w - 1\];||'
# propose: use >= instead of > for best_len update (oldest match wins ties instead of newest)
mutate propose_cmp  's|if (len > best_len) { best_len = len; best_end = p; }|if (len >= best_len) { best_len = len; best_end = p; }|'
# propose: remove the min_match guard (always proposes if any match exists)
mutate propose_min  's|if (best_len < min_match_) return out;||'
# propose: off-by-one in continuation copy (reads one position too early)
mutate cont_off1    's|hist_\[best_end + 1 + j\]|hist_[best_end + j]|'

[ $rc -eq 0 ] && echo "ALL UNIT TESTS PASSED" || echo "UNIT TESTS FAILED"
exit $rc
