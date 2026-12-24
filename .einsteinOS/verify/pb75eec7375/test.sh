#!/bin/bash
# Unit pb75eec7375: suffix drafter invariant tests + mutation self-tests.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="${BALOON_TEST_DIR:-/tmp/baloon_unit_pb75_test}"
rm -rf "$OUT"; mkdir -p "$OUT"
HOSTCXX=""
for c in /usr/local/corex/bin/clang++ g++ clang++ c++; do
  if [ -x "$c" ] || command -v "$c" >/dev/null 2>&1; then HOSTCXX="$c"; break; fi
done
[ -n "$HOSTCXX" ] || { echo "no C++ compiler found"; exit 2; }
HF="-std=c++17 -O2 -Wall -Wextra -ffp-contract=off -pthread"
rc=0
build_u9() { (cd "$1" && $HOSTCXX $HF -Iinclude -Itests/unit9 tests/unit9/*.cpp -o "$2"); }
build_u13() { (cd "$1" && $HOSTCXX $HF -Iinclude -Itests/unit13 tests/unit13/*.cpp -o "$2"); }
echo "== unit9 test (suffix drafter) =="
build_u9 "$ROOT" "$OUT/t9" || { echo "BUILD FAILED (unit9)"; exit 1; }
"$OUT/t9" | tee "$OUT/t9.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "unit9 tests FAILED"; rc=1; }
grep -q "UNIT9 TESTS PASSED" "$OUT/t9.log" || { echo "unit9 did not report PASSED"; rc=1; }
echo "== unit13 test (suffix theory) =="
build_u13 "$ROOT" "$OUT/t13" || { echo "BUILD FAILED (unit13)"; exit 1; }
"$OUT/t13" | tee "$OUT/t13.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "unit13 tests FAILED"; rc=1; }
grep -q "UNIT13 TESTS PASSED" "$OUT/t13.log" || { echo "unit13 did not report PASSED"; rc=1; }
echo "== mutation self-tests =="
mutate() {
  local name="$1" file="$2" expr="$3" M="$OUT/mut_$1"
  rm -rf "$M"; mkdir -p "$M"; cp -r include src tests "$M/"
  sed -i "$expr" "$M/$file"
  if cmp -s "$file" "$M/$file"; then echo "mutation $name did not apply"; rc=1; return; fi
  if ! build_u9 "$M" "$M/t" >/dev/null 2>&1; then echo "mutant $name failed to build"; rc=1; return; fi
  if "$M/t" >/dev/null 2>&1; then echo "MUTANT SURVIVED: $name"; rc=1; else echo "mutant $name detected"; fi
}
S=include/baloon/suffix_drafter.hpp
mutate probe_wrap        $S 's#return (i + 1) % cap;#return i % cap;#'
mutate way_newest_first  $S 's#out.push_back(e);#out.push_back(pos.empty() ? e : pos[0]);#'
mutate match_bound       $S 's#len <= p#len < p#'
mutate cont_bound        $S 's#q <= hi \&\& k < max_k#k < max_k#'
mutate propose_min_check $S 's#if (best_len < min_match_) return out;#if (best_len < 1) return out;#'
mutate skip_cur          $S 's#if (p >= cur) continue;#if (false) continue;#'
mutate cont_off_by_one   $S 's#hist_\[best_end + 1 + j\]#hist_[best_end + j]#'
mutate wrong_best_end    $S 's#best_len = len; best_end = p;#best_len = len; best_end = cur;#'
mutate way_count         $S 's#if (s.n < WAYS) ++s.n;##'
mutate pos_zero          $S 's#s.pos\[0\] = e; return;#s.pos[0] = 0; return;#'
mutate min_match_ctor    $S 's#min_match_(std::max<uint64_t>(3, min_match))#min_match_(min_match)#'
mutate cap_doubling      $S 's#while (cap < table_slots) cap <<= 1;#cap = table_slots;#'
[ $rc -eq 0 ] && echo "ALL UNIT TESTS PASSED" || echo "UNIT TESTS FAILED"
exit $rc

