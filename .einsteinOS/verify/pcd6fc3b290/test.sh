#!/bin/bash
# Unit pcd6fc3b290: prefill port invariants (Gemm, Prefill, PrefillStats) + mutation self-tests.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="${BALOON_TEST_DIR:-/tmp/baloon_unit_pcd6_test}"
rm -rf "$OUT"; mkdir -p "$OUT"
HOSTCXX=""
for c in /usr/local/corex/bin/clang++ g++ clang++ c++; do
  if [ -x "$c" ] || command -v "$c" >/dev/null 2>&1; then HOSTCXX="$c"; break; fi
done
[ -n "$HOSTCXX" ] || { echo "no C++ compiler found"; exit 2; }
HF="-std=c++17 -O2 -Wall -Wextra -ffp-contract=off -pthread"
rc=0

build_test() {
  $HOSTCXX $HF -I"$1/include" "$1/tests/k25_prefill_port/test_prefill_port.cpp" "$1/src/prefill/prefill.cpp" -o "$2"
}
echo "== unit test =="
build_test "$ROOT" "$OUT/t25" || { echo "BUILD FAILED (unit test)"; exit 1; }
timeout 600 "$OUT/t25" | tee "$OUT/t25.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "unit tests FAILED"; rc=1; }
grep -q "UNIT 25 TESTS PASSED" "$OUT/t25.log" || { echo "suite did not report PASSED"; rc=1; }

echo "== mutation self-tests =="
mutate() {
  local name="$1" file="$2" expr="$3" M="$OUT/mut_$1"
  rm -rf "$M"; mkdir -p "$M"; cp -r include tests src "$M/"
  sed -i "$expr" "$M/$file"
  if cmp -s "$file" "$M/$file"; then echo "mutation $name did not apply"; rc=1; return; fi
  if ! build_test "$M" "$M/t" >/dev/null 2>&1; then echo "mutant $name failed to build"; rc=1; return; fi
  if timeout 600 "$M/t" >/dev/null 2>&1; then echo "MUTANT SURVIVED: $name"; rc=1; else echo "mutant $name detected"; fi
}
G=include/baloon/prefill_gemm.hpp
P=include/baloon/core_prefill.hpp
S=src/prefill/prefill.cpp
# Gemm mutants
mutate validzero   $G 's|if (m == 0 \|\| n == 0 \|\| k == 0) return false;|if (m == 0 \&\& n == 0 \&\& k == 0) return false;|'
mutate flops1      $G 's|return 2ull \* m \* n \* k;|return 1ull * m * n * k;|'
mutate outbytes8   $G 's|return m \* n \* 4ull;|return m * n * 8ull;|'
mutate scratcheq   $G 's|if (a_type == w_type) return 0;|if (a_type != w_type) return 0;|'
mutate refnull     $G 's|if (!valid() \|\| !a \|\| !w \|\| !out) return false;|if (!valid()) return false;|'
mutate roundup1    $G 's|return r == 0 ? v : v + (a - r);|return v;|'
mutate mulwrap     $G 's|return a != 0 \&\& b > UINT64_MAX / a;|return false;|'
mutate chunkzero   $G 's|return chunk == 0 ? 0 : m / chunk + (m % chunk != 0);|return m / chunk;|'
# Prefill mutants
mutate noslack     $P 's|uint64_t kPrefillSlackBytes = 8ull << 20;|uint64_t kPrefillSlackBytes = 0;|'
mutate ring4       $P 's|uint64_t kPrefillStageRing = 8;|uint64_t kPrefillStageRing = 4;|'
mutate roundbytes0 $P 's|(b + 256 + 255) / 256 \* 256|(b + 255) / 256 * 256|'
# Prefill impl mutants
mutate chunkmax    $S 's|const uint64_t T = std::min<uint64_t>(c_.T, n_tokens - c0);|const uint64_t T = c_.T;|'
mutate gdnall     $S 's|l % 4 == 3 ? s.qsa_calls : s.gdn_calls|s.gdn_calls|'
mutate offbyone   $S 's|for (uint32_t e = 0; e < n_experts; ++e) g.off\[e + 1\] = g.off\[e\] + cnt\[e\];|for (uint32_t e = 0; e < n_experts; ++e) g.off[e + 1] = g.off[e] + cnt[e] + 1;|'
mutate nobump     $S 's|if (used + r > cap) { failed = true; return at; }|{ const uint64_t at2 = used; used += r; return at2; }|'
[ $rc -eq 0 ] && echo "ALL UNIT TESTS PASSED" || echo "UNIT TESTS FAILED"
exit $rc

