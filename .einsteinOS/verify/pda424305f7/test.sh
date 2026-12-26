#!/bin/bash
# Unit pda424305f7: port-table grep (76 rows) + unit test + 22 mutation kills.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="${BALOON_TEST_DIR:-/tmp/baloon_unit_pda_test}"
rm -rf "$OUT"; mkdir -p "$OUT"
HOSTCXX=""
for c in /usr/local/corex/bin/clang++ g++ clang++ c++; do
  if [ -x "$c" ] || command -v "$c" >/dev/null 2>&1; then HOSTCXX="$c"; break; fi
done
[ -n "$HOSTCXX" ] || { echo "no C++ compiler"; exit 2; }
HF="-std=c++17 -O2 -Wall -Wextra -ffp-contract=off -pthread"
rc=0
echo "== port table =="
TSV=".einsteinOS/port/pda424305f7.tsv"
[ -f "$TSV" ] || { echo "MISSING TSV"; exit 2; }
ok=1
while IFS=$'\t' read -r _ _ f n; do
  grep -qw "$n" "$f" 2>/dev/null || { echo "PORT FAIL: $n in $f"; ok=0; rc=1; }
done < "$TSV"
[ "$ok" = 1 ] && echo "76/76 OK"
bt(){ $HOSTCXX $HF ${3:-} -I"$1/include" \
       "$1/tests/kpda_kernels_port/test_kernels_port.cpp" -o "$2"; }
echo "== unit test =="
bt "$ROOT" "$OUT/tpda" || { echo "BUILD FAILED"; exit 1; }
"$OUT/tpda" | tee "$OUT/tpda.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "FAILED (exit)"; rc=1; }
grep -q "UNIT PDA424305F7 TESTS PASSED" "$OUT/tpda.log" || { echo "no PASSED line"; rc=1; }
echo "== mutation self-tests =="
mutate(){
  local name="$1" file="$2" expr="$3" M="$OUT/mut_$1"
  rm -rf "$M"; mkdir -p "$M"; cp -r include tests "$M/"
  sed -i "$expr" "$M/$file"
  cmp -s "$file" "$M/$file" && { echo "did not apply: $name"; rc=1; return; }
  bt "$M" "$M/t" "-Wno-error" >/dev/null 2>&1 || { echo "build fail: $name"; rc=1; return; }
  timeout 60 "$M/t" >/dev/null 2>&1 && { echo "SURVIVED: $name"; rc=1; } || echo "caught: $name"
}
PK=include/baloon/port_kernels_ref.hpp
PS=include/baloon/port_scalar.hpp
mutate bf16_round  $PK 's|0x7FFFu + lsb|0x7FFEu + lsb|'
mutate s2_level    $PK 's|cb\.levels\[s2_code(codes, e)\]|cb.levels[0]|'
mutate s2q8_dot    $PK 's|(int32_t)cb\.levels\[s2_code(row, e)\] \* (int32_t)xq\[e\]|(int32_t)0|'
mutate gdnab_beta  $PK 's|beta\[i\] = sigmoid(b\[i\])|beta[i] = 1.f|'
mutate gdncl2_norm $PK 's|native_gdn_l2_norm(out, s\.hk, s\.dk, eps);||'
mutate fgr_maxt    $PK 's|T <= kFusedGrMaxT|T < kFusedGrMaxT|'
mutate iq_supp     $PK 's|type == kTypeIq4Nl \|\| type == kTypeIq4Xs|type == kTypeIq4Nl|'
mutate iq_nlbytes  $PK 's|type == kTypeIq4Nl ? 18|type == kTypeIq4Nl ? 17|'
mutate mrope_sec   $PS 's|if (i < sec\[0\]) return pos3\[0\];|if (i < sec[0] + 1) return pos3[0];|'
mutate flash_long  $PK 's|n_cells > kFlashShortMaxCells|n_cells >= kFlashShortMaxCells|'
mutate gdn_gate    $PK 's|g\[i\] = -std::exp(A_log\[i\])|g[i] = std::exp(A_log[i])|'
mutate gr_rms      $PK 's|s / (float)n + eps|s + eps|'
mutate gr_gate     $PK 's|sigmoid(logits\[c\]) \* R|1.f * R|'
mutate moe_shared  $PK 's|a = shared ? shared\[d\] : 0\.f|a = 0.f|'
mutate ple_gelu    $PK 's|gelu_tanh(b\.gate\[i\])|1.f|'
mutate qsa_gate    $PK 's|attn\[i\] \*= sigmoid(gate\[i\])|attn[i] *= 1.f|'
mutate qsaix_bnd   $PK 's|pos < 0 \|\| pos >= n_cells|pos < 0|'
mutate qsa_scores  $PK 's|float m = -INFINITY|float m = 0.f|'
mutate router_mx   $PK 's|std::exp(logits\[i\] - mx)|std::exp(logits[i])|'
mutate gdn_flag    $PS 's|native_gdn_flag()\.store(on)|native_gdn_flag().store(false)|'
mutate moe_flag    $PS 's|native_moe_combine_flag()\.load()|!native_moe_combine_flag().load()|'
mutate rope_flag   $PS 's|native_rope_flag()\.store(on)|native_rope_flag().store(true)|'
[ $rc -eq 0 ] && echo "ALL UNIT TESTS PASSED" || echo "UNIT TESTS FAILED"
exit $rc
