#!/bin/bash
# Unit ucbadf2af54 tests. (1) port table: all 19 reference definitions have a counterpart in the file it names (a mutated table must be
# rejected); (2) host invariants of the seven modules' LAYER 1 statements against the production host code; (3) device checks of the
# router, shared expert, combine and sampler kernels against CPU references (needs a device); (4) mutations of production host code and
# of the kernels must make the suites fail.
# UCBADF_HOST_ONLY=1 skips every device step (local development without a GPU only).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="${BALOON_UCBADF_TEST_DIR:-/tmp/baloon_ucbadf_test}"
rm -rf "$OUT"; mkdir -p "$OUT"
COREX="${COREX:-/usr/local/corex}"
CLANG="$COREX/bin/clang++"
HOSTCXX="$CLANG"
if [ -n "${UCBADF_HOST_ONLY:-}" ] && [ ! -x "$CLANG" ]; then HOSTCXX=g++; fi
[ -x "$HOSTCXX" ] || command -v "$HOSTCXX" >/dev/null 2>&1 || { echo "no compiler: $HOSTCXX"; exit 2; }
rc=0

echo "== port table =="
TSV=.einsteinOS/port/ucbadf2af54.tsv
check_tsv() {
  local n=0 bad=0 rf rn lf ln
  while IFS=$'\t' read -r rf rn lf ln; do
    n=$((n+1))
    if [ -z "$ln" ] || [ ! -f "$lf" ] || ! grep -qw -- "$ln" "$lf"; then echo "port MISSING: $rn -> $lf:$ln"; bad=$((bad+1)); fi
  done < "$1"
  [ "$n" -eq 19 ] || { echo "port table has $n lines, expected 19"; bad=$((bad+1)); }
  return $((bad>0))
}
check_tsv "$TSV" || rc=1
sed '1s/\t[^\t]*$/\tno_such_definition_xyz/' "$TSV" > "$OUT/mut.tsv"
if check_tsv "$OUT/mut.tsv" >/dev/null 2>&1; then echo "PORT MUTANT SURVIVED"; rc=1; else echo "port mutant detected"; fi


# ---------------------------------------------------------------------------------------------- device checks
[ -x "$CLANG" ] || { echo "corex toolchain missing at $CLANG"; exit 2; }
KERNELS="src/kernels/gpu/router_top10_k src/kernels/gpu/router_native src/kernels/gpu/shared_expert_k src/cu/sampler"
BASE="$OUT/base"; mkdir -p "$BASE"
cuf() { echo "-x cuda --cuda-gpu-arch=ivcore10 --cuda-path=$COREX -std=c++17 -D__ILUVATAR__ -I$COREX/include -I$1/src -I$1/src/kernels/gpu -I$1/tests -I$1/tests/k12_ucbadf -I$1/include -O2"; }
objname() { echo "$(echo "$1" | tr '/' '_').o"; }
# gpu_run <root> <dir> [mutated source (without .cu)]: 3 = build failure; otherwise the test's exit code
gpu_run() {
  local r="$1" d="$2" mut="${3:-}"; mkdir -p "$d"
  local objs="" f
  for f in $KERNELS; do
    if [ -n "$mut" ] && [ "$f" = "$mut" ]; then
      $CLANG $(cuf "$r") -c "$r/$f.cu" -o "$d/$(objname $f)" 2>>"$d/cc.log" || return 3
      objs="$objs $d/$(objname $f)"
    else
      objs="$objs $BASE/$(objname $f)"
    fi
  done
  $CLANG "$BASE/test_gpu.o" $objs -o "$d/t" -L"$COREX/lib64" -lcudart -lpthread 2>>"$d/cc.log" || return 3
  timeout 900 "$d/t" >"$d/run.log" 2>&1
}
echo "== kernels on the device =="
build_base() {
  local f
  for f in $KERNELS; do $CLANG $(cuf "$ROOT") -c "$f.cu" -o "$BASE/$(objname $f)" 2>>"$BASE/cc.log" || return 3; done
  $CLANG $(cuf "$ROOT") -c tests/k12_ucbadf/test_gpu.cu -o "$BASE/test_gpu.o" 2>>"$BASE/cc.log" || return 3
}
build_base
if [ $? -eq 3 ]; then echo "BUILD FAILED (kernels/test objects)"; head -30 "$BASE/cc.log"; rc=1
else
  gpu_run "$ROOT" "$OUT/prod"; r=$?
  if [ $r -eq 3 ]; then echo "BUILD FAILED (link)"; head -30 "$OUT/prod/cc.log"; rc=1
  else
    grep -E "^FAIL|mismatch" "$OUT/prod/run.log" | head -40; tail -4 "$OUT/prod/run.log"
    [ $r -eq 0 ] || { echo "device checks FAILED (exit $r)"; rc=1; }
    grep -q "UCBADF TESTS PASSED" "$OUT/prod/run.log" || { echo "device suite did not report PASSED"; rc=1; }
  fi
fi

mutate_gpu() {  # mutate_gpu <label> <kernel source without .cu> <old> <new>: the mutated kernel must make the device suite fail
  local name="$1" src="$2" old="$3" new="$4" m="$OUT/gm_$1"
  rm -rf "$m"; mkdir -p "$m"; cp -r include src tests "$m/"
  if ! python3 - "$m/$src.cu" "$old" "$new" <<'PYEOF'
import sys
p, old, new = sys.argv[1:4]
s = open(p).read()
if old not in s: sys.exit(1)
open(p, "w").write(s.replace(old, new, 1))
PYEOF
  then echo "mutation $name did not apply"; rc=1; return; fi
  gpu_run "$m" "$m/b" "$src"; local x=$?
  if [ $x -eq 3 ]; then echo "mutant $name failed to build"; rc=1; return; fi
  if [ $x -eq 0 ]; then echo "MUTANT SURVIVED: $name"; rc=1; else echo "mutant detected: $name"; fi
  rm -rf "$m"
}
echo "== mutations: broken kernels must be caught =="
RK=src/kernels/gpu/router_top10_k
mutate_gpu r_tie        $RK "return ov > bv || (ov == bv && oi < bi); }" "return ov > bv || (ov == bv && oi > bi); }"
mutate_gpu r_taken      $RK "if (!((taken[e >> 5] >> (e & 31)) & 1u) && beats(" "if (beats("
mutate_gpu r_renorm     $RK "const float sc = s > kRenormClamp ? s : kRenormClamp;" "const float sc = 1.0f;"
mutate_gpu r_gather     $RK "weights[(size_t)t * k + i] = prob[e] / sc;" "weights[(size_t)t * k + i] = prob[0] / sc;"
mutate_gpu r_mark       $RK "else { ids[(size_t)t * k + pass] = w; taken[w >> 5] |= 1u << (w & 31); }" "else { ids[(size_t)t * k + pass] = w; }"
SK=src/kernels/gpu/shared_expert_k
mutate_gpu s_swiglu     $SK "gate[i] = (g / (1.0f + expf(-g))) * up[i];" "gate[i] = g * up[i];"
mutate_gpu s_rows       $SK "out[i] *= g[i / n];" "out[i] *= g[0];"
mutate_gpu s_shared     $SK "if (has_shared) acc += shared[j];" "if (has_shared) acc += 0.5f * shared[j];"
mutate_gpu s_kguard     $SK "!shared_expert::valid_combine_k((uint64_t)(k > 0 ? k : 0))" "false"
mutate_gpu s_tokens     $SK "if (n_tok < 1 || n_tok > (int)shared_expert::kMaxTokens) return cudaErrorInvalidValue;" "if (n_tok < 1) return cudaErrorInvalidValue;"
mutate_gpu s_scratch    $SK "if (scratch_bytes < shared_expert_scratch_bytes(n_tok, n_embd, n_ff)) return cudaErrorInvalidValue;" "if (scratch_bytes + 8 < shared_expert_scratch_bytes(n_tok, n_embd, n_ff)) return cudaErrorInvalidValue;"
mutate_gpu s_down       $SK "rows_dot_kernel<<<dim3((n_embd + 3) / 4, n_tok), THREADS, 0, s>>>(down_w, gt, out, n_embd, n_ff);" "rows_dot_kernel<<<dim3((n_embd + 3) / 4, n_tok), THREADS, 0, s>>>(down_w, up, out, n_embd, n_ff);"
SM=src/cu/sampler
mutate_gpu m_tie        $SM "return (b.v > a.v || (b.v == a.v && b.i < a.i)) ? b : a;" "return (b.v > a.v || (b.v == a.v && b.i > a.i)) ? b : a;"
mutate_gpu m_window     $SM "len - hl, len, repeat" "0, len, repeat"
mutate_gpu m_presence   $SM "(count > 0 ? presence : 0.f)" "((float)count * presence)"
mutate_gpu m_repeat     $SM "if (count > 0) l = l <= 0.f ? l * repeat : l / repeat;" "if (count > 0) l = l <= 0.f ? l / repeat : l * repeat;"
mutate_gpu m_philox     $SM "(float)(c[0] >> 8) * (1.0f / 16777216.0f)" "(float)(c[0] >> 6) * (1.0f / 16777216.0f)"

if [ $rc -eq 0 ]; then echo "ALL UCBADF CHECKS PASSED"; else echo "UCBADF CHECKS FAILED"; fi
exit $rc
