#!/bin/bash
# Unit padfc8bbf73: port check (35 rows of .einsteinOS/port/padfc8bbf73.tsv) + invariants of the CPU expert kernels
# (feature gate, oracle switch, Q8_1 activation quantization, GGUF Q2_0 row dots, blob-layout expert VNNI vs scalar),
# then mutation self-tests proving a broken port table / broken constants are caught.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT"
OUT="${BALOON_TEST_DIR:-/tmp/baloon_unit_padf_test}"; rm -rf "$OUT"; mkdir -p "$OUT"
CXX=/usr/local/corex/bin/clang++; [ -x "$CXX" ] || CXX=g++
ISA="${EINSTEINOS_ISA_FLAGS:--mavx512bw -mavx512dq -mavx512f -mavx512vbmi -mavx512vl -mavx512vnni -mf16c -mfma}"
F="-std=c++17 -O2 -Wall -Wextra -ffp-contract=off -pthread -Iinclude"
rc=0
$CXX $F $ISA tests/k82_port_padfc8bbf73/test_padf.cpp src/cpu/expert_q2.cpp -o "$OUT/t" || exit 2
"$OUT/t" "$ROOT" || rc=1
mutant() {  # mutant <name> <file> <old> <new>  (copy of tree pieces, must make the test fail)
  local m="$OUT/m_$1"; rm -rf "$m"
  mkdir -p "$m/include" "$m/.einsteinOS" "$m/tests" "$m/src/cpu"
  cp -r include/baloon "$m/include/"; cp -r .einsteinOS/port "$m/.einsteinOS/"
  cp -r tests/k82_port_padfc8bbf73 "$m/tests/"; cp src/cpu/expert_q2.cpp "$m/src/cpu/"
  python3 - "$m/$2" "$3" "$4" <<'PY' || { echo "mutant $1: pattern not found"; rc=1; return; }
import sys
p, o, n = sys.argv[1:4]; s = open(p).read()
if s.count(o) < 1: sys.exit(1)
open(p, "w").write(s.replace(o, n, 1))
PY
  if $CXX ${F/-Iinclude/} -I"$m/include" $ISA "$m/tests/k82_port_padfc8bbf73/test_padf.cpp" "$m/src/cpu/expert_q2.cpp" -o "$m/t" 2>/dev/null && "$m/t" "$m" >/dev/null 2>&1; then echo "mutant $1 SURVIVED"; rc=1; else echo "mutant $1 killed"; fi
}
mutant kzmm   src/cpu/expert_q2.cpp 'constexpr uint32_t kZmm = 64;' 'constexpr uint32_t kZmm = 32;'
mutant oracle src/cpu/expert_q2.cpp 'oracle_flag{false}' 'oracle_flag{true}'
mutant tsvrow .einsteinOS/port/padfc8bbf73.tsv 'act_quant_q8_1	src/cpu/expert_q2.cpp	act_quant_q8_1' 'act_quant_q8_1	src/cpu/expert_q2.cpp	act_quant_q8_1_x'
mutant tsvfile .einsteinOS/port/padfc8bbf73.tsv 'kZmm	src/cpu/expert_q2.cpp	kZmm' 'kZmm	src/core/layer.cpp	kZmm'
[ $rc = 0 ] && echo "TEST OK" || { echo "TEST FAILED"; exit 1; }
