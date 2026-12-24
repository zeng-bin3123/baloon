#!/bin/bash
# Unit u2120530232 (Q2ExpertCpuKernel, ExpertLayoutTable, ExpertMultiTokenTest, IQuantAvx512Rows, CpuExpertPool,
# ExpertPoolTest, ExpertParityTest): build the CPU expert path and its tests with the AVX-512 ISA flags.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="${BALOON_BUILD_DIR:-/tmp/baloon_unit_u2120_build}"
rm -rf "$OUT"; mkdir -p "$OUT"
COREX=/usr/local/corex
CLANG="$COREX/bin/clang++"
HOSTCXX=""
for c in "$CLANG" clang++ g++ c++; do
  if [ -x "$c" ] || command -v "$c" >/dev/null 2>&1; then HOSTCXX="$c"; break; fi
done
[ -n "$HOSTCXX" ] || { echo "no C++ compiler found"; exit 2; }
echo "host compiler: $HOSTCXX"
ISA="${EINSTEINOS_ISA_FLAGS:--mavx512bw -mavx512dq -mavx512f -mavx512vbmi -mavx512vl -mavx512vnni -mf16c -mfma}"
HF="-std=c++17 -O2 -Wall -Wextra -ffp-contract=off -pthread -Iinclude"
T=tests/u2120530232

# ---- headers touched by this unit compile on their own ----------------------------------------------------------
for h in cpu_expert_layout cpu_native_expert kern_cpu_pool spec_controller; do
  echo "[header] include/baloon/$h.hpp"
  printf '#include "baloon/%s.hpp"\nint main(){return 0;}\n' "$h" > "$OUT/hdr.cpp"
  $HOSTCXX $HF $ISA -fsyntax-only "$OUT/hdr.cpp"
done

# ---- library objects (reference layout) --------------------------------------------------------------------------
obj() { echo "[object] $1"; $HOSTCXX $HF $ISA -c "$1" -o "$OUT/$(echo "$1" | sed 's#/#__#g').o"; }
obj src/cpu/expert_q2.cpp
obj src/kernels/cpu/q2_avx2.cpp
obj src/kernels/cpu/iq_avx512.cpp
obj src/kernels/cpu/pool.cpp
obj src/kernels/cpu/expert_layout.cpp
obj src/kernels/cpu/native_expert.cpp
obj src/spec/controller.cpp
obj src/cpu/expert_table.cpp
obj src/core/expert_cache.cpp
O="$OUT/src__cpu__expert_q2.cpp.o $OUT/src__kernels__cpu__iq_avx512.cpp.o $OUT/src__kernels__cpu__pool.cpp.o"

# ---- this unit's tests --------------------------------------------------------------------------------------------
echo "[build] test_unit";        $HOSTCXX $HF $ISA $T/test_unit.cpp $O "$OUT/src__kernels__cpu__expert_layout.cpp.o" "$OUT/src__kernels__cpu__q2_avx2.cpp.o" -o "$OUT/test_unit"
echo "[build] expert_multi_test"; $HOSTCXX $HF $ISA $T/expert_multi_test.cpp "$OUT/src__cpu__expert_q2.cpp.o" -o "$OUT/expert_multi_test"
echo "[build] pool_test";        $HOSTCXX $HF $ISA $T/pool_test.cpp $O -o "$OUT/pool_test"
echo "[build] expert_parity";    $HOSTCXX $HF $ISA $T/expert_parity.cpp "$OUT/src__cpu__expert_q2.cpp.o" -o "$OUT/expert_parity"
echo "[build] make_pack";        $HOSTCXX $HF $T/make_pack.cpp -o "$OUT/make_pack"

# ---- earlier units' pool / controller regressions against the changed sources ------------------------------------
echo "[build] k14 cpu kernels";  $HOSTCXX $HF $ISA tests/k14cpu_kernels/test_cpu_kernels.cpp src/cpu/expert_q2.cpp src/cpu/iq_rows_avx512.cpp src/cpu/expert_pool.cpp -o "$OUT/test_k14_cpu"
echo "[build] k43 pool/cache";   $HOSTCXX $HF $ISA tests/k43_u1de/test_u1de.cpp "$OUT/src__core__expert_cache.cpp.o" $O "$OUT/src__cpu__expert_table.cpp.o" -o "$OUT/test_k43"
echo "[build] unit9 controller"; $HOSTCXX $HF -Itests/unit9 tests/unit9/*.cpp src/spec/controller.cpp -o "$OUT/test_unit9"

# ---- the CUDA sources of this unit's reference list --------------------------------------------------------------
if [ -x "$CLANG" ]; then
  CUFLAGS="-x cuda --cuda-gpu-arch=ivcore10 --cuda-path=$COREX -std=c++17 -D__ILUVATAR__ -I$COREX/include -Isrc -Isrc/cu -Iinclude -O2"
  for f in src/cu/quantize_act.cu src/cu/s2_expert_grouped.cu; do
    [ -f "$f" ] || continue
    echo "[cuda] $f"; "$CLANG" $CUFLAGS -c "$f" -o "$OUT/$(echo "$f" | sed 's#/#__#g').o"
  done
else
  echo "corex toolchain not at $CLANG: CUDA sources not compiled on this machine"
fi
echo "BUILD OK"
