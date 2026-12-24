#!/bin/bash
# Unit u24612d87cf (ModelLayoutGeometry, PinnedExpertArena, DenseWeightTable, CpuQ2ExpertKernel, F16BitConversion,
# ElementwiseKernels): build the host layout/weights/f16/CPU-expert tests with the AVX-512 ISA flags, and the CUDA
# sources of this unit's reference list (pinned arena, elementwise, kv_q8, activation quantizer, PLE block) with corex.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="${BALOON_BUILD_DIR:-/tmp/baloon_unit_u2461_build}"
rm -rf "$OUT"; mkdir -p "$OUT"
COREX=/usr/local/corex
CLANG="$COREX/bin/clang++"
[ -x "$CLANG" ] || { echo "corex clang++ not found at $CLANG"; exit 2; }
HOSTCXX="$CLANG"
ISA="${EINSTEINOS_ISA_FLAGS:--mavx512bw -mavx512dq -mavx512f -mavx512vbmi -mavx512vl -mavx512vnni -mf16c -mfma}"
HF="-std=c++17 -O2 -Wall -Wextra -ffp-contract=off -pthread -Iinclude"
CUFLAGS="-x cuda --cuda-gpu-arch=ivcore10 --cuda-path=$COREX -std=c++17 -D__ILUVATAR__ -I$COREX/include -Iinclude -Isrc -Isrc/cu -O2"
LIBS="-L$COREX/lib64 -lcudart -lpthread"
cu()  { echo "[cuda] $1"; "$CLANG" $CUFLAGS ${3:-} -c "$1" -o "$2"; }
lnk() { local o="$1"; shift; echo "[link] $o"; "$CLANG" "$@" -o "$o" $LIBS; }

# ---- host: layout geometry + dense weight table (ModelLayoutGeometry, DenseWeightTable) -------------------------
echo "[build] weights theory test";  $HOSTCXX $HF tests/u2461/test_weights.cpp src/core/weights.cpp -o "$OUT/test_weights"
echo "[build] unit18 suite";         $HOSTCXX $HF -Itests/unit18 tests/unit18/test_main.cpp tests/unit18/test_cache_source.cpp tests/unit18/test_layer.cpp tests/unit18/test_session_mtp.cpp tests/unit18/test_weights_prefill_serve.cpp tests/unit18/core_all.cpp -o "$OUT/test_unit18"
echo "[build] k18 core";          $HOSTCXX $HF tests/k18_core/test_core.cpp src/core/layer.cpp src/core/session.cpp src/core/weights.cpp -o "$OUT/test_k18_core"
echo "[build] k70 core surface";  $HOSTCXX $HF tests/k70_core_surface/test_core_surface.cpp src/core/layer.cpp src/core/session.cpp src/core/weights.cpp -o "$OUT/test_k70_core_surface"
echo "[build] layout theory test";   $HOSTCXX $HF tests/u2461/test_layout.cpp src/core/layout.cpp -o "$OUT/test_layout"
echo "[build] layout test vs rt copy"; $HOSTCXX $HF tests/u2461/test_layout.cpp src/rt/layout_check.cpp -o "$OUT/test_layout_rt"
# ---- host: f16/bf16 bit conversion (F16BitConversion) -----------------------------------------------------------
echo "[build] f16 bits";          $HOSTCXX $HF $ISA tests/unit_f16bits/test_f16_bits.cpp -o "$OUT/test_f16_bits"
# ---- host: CPU Q2/S2 expert kernels with the AVX-512 ISA (CpuQ2ExpertKernel) -------------------------------------
echo "[build] cpu expert theory";   $HOSTCXX $HF $ISA tests/u2461/test_cpu_expert.cpp src/cpu/expert_q2.cpp src/cpu/iq_rows_avx512.cpp src/cpu/expert_pool.cpp -o "$OUT/test_cpu_expert"
echo "[build] k14 cpu kernels";   $HOSTCXX $HF $ISA tests/k14cpu_kernels/test_cpu_kernels.cpp src/cpu/expert_q2.cpp src/cpu/iq_rows_avx512.cpp src/cpu/expert_pool.cpp -o "$OUT/test_k14_cpu"

# ---- CUDA: pinned expert arena + the load driver (PinnedExpertArena) ---------------------------------------------
cu src/core/pinned.cu "$OUT/pinned.o"
echo "[object] src/core/load_main.cpp"; "$CLANG" $CUFLAGS -c src/core/load_main.cpp -o "$OUT/load_main.o"
lnk "$OUT/load_main" "$OUT/load_main.o" "$OUT/pinned.o"
cu tests/u2461/test_pinned_arena.cu "$OUT/t_pinned.o"
lnk "$OUT/test_pinned_arena" "$OUT/t_pinned.o" "$OUT/pinned.o"
cu tests/k42_ud77/test_pinned_gpu.cu "$OUT/t_k42_pinned.o"
lnk "$OUT/test_k42_pinned" "$OUT/t_k42_pinned.o"   # k42 #includes core/pinned.cu itself (one translation unit)
# ---- CUDA: elementwise kernels (ElementwiseKernels) --------------------------------------------------------------
cu src/kernels/cuda/elementwise.cu "$OUT/elementwise.o"
cu src/kernels/gpu/ew_ops.cu "$OUT/ew_ops.o"
cu src/kernels/gpu/gemv_bf16.cu "$OUT/gemv_bf16.o"
cu src/kernels/gpu/rope_native.cu "$OUT/rope_native.o"
cu tests/k73_p7a6/test_p7a6.cu "$OUT/t_p7a6.o"
lnk "$OUT/test_p7a6" "$OUT/t_p7a6.o" "$OUT/gemv_bf16.o" "$OUT/ew_ops.o" "$OUT/rope_native.o"
# ---- CUDA: Q8 KV cache, activation quantizer, f16 device conversions ---------------------------------------------
cu src/kernels/cuda/kv_q8.cu "$OUT/kv_q8_ref.o"
cu src/kernels/cuda/quantize_act.cu "$OUT/quantize_act_ref.o"
cu src/ilu_kv_q8.cu "$OUT/ilu_kv_q8.o"
cu src/ilu_quantize_act.cu "$OUT/ilu_quantize_act.o"
cu src/ilu_qsa_step.cu "$OUT/ilu_qsa_step.o"
cu tests/k40_u649/test_quant_invariants_gpu.cu "$OUT/t_quant.o"
lnk "$OUT/test_quant_gpu" "$OUT/t_quant.o" "$OUT/ilu_kv_q8.o" "$OUT/ilu_quantize_act.o"
cu tests/gpu_unit_f16bits/test_unit7_gpu.cu "$OUT/t_f16_gpu.o"
lnk "$OUT/test_f16_gpu" "$OUT/t_f16_gpu.o" "$OUT/ilu_kv_q8.o" "$OUT/ilu_qsa_step.o" "$OUT/ilu_quantize_act.o"
# ---- CUDA: the PLE block, now a library implementation (src/kernels/cuda/ple.cu; src/cu/ple_block.cu builds it) ---
cu src/kernels/cuda/ple.cu "$OUT/ple.o"
cu src/cu/ple_block.cu "$OUT/ple_block_alias.o"
cu src/kernels/cuda/native_mmvq.cu "$OUT/native_mmvq.o"
cu tests/u7fb/test_ple_block.cu "$OUT/t_ple.o" -Itests/u7fb
lnk "$OUT/test_ple_block" "$OUT/t_ple.o" "$OUT/ple.o" "$OUT/native_mmvq.o"
# ---- CUDA: the other tests that use the renamed pinned-arena API (LoadStats / StreamStats / layer_checksums) -------
cu tests/k36_expert_cache/test_expert_cache.cu "$OUT/t_k36.o"
cu src/core/expert_cache.cpp "$OUT/expert_cache_k36.o"
cu src/core/expert_source.cpp "$OUT/expert_source_k36.o"
for f in expert_q2 expert_pool iq_rows_avx512; do echo "[object] src/cpu/$f.cpp"; $HOSTCXX $HF $ISA -c "src/cpu/$f.cpp" -o "$OUT/cpu_$f.o"; done
lnk "$OUT/test_k36_expert_cache" "$OUT/t_k36.o" "$OUT/pinned.o" "$OUT/expert_cache_k36.o" "$OUT/expert_source_k36.o" "$OUT/cpu_expert_q2.o" "$OUT/cpu_expert_pool.o" "$OUT/cpu_iq_rows_avx512.o"
U1AF_OBJS=""
for f in src/core/graph.cpp src/core/layer.cpp src/core/session.cpp src/core/weights.cpp src/prefill/kernels.cu src/platform/direct_file.cpp src/core/verify.cpp; do
  o="$OUT/u1af_$(echo "$f" | tr '/' '_').o"; cu "$f" "$o" -ffp-contract=off; U1AF_OBJS="$U1AF_OBJS $o"
done
cu tests/u1af/test_u1af.cu "$OUT/t_u1af.o" -ffp-contract=off
echo "[link] $OUT/test_u1af"; "$CLANG" "$OUT/t_u1af.o" $U1AF_OBJS "$OUT/pinned.o" -o "$OUT/test_u1af" -rdynamic $LIBS
echo "BUILD OK"
