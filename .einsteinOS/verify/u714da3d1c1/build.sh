#!/bin/bash
# Unit u714da3d1c1 (NativeGgufExpert, Q2Avx2Fallback, GatedDeltaNetKernels, RouterTopK, DequantS2Parity,
# ElementwiseGlueParity, GdnParityChecks).
#  (1) every .cu this unit writes, compiled with the corex CUDA toolchain:
#        src/kernels/cuda/gdn.cu (+ gdn_impl.cuh), src/kernels/gpu/router_top10_k.cu,
#        tests/u714/u714_gpu_parity.cu, tests/u3c54_gpu/test_u3c54_gpu.cu (its out-norm expectation changed);
#      plus the sources the GPU test links: src/kernels/gpu/dequant_q2.cu, src/kernels/cuda/dequant_s2.cu
#      (src/kernels/cuda/elementwise.cu is header-style and is included by the test);
#  (2) the CPU test with the AVX2 fallback built with $EINSTEINOS_ISA_FLAGS (-mavx2 -mf16c -mfma).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
COREX=/usr/local/corex
CLANG="$COREX/bin/clang++"
[ -x "$CLANG" ] || { echo "corex toolchain missing at $CLANG"; exit 2; }
ISA="${EINSTEINOS_ISA_FLAGS:--mavx2 -mf16c -mfma}"
OUT="$ROOT/build"; mkdir -p "$OUT"
OBJ="$(mktemp -d)"; trap 'rm -rf "$OBJ"' EXIT
CUF="-x cuda --cuda-gpu-arch=ivcore10 --cuda-path=$COREX -std=c++17 -D__ILUVATAR__ -I$COREX/include -Iinclude -Isrc -Isrc/kernels/gpu -Itests -O2 -ffp-contract=off"
LIBS="-L$COREX/lib64 -lcudart -lpthread -lstdc++ -lm"
cu() { echo "[cuda] $1"; "$CLANG" $CUF -c "$1" -o "$2"; }

echo "== CUDA sources written by this unit =="
cu src/kernels/cuda/gdn.cu                 "$OBJ/gdn.o"
cu src/kernels/gpu/router_top10_k.cu       "$OBJ/router_top10_k.o"
cu tests/u714/u714_gpu_parity.cu           "$OBJ/u714_gpu_parity.o"
cu tests/u3c54_gpu/test_u3c54_gpu.cu       "$OBJ/test_u3c54_gpu.o"
# elementwise.cu is also included by the parity test (its launchers are inline); compiled here on its own as well
cu src/kernels/cuda/elementwise.cu         "$OBJ/elementwise.o"
echo "== CUDA sources the parity test links =="
cu src/kernels/gpu/dequant_q2.cu           "$OBJ/dequant_q2.o"
cu src/kernels/cuda/dequant_s2.cu          "$OBJ/dequant_s2.o"
echo "[link] $OUT/u714_gpu_parity"
"$CLANG" "$OBJ/u714_gpu_parity.o" "$OBJ/gdn.o" "$OBJ/router_top10_k.o" "$OBJ/dequant_q2.o" "$OBJ/dequant_s2.o" \
  -o "$OUT/u714_gpu_parity" $LIBS

echo "== CPU: AVX2 fallback ($ISA) and the native expert path =="
HF="-std=c++17 -O2 -ffp-contract=off -pthread -Iinclude -Isrc"
ISA512="-mavx512bw -mavx512dq -mavx512f -mavx512vbmi -mavx512vl -mavx512vnni $ISA"
hc() { echo "[host] $1 ($2)"; "$CLANG" $HF $2 -c "$1" -o "$3"; }
hc src/kernels/cpu/q2_avx2.cpp       "$ISA"    "$OBJ/q2_avx2.o"
hc tests/u714/u714_cpu_test.cpp      "$ISA"    "$OBJ/u714_cpu_test.o"
# the AVX-512 i-quant kernels are only entered after a runtime AVX-512 check (native_use_iq512 / cpu_features)
hc src/kernels/cpu/native_expert.cpp "$ISA512" "$OBJ/native_expert.o"
hc src/kernels/cpu/expert_layout.cpp "$ISA512" "$OBJ/expert_layout.o"
hc src/kernels/cpu/iq_avx512.cpp     "$ISA512" "$OBJ/iq_avx512.o"
hc src/cpu/expert_q2.cpp             "$ISA512" "$OBJ/expert_q2.o"
hc src/cpu/q2_avx2_rows.cpp          "$ISA512" "$OBJ/q2_avx2_rows.o"
echo "[link] $OUT/u714_cpu_test"
"$CLANG" "$OBJ/u714_cpu_test.o" "$OBJ/q2_avx2.o" "$OBJ/native_expert.o" "$OBJ/expert_layout.o" "$OBJ/iq_avx512.o" \
  "$OBJ/expert_q2.o" "$OBJ/q2_avx2_rows.o" -o "$OUT/u714_cpu_test" -pthread -lstdc++ -lm
echo "build ok"
