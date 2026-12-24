#!/bin/bash
# Unit u0f4c0b89be (SFamilyGemv, SamplerChain, FusedGatedResidual, GatedResidualRead, VerifyWindowKernels).
# Compiles each CUDA source of the unit with the corex toolchain, then links the unit's GPU test tests/u0f4c.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="${BALOON_BUILD_DIR:-/tmp/baloon_unit_u0f4c_build}"
rm -rf "$OUT"; mkdir -p "$OUT"
COREX=/usr/local/corex
CLANG="$COREX/bin/clang++"
[ -x "$CLANG" ] || { echo "corex toolchain missing at $CLANG"; exit 2; }
CUF="-x cuda --cuda-gpu-arch=ivcore10 --cuda-path=$COREX -std=c++17 -D__ILUVATAR__ -I$COREX/include -Iinclude -Isrc -Isrc/cu -Isrc/kernels/gpu -O2 -ffp-contract=off"
SRCS=(
  src/kernels/cuda/fused_gr.cu
  src/kernels/cuda/gr.cu
  src/kernels/cuda/s_gemv.cu
  src/kernels/cuda/sampler.cu
  src/kernels/gpu/verify_window_kernels.cu
)
OBJS=()
for f in "${SRCS[@]}"; do
  o="$OUT/$(echo "$f" | sed 's#/#__#g').o"
  echo "[cuda] $f"
  "$CLANG" $CUF -c "$f" -o "$o"
  OBJS+=("$o")
done
echo "[cuda] tests/u0f4c/test_u0f4c.cu"
"$CLANG" $CUF -c tests/u0f4c/test_u0f4c.cu -o "$OUT/test_u0f4c.o"
"$CLANG" "$OUT/test_u0f4c.o" "${OBJS[@]}" -o "$OUT/test_u0f4c" -L$COREX/lib64 -lcudart -lpthread -Wl,-rpath,$COREX/lib64
echo "build ok: $OUT/test_u0f4c"
