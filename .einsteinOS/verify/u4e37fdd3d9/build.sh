#!/bin/bash
# build.sh for unit u4e37fdd3d9: SGemvQ8KActivationParity, SamplerChainOrderParity, SharedExpertMoeCombineParity, ChunkedPrefillPipeline
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
COREX=/usr/local/corex
CLANG="$COREX/bin/clang++"
[ -x "$CLANG" ] || { echo "corex clang++ missing at $CLANG"; exit 2; }
OUT="$ROOT/build"; mkdir -p "$OUT"
OBJ="$(mktemp -d)"; trap 'rm -rf "$OBJ"' EXIT
CUF="-x cuda --cuda-gpu-arch=ivcore10 --cuda-path=$COREX -std=c++17 -D__ILUVATAR__ -I$COREX/include -Iinclude -Isrc -Isrc/kernels/gpu -O2 -ffp-contract=off"
CPPF="-std=c++17 -Iinclude -Isrc -O2"
LIBS="-L$COREX/lib64 -lcudart -lpthread -lstdc++ -lm"
cu() { echo "[cuda] $1"; "$CLANG" $CUF -c "$1" -o "$2"; }
cpp() { echo "[c++]  $1"; "$CLANG" $CPPF -c "$1" -o "$2"; }
cu  src/kernels/gpu/s2_gemv_q8.cu      "$OBJ/s2_gemv_q8.o"
cu  src/kernels/gpu/shared_expert_k.cu "$OBJ/shared_expert_k.o"
cu  src/kernels/gpu/bf16_native.cu      "$OBJ/bf16_native.o"
cu  src/kernels/gpu/moe_native.cu      "$OBJ/moe_native.o"
cu  src/kernels/cuda/sampler.cu        "$OBJ/sampler.o"
cpp src/prefill/prefill.cpp            "$OBJ/prefill.o"
cu  tests/u4e37fdd3d9/test_u4e37fdd3d9.cu "$OBJ/test.o"
echo "[link] test_u4e37fdd3d9"
"$CLANG" "$OBJ/test.o" "$OBJ/s2_gemv_q8.o" "$OBJ/shared_expert_k.o" "$OBJ/bf16_native.o" "$OBJ/moe_native.o" "$OBJ/sampler.o" "$OBJ/prefill.o" $LIBS -o "$OUT/test_u4e37fdd3d9"
echo "BUILD OK"
