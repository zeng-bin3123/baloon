#!/bin/bash
# Unit u7663fc74b8: RouterTopKSelection, NativeRouterWarpTopK, ExpertPoolScheduling,
# ExpertPoolDispatch, ExpertHitCombine, S2GroupedExpert, SharedExpertGate, NativeMoeCombine.
# Compiles CUDA sources (router, MoE combine, grouped expert, shared expert, native GDN),
# links the GPU smoke test, checks the 8 Lean modules.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="${BALOON_BUILD_DIR:-/tmp/baloon_unit_u7663_build}"
rm -rf "$OUT"; mkdir -p "$OUT"
COREX=/usr/local/corex
CLANG="$COREX/bin/clang++"
[ -x "$CLANG" ] || { echo "corex clang++ not found at $CLANG"; exit 2; }
CUF="-x cuda --cuda-gpu-arch=ivcore10 --cuda-path=$COREX -std=c++17 -D__ILUVATAR__ -I$COREX/include -Iinclude -Isrc -Isrc/kernels/gpu -Itests -O2 -ffp-contract=off"
LDF="-L$COREX/lib64 -L$COREX/lib -lcudart -lpthread -lstdc++ -lm"
obj() { echo "$OUT/$(echo "$1" | sed 's#/#__#g').o"; }

echo "== lean modules =="
for m in RouterTopKSelection NativeRouterWarpTopK ExpertPoolScheduling ExpertPoolDispatch \
         ExpertHitCombine S2GroupedExpert SharedExpertGate NativeMoeCombine; do
  f="lean/u7663/$m.lean"
  [ -s "$f" ] || { echo "missing $f"; exit 1; }
  if grep -qwE 'sorry|native_decide|admit' "$f"; then echo "unproved step in $f"; exit 1; fi
done

echo "== CUDA sources =="
CUDA_SOURCES=(
  src/kernels/cuda/s2_expert_grouped.cu
  src/kernels/cuda/ilu_native_gdn.cu
  src/kernels/cuda/ilu_native_gdn_pre.cu
  src/kernels/gpu/router_native.cu
  src/kernels/gpu/router_top10_k.cu
  src/kernels/gpu/moe_native.cu
  src/kernels/gpu/shared_expert_k.cu
  src/kernels/gpu/shared_expert_batch.cu
)
for f in "${CUDA_SOURCES[@]}"; do
  [ -f "$f" ] || { echo "missing: $f"; exit 1; }
  echo "[cuda] $f"
  "$CLANG" $CUF -c "$f" -o "$(obj "$f")"
done

echo "== test =="
TSRC=tests/k10_u7663/test_u7663.cu
[ -f "$TSRC" ] || { echo "missing: $TSRC"; exit 1; }
echo "[cuda] $TSRC"
"$CLANG" $CUF -c "$TSRC" -o "$(obj "$TSRC")"
echo "[link] $OUT/test_u7663"
"$CLANG" "$(obj "$TSRC")" \
  "$(obj src/kernels/gpu/router_top10_k.cu)" \
  "$(obj src/kernels/gpu/router_native.cu)" \
  "$(obj src/kernels/gpu/moe_native.cu)" \
  "$(obj src/kernels/cuda/s2_expert_grouped.cu)" \
  "$(obj src/kernels/cuda/ilu_native_gdn.cu)" \
  "$(obj src/kernels/gpu/shared_expert_k.cu)" \
  -o "$OUT/test_u7663" -rdynamic $LDF

echo "== host =="
HOSTCXX=""
for c in g++ clang++ c++ "$CLANG"; do if command -v "$c" >/dev/null 2>&1 || [ -x "$c" ]; then HOSTCXX="$c"; break; fi; done
HF="-std=c++17 -O2 -ffp-contract=off -pthread -Iinclude"
# compile pool.cpp and expert_source.cpp as host objects (syntax check)
for f in src/kernels/cpu/pool.cpp src/core/expert_source.cpp; do
  echo "[object] $f"
  $HOSTCXX $HF -fsyntax-only "$f"
done
# compile headers
for h in include/baloon/core_expert_source.hpp include/baloon/kern_cpu_pool.hpp \
         include/baloon/router_top_k_selection.hpp include/baloon/s2_expert_grouped_blob.hpp; do
  printf '#include "%s"\nint main(){return 0;}\n' "baloon/$(basename "$h")" > "$OUT/hdr_check.cpp"
  echo "[header] $h"
  $HOSTCXX $HF -fsyntax-only "$OUT/hdr_check.cpp"
done

echo "build: ok"
