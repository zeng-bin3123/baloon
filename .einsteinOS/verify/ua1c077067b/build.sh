#!/bin/bash
# Unit ua1c077067b (PagedKvLayout, QsaStepState, TopkThresholdSelect, BlockWeightedSelect, IndexerPooling, QsaIndexCellMap,
# ChunkedAttnMerge, NativeFlashAttnContract, NativeQsaBufferContracts).
# 1. compiles every CUDA source of the unit with the corex toolchain (ivcore10),
# 2. links the device tests that check those kernels against CPU references,
# 3. builds the host tests of the QSA step / select / cache and of core layer / mtp / verify,
# 4. checks the port table (250 rows, every name defined in the file it names) and the 9 Lean modules (no sorry).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="${BALOON_BUILD_DIR:-/tmp/baloon_unit_ua1c_build}"
rm -rf "$OUT"; mkdir -p "$OUT"
COREX=/usr/local/corex
CLANG="$COREX/bin/clang++"
[ -x "$CLANG" ] || { echo "corex clang++ not found at $CLANG"; exit 2; }
CUF="-x cuda --cuda-gpu-arch=ivcore10 --cuda-path=$COREX -std=c++17 -D__ILUVATAR__ -I$COREX/include -Iinclude -Isrc -Isrc/kernels/gpu -Itests -O2 -ffp-contract=off"
LDF="-L$COREX/lib64 -L$COREX/lib -lcudart -lpthread -lstdc++ -lm"
obj() { echo "$OUT/$(echo "$1" | sed 's#/#__#g').o"; }

echo "== port table =="
TSV=.einsteinOS/port/ua1c077067b.tsv
n=0; bad=0
while IFS=$'\t' read -r rf rn mf mn; do
  [ -n "$rf" ] || continue
  n=$((n+1))
  if [ ! -f "$mf" ] || ! grep -qw -- "$mn" "$mf"; then echo "port: $rn ($rf) -> $mn not defined in $mf"; bad=1; fi
done < "$TSV"
[ "$n" -eq 250 ] || { echo "port table has $n rows, expected 250"; bad=1; }
[ "$bad" -eq 0 ] || exit 1
echo "port rows: $n"

echo "== lean modules =="
for m in PagedKvLayout QsaStepState TopkThresholdSelect BlockWeightedSelect IndexerPooling QsaIndexCellMap ChunkedAttnMerge \
         NativeFlashAttnContract NativeQsaBufferContracts; do
  f="lean/ua1c/$m.lean"
  [ -s "$f" ] || { echo "missing $f"; exit 1; }
  if grep -qwE 'sorry|native_decide|admit' "$f"; then echo "unproved step in $f"; exit 1; fi
done

echo "== CUDA sources =="
CUDA_SOURCES=(
  src/kernels/cuda/kv_q8.cu
  src/native_flash_attn.cu
  src/kernels/gpu/flash_short.cu
  src/kernels/gpu/qsa_native.cu
  src/kernels/gpu/qsa_indexer_native.cu
  src/kernels/gpu/qsa_score_native.cu
  src/kernels/gpu/qsa_select_native.cu
  src/kernels/cuda/qsa_decode_attn.cu
  src/ilu_qsa_step.cu
  src/ilu_qsa_geometry.cu
  src/ilu_qsa_score.cu
  src/kernels/cuda/ucc7_geometry.cu
  src/verify_kernels.cu
)
for f in "${CUDA_SOURCES[@]}"; do
  [ -f "$f" ] || { echo "missing: $f"; exit 1; }
  echo "[cuda] $f"
  "$CLANG" $CUF -c "$f" -o "$(obj "$f")"
done

TESTS=(
  tests/kucc7_u4/test_ucc7.cu
  tests/gpu_unit_verify_attn/test_verify_attn_gpu.cu
  tests/gpu_unit_qsa_cache_step/test_qsa_cache_step_gpu.cu
  tests/ua1c_native_qsa/test_native_qsa_gpu.cu
)
for f in "${TESTS[@]}"; do echo "[cuda] $f"; "$CLANG" $CUF -c "$f" -o "$(obj "$f")"; done

link() { local out="$1"; shift; echo "[link] $out"; "$CLANG" "$@" -o "$out" -rdynamic $LDF; }
# flash decode (attend + host-validated short step), indexer append, score, block select, qsa step kernels
link "$OUT/test_ucc7" "$(obj tests/kucc7_u4/test_ucc7.cu)" \
  "$(obj src/native_flash_attn.cu)" "$(obj src/kernels/gpu/flash_short.cu)" "$(obj src/kernels/gpu/qsa_indexer_native.cu)" \
  "$(obj src/kernels/gpu/qsa_score_native.cu)" "$(obj src/kernels/gpu/qsa_select_native.cu)" "$(obj src/ilu_qsa_step.cu)" \
  "$(obj src/kernels/cuda/ucc7_geometry.cu)"
# chunked split-K decode attention (attn_chunk_kernel + attn_merge_kernel) against the CPU reference
link "$OUT/test_verify_attn_gpu" "$(obj tests/gpu_unit_verify_attn/test_verify_attn_gpu.cu)" \
  "$(obj src/verify_kernels.cu)" "$(obj src/kernels/cuda/qsa_decode_attn.cu)" "$(obj src/native_flash_attn.cu)"
# paged KV append/gather, indexer key append + pooling, index, top-k, attend
link "$OUT/test_qsa_cache_step_gpu" "$(obj tests/gpu_unit_qsa_cache_step/test_qsa_cache_step_gpu.cu)" \
  "$(obj src/ilu_qsa_geometry.cu)" "$(obj src/ilu_qsa_step.cu)" "$(obj src/ilu_qsa_score.cu)"
# native gate / weighted RMS norm and the qsa_step gate kernels
link "$OUT/test_native_qsa_gpu" "$(obj tests/ua1c_native_qsa/test_native_qsa_gpu.cu)" \
  "$(obj src/kernels/gpu/qsa_native.cu)" "$(obj src/ilu_qsa_step.cu)" "$(obj src/ilu_qsa_geometry.cu)" "$(obj src/ilu_qsa_score.cu)"

echo "== host =="
HOSTCXX=""
for c in g++ clang++ c++ "$CLANG"; do if command -v "$c" >/dev/null 2>&1 || [ -x "$c" ]; then HOSTCXX="$c"; break; fi; done
HF="-std=c++17 -O2 -ffp-contract=off -pthread -Iinclude"
for f in src/core/layer.cpp src/core/mtp.cpp src/core/verify.cpp; do
  echo "[object] $f"; $HOSTCXX $HF -c "$f" -o "$(obj "$f")"
done
for d in unit18 unit7 unit_qsa_cache_step; do
  echo "[build] $OUT/t_$d"; $HOSTCXX $HF -Itests/$d tests/$d/*.cpp -o "$OUT/t_$d"
done
echo "build: ok"

