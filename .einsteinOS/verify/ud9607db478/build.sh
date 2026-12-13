#!/bin/bash
# Unit ud9607db478 (NativePlePostops, PleBlockKernels, QsaStepGeometry, QsaTopkOrderKey) builds:
#   all headers standalone, all library sources, all host tests, all CUDA sources, the GPU test binary.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="${BALOON_BUILD_DIR:-/tmp/baloon_unit_ud9607_build}"
mkdir -p "$OUT"
COREX=/usr/local/corex
CLANG="$COREX/bin/clang++"
HOSTCXX=""
for c in "$CLANG" g++ clang++ c++; do
  if [ -x "$c" ] || command -v "$c" >/dev/null 2>&1; then HOSTCXX="$c"; break; fi
done
[ -n "$HOSTCXX" ] || { echo "no C++ compiler found"; exit 2; }
echo "host compiler: $HOSTCXX"
HFLAGS="-std=c++17 -O2 -Wall -Wextra -ffp-contract=off -pthread -Iinclude -isystem $COREX/include"

# Header standalone checks
for h in include/baloon/*.hpp; do
  echo "[header] $h"
  printf '#include "%s"\nint main(){return 0;}\n' "baloon/$(basename "$h")" > "$OUT/hdr_check.cpp"
  $HOSTCXX $HFLAGS -fsyntax-only "$OUT/hdr_check.cpp"
done

# Library sources
for f in src/core/*.cpp src/prefill/*.cpp; do
  [ -f "$f" ] || continue
  echo "[object] $f"
  $HOSTCXX $HFLAGS -c "$f" -o "$OUT/$(echo "$f" | sed 's#/#__#g').o"
done

# Host tests
for d in tests/unit*/; do
  d="${d%/}"; n="$(basename "$d")"
  ls "$d"/*.cpp >/dev/null 2>&1 || continue
  echo "[build] $OUT/test_$n"
  $HOSTCXX $HFLAGS -I"$d" "$d"/*.cpp -o "$OUT/test_$n"
done

# Host builds for standalone binaries
[ -f src/artifact/dequant.cpp ] && { echo "[build] dequant CLI"; $HOSTCXX $HFLAGS src/artifact/dequant.cpp -o "$OUT/dequant"; }
[ -f src/driver/generate_cli.cpp ] && { echo "[build] generate CLI"; $HOSTCXX $HFLAGS src/driver/generate_cli.cpp -o "$OUT/generate_cli"; }
[ -f src/tools/vision_tool.cpp ] && { echo "[build] vision tool"; $HOSTCXX $HFLAGS src/tools/vision_tool.cpp -o "$OUT/vision_tool"; }
[ -f tests/pk_unit3/test_ple_reader.cpp ] && {
  echo "[build] ple reader"
  $HOSTCXX $HFLAGS -Itests/pk_unit3 tests/pk_unit3/test_ple_reader.cpp src/ngram/ple_reader.cpp -o "$OUT/test_ple_reader"
}

[ -x "$CLANG" ] || { echo "corex toolchain missing at $CLANG: cannot build the CUDA sources"; exit 2; }
CUFLAGS="-x cuda --cuda-gpu-arch=ivcore10 --cuda-path=$COREX -std=c++17 -D__ILUVATAR__ -I$COREX/include -Isrc -Itests -Itests/pk_unit3 -Iinclude -O2"

# Compile all CUDA sources
for f in src/*.cu src/prefill/*.cu src/kernels/gpu/*.cu tests/*.cu tests/gpu_unit*/*.cu tests/pk_unit3/*.cu; do
  [ -f "$f" ] || continue
  echo "[cuda] $f"
  "$CLANG" $CUFLAGS -c "$f" -o "$OUT/$(echo "$f" | sed 's#/#__#g').o"
done

link() {
  local o="$1"; shift
  for x in "$@"; do [ -f "$x" ] || { echo "missing object $x"; return 1; }; done
  echo "[link] $o"
  "$CLANG" "$@" -o "$o" -L"$COREX/lib64" -lcudart -lpthread
}

# Link existing GPU test binaries
link "$OUT/test_ilu_gdn" "$OUT/src__ilu_gdn_prep.cu.o" "$OUT/src__ilu_gdn_warp_step.cu.o" "$OUT/tests__gpu_unit6__test_ilu_gdn.cu.o"
link "$OUT/test_ilu_qsa" "$OUT/src__ilu_qsa_decode.cu.o" "$OUT/src__ilu_qsa_select.cu.o" "$OUT/src__ilu_qsa_score.cu.o" \
     "$OUT/src__ilu_qsa_append.cu.o" "$OUT/tests__gpu_unit7__test_ilu_qsa.cu.o"
link "$OUT/test_prefill_gpu" "$OUT/src__prefill_kernels.cu.o" "$OUT/tests__gpu_unit12__test_prefill_gpu.cu.o"
link "$OUT/test_prefill_kernels" "$OUT/src__prefill__kernels.cu.o" "$OUT/tests__pk_unit3__test_prefill_kernels.cu.o"

# Link unit7 GPU tests if objects exist
if [ -f "$OUT/src__ilu_kv_q8.cu.o" ]; then
  link "$OUT/test_unit7_gpu" "$OUT/src__ilu_kv_q8.cu.o" "$OUT/src__ilu_qsa_step.cu.o" "$OUT/src__ilu_quantize_act.cu.o" \
       "$OUT/tests__gpu_unit_f16bits__test_unit7_gpu.cu.o"
fi
if [ -f "$OUT/src__ilu_f16_encode_top.cu.o" ]; then
  link "$OUT/test_encode_top_gpu" "$OUT/src__ilu_f16_encode_top.cu.o" "$OUT/tests__gpu_unit_f16bits_top__test_encode_top_gpu.cu.o"
fi

# Link ud9607 GPU test (includes ple_qsa_invariants.cu device-side checks)
link "$OUT/test_ud9607_gpu" \
  "$OUT/src__kernels__gpu__ple_postops_native.cu.o" \
  "$OUT/src__kernels__gpu__qsa_select_native.cu.o" \
  "$OUT/src__kernels__gpu__ple_qsa_invariants.cu.o" \
  "$OUT/tests__gpu_unit_ud9607__test_ple_qsa_postops.cu.o"

echo "BUILD OK"
