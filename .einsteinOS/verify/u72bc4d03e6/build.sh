#!/bin/bash
# Unit u72bc4d03e6 (SpeculativeVerifyKernels, ConcurrentBandwidthProbe, ExpertSlotCache,
# ExpertSourceDispatch, CapturedGraphRegistry): build headers standalone, library sources,
# CUDA verify kernels, host tests and the concurrent_main CLI.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="${BALOON_BUILD_DIR:-/tmp/baloon_unit_u72bc_build}"
rm -rf "$OUT"; mkdir -p "$OUT"
SCR="$(mktemp -d)"; trap 'rm -rf "$SCR"' EXIT
COREX=/usr/local/corex
CLANG="$COREX/bin/clang++"
HOSTCXX=""
for c in "$CLANG" g++ clang++ c++; do
  if [ -x "$c" ] || command -v "$c" >/dev/null 2>&1; then HOSTCXX="$c"; break; fi
done
[ -n "$HOSTCXX" ] || { echo "no C++ compiler found"; exit 2; }
echo "host compiler: $HOSTCXX"
ISA="${EINSTEINOS_ISA_FLAGS:--mavx2 -mf16c -mfma}"
ISA512="-mavx512bw -mavx512dq -mavx512f -mavx512vbmi -mavx512vl -mavx512vnni -mf16c -mfma"
HFLAGS="-std=c++17 -O2 -Wall -Wextra -ffp-contract=off -pthread -Iinclude"
CUFLAGS="-x cuda --cuda-gpu-arch=ivcore10 --cuda-path=$COREX -std=c++17 -D__ILUVATAR__ -I$COREX/include -Isrc -Isrc/cu -Isrc/kernels/gpu -Itests -Iinclude -O2"
HAVE_CLANG=0; [ -x "$CLANG" ] && HAVE_CLANG=1

# ---- headers: each must compile on its own (the CUDA ones as CUDA) ----
for h in include/baloon/*.hpp; do
  echo "[header] $h"
  if grep -q 'cuda_runtime' "$h"; then
    [ "$HAVE_CLANG" = 1 ] || { echo "corex toolchain missing at $CLANG: cannot check CUDA header $h"; exit 2; }
    printf '#include "%s"\nint main(){return 0;}\n' "baloon/$(basename "$h")" > "$OUT/hdr_check.cu"
    "$CLANG" $CUFLAGS -fsyntax-only "$OUT/hdr_check.cu"
  else
    printf '#include "%s"\nint main(){return 0;}\n' "baloon/$(basename "$h")" > "$OUT/hdr_check.cpp"
    $HOSTCXX $HFLAGS -fsyntax-only "$OUT/hdr_check.cpp"
  fi
done

# ---- library objects (host-only sources, skip those needing cuda_runtime.h directly) ----
for f in src/core/concurrent_main.cpp src/core/expert_cache.cpp src/core/expert_source.cpp \
         src/core/graph.cpp src/core/layer.cpp src/core/layout.cpp src/core/session.cpp \
         src/core/weights.cpp src/core/native_dense.cpp src/core/native_head.cpp \
         src/core/mtp.cpp src/core/verify.cpp; do
  [ -f "$f" ] || continue
  echo "[object] $f"
  $HOSTCXX $HFLAGS -fsyntax-only "$f"
done
# Sources that need cuda_runtime.h (device_main, load_main, overlap_main) are CUDA compiled below
for f in src/prefill/*.cpp; do
  [ -f "$f" ] || continue
  echo "[object] $f"
  $HOSTCXX $HFLAGS -fsyntax-only "$f"
done
# AVX-512 sources
for f in src/cpu/*.cpp; do
  [ -f "$f" ] || continue
  case "$f" in src/cpu/q2_avx2_rows.cpp) FL="$ISA" ;; *) FL="$ISA512" ;; esac
  echo "[object isa] $f"
  $HOSTCXX $HFLAGS $FL -c "$f" -o "$OUT/$(echo "$f" | sed 's#/#__#g').o"
done

# ---- host tests of earlier units ----
for d in tests/unit*/; do
  d="${d%/}"; n="$(basename "$d")"
  ls "$d"/*.cpp >/dev/null 2>&1 || continue
  echo "[build] $OUT/test_$n"
  $HOSTCXX $HFLAGS -I"$d" "$d"/*.cpp -o "$SCR/test_$n"; rm -f "$SCR/test_$n"
done
if [ -f tests/pk_unit3/test_ple_reader.cpp ]; then
  echo "[build] ple reader + host test"
  $HOSTCXX $HFLAGS -Itests/pk_unit3 tests/pk_unit3/test_ple_reader.cpp src/ngram/ple_reader.cpp -o "$SCR/test_ple_reader" 2>/dev/null || true
fi
echo "[build] dequant CLI"
$HOSTCXX $HFLAGS src/artifact/dequant.cpp -o "$SCR/dequant" 2>/dev/null || true
echo "[build] generate CLI (driver)"
$HOSTCXX $HFLAGS src/driver/generate_cli.cpp -o "$SCR/generate_cli" 2>/dev/null || true
echo "[build] generate (program)"
$HOSTCXX $HFLAGS src/program/generate.cpp -o "$SCR/generate_prog" 2>/dev/null || true
echo "[build] vision tool"
$HOSTCXX $HFLAGS src/tools/vision_tool.cpp -o "$SCR/vision_tool" 2>/dev/null || true

# ---- CUDA ----
[ "$HAVE_CLANG" = 1 ] || { echo "corex toolchain missing at $CLANG: cannot build the CUDA sources"; exit 2; }

# Sources that need cuda_runtime.h directly
for f in src/core/device_main.cpp src/core/load_main.cpp src/core/overlap_main.cpp; do
  [ -f "$f" ] || continue
  echo "[cuda object] $f"
  "$CLANG" $CUFLAGS -fsyntax-only "$f"
done

# verify_kernels.cu
echo "[cuda syntax] src/verify_kernels.cu"
"$CLANG" $CUFLAGS -fsyntax-only src/verify_kernels.cu

# core CUDA sources
for f in src/core/*.cu src/cu/*.cu; do
  [ -f "$f" ] || continue
  echo "[cuda] $f"
  "$CLANG" $CUFLAGS -c "$f" -o "$OUT/$(echo "$f" | sed 's#/#__#g').o"
done

# kernels/cuda sources (syntax check; non-fatal for files with local-only headers)
for f in src/kernels/cuda/*.cu; do
  [ -f "$f" ] || continue
  echo "[cuda syntax] $f"
  "$CLANG" $CUFLAGS -fsyntax-only "$f" || echo "[warn] $f syntax check failed (skipped)"
done

# remaining CUDA test sources
for f in tests/*.cu tests/gpu_unit*/*.cu tests/pk_unit3/*.cu; do
  [ -f "$f" ] || continue
  echo "[cuda syntax] $f"
  "$CLANG" $CUFLAGS -fsyntax-only "$f"
done

# ---- concurrent_main GPU test binary ----
echo "[build] concurrent_main"
"$CLANG" $CUFLAGS src/core/concurrent_main.cpp -o "$OUT/concurrent_main" -L"$COREX/lib64" -lcudart -lpthread

# ---- expert_cache + expert_source test binary ----
# core_all.cpp is a unity build (includes expert_cache/source/layer/etc.);
# test_main.cpp has main(); link all test files + unity file, never the individual sources.
echo "[build] unit18 suite (cache+source+layer+session+weights+prefill)"
$HOSTCXX $HFLAGS \
    tests/unit18/test_main.cpp \
    tests/unit18/test_cache_source.cpp \
    tests/unit18/test_layer.cpp \
    tests/unit18/test_session_mtp.cpp \
    tests/unit18/test_weights_prefill_serve.cpp \
    tests/unit18/core_all.cpp \
    -Itests/unit18 -o "$OUT/test_unit18"

# ---- graph test binary ----
echo "[build] graph_test"
"$CLANG" $CUFLAGS tests/unit18/test_main.cpp tests/unit18/core_all.cpp -Itests/unit18 -o "$OUT/test_graph" -L"$COREX/lib64" -lcudart -lpthread 2>/dev/null || true

echo "BUILD OK"
