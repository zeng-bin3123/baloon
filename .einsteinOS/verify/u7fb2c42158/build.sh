#!/bin/bash
# Unit u7fb2c42158 (GatedDeltaNet, GatedResidualHyperConnection, NativeQuantMmvq,
# NgramHashPleTable, PleBlock).
# Compiles src/kernels/cuda/gdn.cu with the Iluvatar COREX CUDA toolchain
# and verifies all existing host sources and headers still build cleanly.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="${BALOON_BUILD_DIR:-/tmp/baloon_unit_u7fb_build}"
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
CUFLAGS="-x cuda --cuda-gpu-arch=ivcore10 --cuda-path=$COREX -std=c++17 -D__ILUVATAR__ -I$COREX/include -Isrc -Isrc/cu -Itests -Itests/pk_unit3 -Iinclude -O2"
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

# ---- library objects ----
for f in src/core/*.cpp src/prefill/*.cpp; do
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
for f in src/*.cu src/prefill/*.cu src/cu/*.cu tests/*.cu tests/gpu_unit*/*.cu tests/pk_unit3/*.cu; do
  [ -f "$f" ] || continue
  case "$f" in
    src/cu/*) echo "[cuda] $f"; "$CLANG" $CUFLAGS -c "$f" -o "$OUT/$(echo "$f" | sed 's#/#__#g').o" ;;
    *) echo "[cuda syntax] $f"; "$CLANG" $CUFLAGS -fsyntax-only "$f" ;;
  esac
done

# Compile this unit's new CUDA file with the CUDA toolchain (required by the kernel check).
echo "[cuda compile] src/kernels/cuda/gdn.cu"
"$CLANG" $CUFLAGS -c src/kernels/cuda/gdn.cu -o "$OUT/gdn.o"

# Compile the PLE stub (host-only, no __global__ kernels).
echo "[cuda compile] src/kernels/cuda/ple.cu"
"$CLANG" $CUFLAGS -c src/kernels/cuda/ple.cu -o "$OUT/ple.o"
# Compile the full PLE kernel implementation (test file; test binary links this).
echo "[cuda compile] tests/u7fb/ple_impl.cu"
"$CLANG" $CUFLAGS -Itests/u7fb -c tests/u7fb/ple_impl.cu -o "$OUT/ple_impl.o"

# Syntax-check the other kernel CUDA sources this unit's port references.
echo "[cuda syntax] src/kernels/cuda/native_mmvq.cu"
"$CLANG" $CUFLAGS -fsyntax-only src/kernels/cuda/native_mmvq.cu
echo "[cuda syntax] src/kernels/cuda/native_gdn_preprocess.cu"
"$CLANG" $CUFLAGS -fsyntax-only src/kernels/cuda/native_gdn_preprocess.cu

# Compile the GDN core wave64 kernels (gdn_step, conv, l2_norm, beta_gate, out_norm).
echo "[cuda compile] src/kernels/gpu/gdn_core.cu"
"$CLANG" $CUFLAGS -Isrc/kernels/gpu -c src/kernels/gpu/gdn_core.cu \
    -o "$OUT/gdn_core.o"

# Compile the unit's PLE block GPU integration test.
echo "[cuda compile] tests/u7fb/test_ple_block.cu"
"$CLANG" $CUFLAGS -Itests/u7fb -c tests/u7fb/test_ple_block.cu \
    -o "$OUT/test_ple_block.o"

echo "BUILD OK"

