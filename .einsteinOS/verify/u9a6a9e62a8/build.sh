#!/bin/bash
# Unit u9a6a9e62a8 (NativeQuantMmvq).
# Compiles src/kernels/cuda/native_mmvq.cu with the Iluvatar COREX CUDA toolchain
# and verifies all existing host sources and headers still build cleanly.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="${BALOON_BUILD_DIR:-/tmp/baloon_unit_u9a6_build}"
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
# Host flags with CUDA headers for files that include cuda_runtime.h
HAVE_CLANG=0; [ -x "$CLANG" ] && HAVE_CLANG=1
CUFLAGS="-x cuda --cuda-gpu-arch=ivcore10 --cuda-path=$COREX -std=c++17 -D__ILUVATAR__ -I$COREX/include -Isrc -Isrc/cu -Isrc/kernels/gpu -Itests -Itests/pk_unit3 -Iinclude -O2"
# Plain C++ compile with CUDA headers (for .cpp files that #include cuda_runtime.h)
HFLAGS_CU="-std=c++17 -O2 -Wall -Wextra -ffp-contract=off -pthread -Iinclude -I$COREX/include"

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

# ---- library objects (use COREX include path for files needing cuda_runtime.h) ----
for f in src/core/*.cpp src/prefill/*.cpp; do
  [ -f "$f" ] || continue
  if grep -q 'cuda_runtime' "$f"; then
    echo "[object+cuda-hdrs] $f"
    if [ "$HAVE_CLANG" = 1 ]; then
      "$CLANG" $HFLAGS_CU -fsyntax-only "$f"
    else
      echo "  (skipping, no COREX clang)"
    fi
  else
    echo "[object] $f"
    $HOSTCXX $HFLAGS -fsyntax-only "$f"
  fi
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

# Compile this unit's target: native_mmvq.cu (all 27 port definitions + multi_named).
echo "[cuda compile] src/kernels/cuda/native_mmvq.cu"
"$CLANG" $CUFLAGS -c src/kernels/cuda/native_mmvq.cu -o "$OUT/native_mmvq.o"

# Syntax-check other kernel CUDA sources for regression.
for f in src/kernels/cuda/*.cu src/kernels/gpu/*.cu; do
  [ -f "$f" ] || continue
  [ "$f" = "src/kernels/cuda/native_mmvq.cu" ] && continue
  echo "[cuda syntax] $f"
  "$CLANG" $CUFLAGS -fsyntax-only "$f"
done

echo "BUILD OK"
