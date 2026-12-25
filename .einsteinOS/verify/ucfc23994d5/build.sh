#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="${BALOON_BUILD_DIR:-/tmp/baloon_ucfc23_b}"
rm -rf "$OUT"; mkdir -p "$OUT"
COREX=/usr/local/corex
CLANG="$COREX/bin/clang++"
HOSTCXX=""
for c in "$CLANG" g++ clang++ c++; do
  if [ -x "$c" ] || command -v "$c" >/dev/null 2>&1; then HOSTCXX="$c"; break; fi
done
[ -n "$HOSTCXX" ] || { echo "no C++ compiler"; exit 2; }
HFLAGS="-std=c++17 -O2 -Wall -Wextra -ffp-contract=off -pthread -Iinclude"
CUF="-x cuda --cuda-gpu-arch=ivcore10 --cuda-path=$COREX -std=c++17 -D__ILUVATAR__ -I$COREX/include -Iinclude -Isrc -Isrc/kernels/gpu -Isrc/kernels/cuda -Isrc/cu -Itests -O2 -ffp-contract=off"
HAVE_CLANG=0; [ -x "$CLANG" ] && HAVE_CLANG=1
for h in include/ref/kernels/*.hpp; do
  [ -f "$h" ] || continue
  printf '#include "%s"\nint main(){return 0;}\n' "$(echo "$h" | sed 's#^include/##')" > "$OUT/hc.cpp"
  $HOSTCXX $HFLAGS -fsyntax-only "$OUT/hc.cpp"
done
[ "$HAVE_CLANG" = 1 ] || { echo "corex missing"; exit 2; }
"$CLANG" $CUF -c tests/ucfc23_parity/test_ucfc23.cu -o "$OUT/test_ucfc23.o"
for f in src/kernels/cuda/rope.cu src/kernels/cuda/s2_gemv.cu src/kernels/cuda/gdn.cu src/ilu_quantize_act.cu; do
  [ -f "$f" ] || continue; "$CLANG" $CUF -fsyntax-only "$f"
done
echo "BUILD OK"
