#!/bin/bash
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="${BALOON_TEST_DIR:-/tmp/baloon_ucfc23_t}"
rm -rf "$OUT"; mkdir -p "$OUT"
COREX=/usr/local/corex
CLANG="$COREX/bin/clang++"
CUF="-x cuda --cuda-gpu-arch=ivcore10 --cuda-path=$COREX -std=c++17 -D__ILUVATAR__ -I$COREX/include -Iinclude -Isrc -Isrc/kernels/gpu -Isrc/kernels/cuda -Isrc/cu -Itests -O2 -ffp-contract=off"
rc=0
HAVE_CLANG=0; [ -x "$CLANG" ] && HAVE_CLANG=1
if [ "$HAVE_CLANG" = 1 ]; then
  cu() { "$CLANG" $CUF -c "$1" -o "$2" || { echo "compile $(basename "$1") FAIL"; exit 1; }; }
  cu tests/ucfc23_parity/test_ucfc23.cu  "$OUT/test_ucfc23.o"
  cu src/kernels/cuda/rope.cu            "$OUT/rope.o"
  cu src/kernels/cuda/s2_gemv.cu         "$OUT/s2_gemv.o"
  cu src/kernels/cuda/gdn.cu             "$OUT/gdn.o"
  cu src/ilu_quantize_act.cu             "$OUT/ilu_quantize_act.o"
  "$CLANG" "$OUT/test_ucfc23.o" "$OUT/rope.o" "$OUT/s2_gemv.o" "$OUT/gdn.o" "$OUT/ilu_quantize_act.o" \
    -o "$OUT/test_ucfc23" -L"$COREX/lib64" -lcudart -lpthread -lm || { echo "link FAIL"; exit 1; }
  "$OUT/test_ucfc23" || { echo "FAIL"; rc=1; }
else
  echo "corex missing"; rc=1
fi
[ $rc -eq 0 ] && echo "ALL UNIT TESTS PASSED" || echo "UNIT TESTS FAILED"
exit $rc
