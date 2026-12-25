#!/bin/bash
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="${BALOON_TEST_DIR:-/tmp/baloon_u5857_t}"
rm -rf "$OUT"; mkdir -p "$OUT"
COREX=/usr/local/corex
CLANG="$COREX/bin/clang++"
CUFLAGS="-x cuda --cuda-gpu-arch=ivcore10 --cuda-path=$COREX -std=c++17 -D__ILUVATAR__ -I$COREX/include -Isrc -Isrc/cu -Itests -Iinclude -O2"
rc=0
HAVE_CLANG=0; [ -x "$CLANG" ] && HAVE_CLANG=1
if [ "$HAVE_CLANG" = 1 ]; then
  "$CLANG" $CUFLAGS -c tests/u5857_gpu/test_u5857_gpu.cu -o "$OUT/test_u5857_gpu.o" || { echo "compile test FAIL"; exit 1; }
  "$CLANG" $CUFLAGS -c src/kernels/cuda/qsa_decode_attn.cu -o "$OUT/qsa_decode_attn.o" || { echo "compile qsa FAIL"; exit 1; }
  "$CLANG" "$OUT/test_u5857_gpu.o" "$OUT/qsa_decode_attn.o" -o "$OUT/test_u5857_gpu" -L"$COREX/lib64" -lcudart -lpthread -lm || { echo "link FAIL"; exit 1; }
  "$OUT/test_u5857_gpu" || { echo "FAIL"; rc=1; }
else
  echo "corex missing"; rc=1
fi
[ $rc -eq 0 ] && echo "ALL UNIT TESTS PASSED" || echo "UNIT TESTS FAILED"
exit $rc
