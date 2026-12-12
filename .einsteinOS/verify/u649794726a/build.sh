#!/bin/bash
# Unit u649794726a: (1) builds the WHOLE project through the verified integration unit (uintegration6801c77ff6f7) full build, which also links src/native_flash_attn.cu for flash_short.cu (headers, libraries, every host/CUDA
# test, CLIs, python checks); (2) compiles this unit's CUDA test (tests/k40_u649) with the corex toolchain and links it with the
# device kernels it exercises. Exits 0 only if everything builds.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
COREX=/usr/local/corex
CLANG="$COREX/bin/clang++"
[ -x "$CLANG" ] || { echo "corex toolchain missing at $CLANG"; exit 2; }
OUT="${BALOON_U649_BUILD_DIR:-/tmp/baloon_u649_build}"
rm -rf "$OUT"; mkdir -p "$OUT"

echo "== whole-project build =="
BALOON_BUILD_DIR="${TMPDIR:-/tmp}/baloon_u649_whole" bash .einsteinOS/verify/uintegration6801c77ff6f7/build.sh

echo "== unit CUDA test =="
mkdir -p "$OUT"
CUFLAGS="-x cuda --cuda-gpu-arch=ivcore10 --cuda-path=$COREX -std=c++17 -D__ILUVATAR__ -I$COREX/include -Isrc -Itests -Iinclude -O2"
objs=()
for f in src/ilu_kv_q8.cu src/ilu_quantize_act.cu tests/k40_u649/test_quant_invariants_gpu.cu; do
  o="$OUT/$(echo "$f" | sed 's#/#__#g').o"
  echo "[cuda] $f"; "$CLANG" $CUFLAGS -c "$f" -o "$o"
  objs+=("$o")
done
echo "[link] $OUT/test_u649_quant_gpu"
"$CLANG" "${objs[@]}" -o "$OUT/test_u649_quant_gpu" -L"$COREX/lib64" -lcudart -lpthread

echo "== embed-codes GPU test =="
eobjs=()
for f in src/ilu_embed_codes.cu tests/k40_u649/test_embed_codes_gpu.cu; do
  o="$OUT/$(echo "$f" | sed 's#/#__#g').o"
  echo "[cuda] $f"; "$CLANG" $CUFLAGS -c "$f" -o "$o"; eobjs+=("$o")
done
"$CLANG" -std=c++17 -O2 -Iinclude -c src/core/layer.cpp -o "$OUT/layer.o"
"$CLANG" "${eobjs[@]}" "$OUT/layer.o" -o "$OUT/test_u649_embed_gpu" -L"$COREX/lib64" -lcudart -lpthread

echo "== theory forms (host, one test per module) =="
for f in tests/k40_u649/forms/test_*.cpp; do
  echo "[host] $f"; "$CLANG" -std=c++17 -O2 -Wall -Wextra -ffp-contract=off -Iinclude -Itests/k40_u649/forms "$f" -o "$OUT/$(basename "$f" .cpp)"
done
echo "BUILD OK"
