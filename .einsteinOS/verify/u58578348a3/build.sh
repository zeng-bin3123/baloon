#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="${BALOON_BUILD_DIR:-/tmp/baloon_u5857_b}"
rm -rf "$OUT"; mkdir -p "$OUT"
COREX=/usr/local/corex
CLANG="$COREX/bin/clang++"
HOSTCXX=""
for c in "$CLANG" g++ clang++ c++; do
  if [ -x "$c" ] || command -v "$c" >/dev/null 2>&1; then HOSTCXX="$c"; break; fi
done
[ -n "$HOSTCXX" ] || { echo "no C++ compiler"; exit 2; }
HFLAGS="-std=c++17 -O2 -Wall -Wextra -ffp-contract=off -pthread -Iinclude"
CUFLAGS="-x cuda --cuda-gpu-arch=ivcore10 --cuda-path=$COREX -std=c++17 -D__ILUVATAR__ -I$COREX/include -Isrc -Isrc/cu -Itests -Iinclude -O2"
HAVE_CLANG=0; [ -x "$CLANG" ] && HAVE_CLANG=1
for h in include/baloon/*.hpp; do
  if grep -q 'cuda_runtime' "$h"; then
    [ "$HAVE_CLANG" = 1 ] || { echo "corex missing"; exit 2; }
    printf '#include "%s"\nint main(){return 0;}\n' "baloon/$(basename "$h")" > "$OUT/hc.cu"
    "$CLANG" $CUFLAGS -fsyntax-only "$OUT/hc.cu"
  else
    printf '#include "%s"\nint main(){return 0;}\n' "baloon/$(basename "$h")" > "$OUT/hc.cpp"
    $HOSTCXX $HFLAGS -fsyntax-only "$OUT/hc.cpp"
  fi
done
for f in src/core/*.cpp src/prefill/*.cpp; do [ -f "$f" ] || continue; $HOSTCXX $HFLAGS -fsyntax-only "$f"; done
ISA="${EINSTEINOS_ISA_FLAGS:--mavx2 -mf16c -mfma}"
ISA512="-mavx512bw -mavx512dq -mavx512f -mavx512vbmi -mavx512vl -mavx512vnni -mf16c -mfma"
for f in src/cpu/*.cpp; do [ -f "$f" ] || continue; case "$f" in src/cpu/q2_avx2_rows.cpp) FL="$ISA";; *) FL="$ISA512";; esac; $HOSTCXX $HFLAGS $FL -c "$f" -o "$OUT/$(echo "$f"|sed 's#/#__#g').o"; done
[ "$HAVE_CLANG" = 1 ] || { echo "corex missing"; exit 2; }
"$CLANG" $CUFLAGS -c tests/u5857_gpu/test_u5857_gpu.cu -o "$OUT/test_u5857_gpu.o"
for f in src/kernels/cuda/qsa_decode_attn.cu src/kernels/cuda/kv_q8.cu src/prefill/kernels.cu; do [ -f "$f" ] || continue; "$CLANG" $CUFLAGS -fsyntax-only "$f"; done
for f in src/*.cu src/cu/*.cu; do [ -f "$f" ] || continue; "$CLANG" $CUFLAGS -fsyntax-only "$f"; done
echo "BUILD OK"
