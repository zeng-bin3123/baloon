#!/bin/bash
# Unit pda424305f7 — build: headers, CPU/CUDA objects, prior tests, unit binary.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="${BALOON_BUILD_DIR:-/tmp/baloon_unit_pda_build}"
rm -rf "$OUT"; mkdir -p "$OUT"
SCR="$(mktemp -d)"; trap 'rm -rf "$SCR"' EXIT
COREX=/usr/local/corex
CLANG="$COREX/bin/clang++"
HOSTCXX=""
for c in "$CLANG" g++ clang++ c++; do
  if [ -x "$c" ] || command -v "$c" >/dev/null 2>&1; then HOSTCXX="$c"; break; fi
done
[ -n "$HOSTCXX" ] || { echo "no C++ compiler"; exit 2; }
echo "host: $HOSTCXX"
ISA="${EINSTEINOS_ISA_FLAGS:--mavx2 -mf16c -mfma}"
ISA512="-mavx512bw -mavx512dq -mavx512f -mavx512vbmi -mavx512vl -mavx512vnni -mf16c -mfma"
HF="-std=c++17 -O2 -Wall -Wextra -ffp-contract=off -pthread -Iinclude"
CF="-x cuda --cuda-gpu-arch=ivcore10 --cuda-path=$COREX -std=c++17 -D__ILUVATAR__ -I$COREX/include -Isrc -Isrc/cu -Itests -Iinclude -O2"
HAVE_CLANG=0; [ -x "$CLANG" ] && HAVE_CLANG=1
for h in include/baloon/*.hpp; do
  echo "[header] $h"
  if grep -q 'cuda_runtime' "$h"; then
    [ "$HAVE_CLANG" = 1 ] || { echo "no corex for $h"; exit 2; }
    printf '#include "%s"\nint main(){return 0;}\n' "baloon/$(basename "$h")" > "$OUT/h.cu"
    "$CLANG" $CF -fsyntax-only "$OUT/h.cu"
  else
    printf '#include "%s"\nint main(){return 0;}\n' "baloon/$(basename "$h")" > "$OUT/h.cpp"
    $HOSTCXX $HF -fsyntax-only "$OUT/h.cpp"
  fi
done
for f in src/core/*.cpp src/prefill/*.cpp src/prefill_port/*.cpp; do
  [ -f "$f" ] || continue
  echo "[obj] $f"; $HOSTCXX $HF -fsyntax-only "$f"
for f in src/rt/*.cpp; do
  [ -f "$f" ] || continue
  echo "[obj] $f"; $HOSTCXX $HF -I$COREX/include -fsyntax-only "$f"
done
done
for f in src/cpu/*.cpp; do
  [ -f "$f" ] || continue
  case "$f" in src/cpu/q2_avx2_rows.cpp) FL="$ISA" ;; *) FL="$ISA512" ;; esac
  echo "[obj isa] $f"
  $HOSTCXX $HF $FL -c "$f" -o "$OUT/$(echo "$f" | sed 's#/#__#g').o"
done
for d in tests/unit*/; do
  d="${d%/}"; n="$(basename "$d")"
  ls "$d"/*.cpp >/dev/null 2>&1 || continue
  echo "[host] $n"; $HOSTCXX $HF -I"$d" "$d"/*.cpp -o "$SCR/t_$n"; rm -f "$SCR/t_$n"
done
[ -f tests/pk_unit3/test_ple_reader.cpp ] && {
  $HOSTCXX $HF -Itests/pk_unit3 tests/pk_unit3/test_ple_reader.cpp \
    src/ngram/ple_reader.cpp src/platform/direct_file.cpp src/platform/memory.cpp \
    -o "$SCR/ple_reader"
}
for cli in src/artifact/dequant.cpp src/driver/generate_cli.cpp \
           src/tools/setup_cli.cpp src/tools/chat_cli.cpp src/tools/vision_tool.cpp; do
  [ -f "$cli" ] || continue
  $HOSTCXX $HF "$cli" -o "$SCR/$(basename "$cli" .cpp)"
done
[ "$HAVE_CLANG" = 1 ] || { echo "no corex for CUDA"; exit 2; }
for f in src/*.cu src/prefill/*.cu src/cu/*.cu tests/*.cu tests/gpu_unit*/*.cu \
          tests/pk_unit3/*.cu tests/k14gpu_*/*.cu; do
  [ -f "$f" ] || continue
  case "$f" in
    src/cu/*|tests/k14gpu_*)
      echo "[cuda] $f"
      "$CLANG" $CF -c "$f" -o "$OUT/$(echo "$f" | sed 's#/#__#g').o"
      ;;
    *)
      echo "[cuda syn] $f"
      "$CLANG" $CF -fsyntax-only "$f"
      ;;
  esac
done
link() {
  local o="$1"; shift
  for x in "$@"; do [ -f "$x" ] || { echo "missing: $x"; return 1; }; done
  echo "[link] $o"
  "$CLANG" "$@" -o "$o" -L"$COREX/lib64" -lcudart -lpthread
}
[ -f "$OUT/src__cu__native_mmvq.cu.o" ] && \
  [ -f "$OUT/tests__k14gpu_mmvq__test_named_kernels.cu.o" ] && \
  link "$OUT/t_mmvq" \
       "$OUT/src__cu__native_mmvq.cu.o" \
       "$OUT/tests__k14gpu_mmvq__test_named_kernels.cu.o"
[ -f "$OUT/src__cu__dequant_bf16.cu.o" ] && \
  [ -f "$OUT/tests__k14gpu_misc__test_misc.cu.o" ] && \
  link "$OUT/t_misc" \
       "$OUT/src__cu__dequant_bf16.cu.o" "$OUT/src__cu__s_gemv.cu.o" \
       "$OUT/src__cu__sampler.cu.o" "$OUT/src__cu__ple_block.cu.o" \
       "$OUT/src__cu__s2_expert_grouped.cu.o" "$OUT/src__cu__quantize_act.cu.o" \
       "$OUT/src__cu__native_mmvq.cu.o" "$OUT/src__cpu__expert_q2.cpp.o" \
       "$OUT/tests__k14gpu_misc__test_misc.cu.o"
echo "[build] unit test"
$HOSTCXX $HF tests/kpda_kernels_port/test_kernels_port.cpp -o "$OUT/test_kpda"
echo "BUILD OK"
