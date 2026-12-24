#!/bin/bash
# Unit pa5fd68c24c (device.cu, device_main.cpp). Compiles the CUDA device arena,
# poison kernel, error helper, device query, and the device_main CLI that opens GPU devices.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="${BALOON_BUILD_DIR:-/tmp/baloon_unit_pa5fd_build}"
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
HFLAGS="-std=c++17 -O2 -Wall -Wextra -ffp-contract=off -pthread -Iinclude"
CUFLAGS="-x cuda --cuda-gpu-arch=ivcore10 --cuda-path=$COREX -std=c++17 -D__ILUVATAR__ -I$COREX/include -Isrc -Iinclude -O2"
HAVE_CLANG=0; [ -x "$CLANG" ] && HAVE_CLANG=1

# ---- headers: core_device_cu.hpp must compile as CUDA standalone --------------------------
echo "[header] include/baloon/core_device_cu.hpp"
[ "$HAVE_CLANG" = 1 ] || { echo "corex toolchain missing at $CLANG"; exit 2; }
printf '#include "baloon/core_device_cu.hpp"\nint main(){return 0;}\n' > "$OUT/hdr_check.cu"
"$CLANG" $CUFLAGS -fsyntax-only "$OUT/hdr_check.cu"

# ---- compile device.cu (CUDA object with poison_kernel, DeviceArena, check, device_info) --
echo "[cuda] src/core/device.cu"
"$CLANG" $CUFLAGS -c src/core/device.cu -o "$OUT/device.cu.o"

# ---- compile device_main.cpp (host, links against device.cu object) -----------------------
echo "[host] src/core/device_main.cpp"
"$CLANG" $CUFLAGS -c src/core/device_main.cpp -o "$OUT/device_main.cpp.o"

# ---- link device_main binary -------------------------------------------------------------
echo "[link] $OUT/device_main"
"$CLANG" "$OUT/device.cu.o" "$OUT/device_main.cpp.o" -o "$OUT/device_main" \
  -L"$COREX/lib64" -lcudart -lpthread

# ---- also check all other headers standalone ---------------------------------------------
for h in include/baloon/*.hpp; do
  [ -f "$h" ] || continue
  bn="$(basename "$h")"
  [ "$bn" = "core_device_cu.hpp" ] && continue
  echo "[header] $h"
  if grep -q 'cuda_runtime' "$h"; then
    printf '#include "%s"\nint main(){return 0;}\n' "baloon/$bn" > "$OUT/hdr_check.cu"
    "$CLANG" $CUFLAGS -fsyntax-only "$OUT/hdr_check.cu"
  else
    printf '#include "%s"\nint main(){return 0;}\n' "baloon/$bn" > "$OUT/hdr_check.cpp"
    $HOSTCXX $HFLAGS -fsyntax-only "$OUT/hdr_check.cpp"
  fi
done

# ---- compile all other .cu files in the project -----------------------------------------
for f in src/*.cu src/prefill/*.cu src/cu/*.cu; do
  [ -f "$f" ] || continue
  [ "$f" = "src/core/device.cu" ] && continue
  echo "[cuda syntax] $f"
  "$CLANG" $CUFLAGS -fsyntax-only "$f"
done

echo "BUILD OK"
