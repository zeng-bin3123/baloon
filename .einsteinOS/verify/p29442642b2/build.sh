#!/bin/bash
# Unit p29442642b2 (native CPU expert surface: NativeFmt, activation capacities, native_* entry points, iq512_* row kernels).
# The identifiers live in include/baloon/cpu_native_expert.hpp and src/cpu/iq_rows_avx512.cpp.
# (1) builds the WHOLE project through a previous unit's build script; (2) builds this unit's invariant test and the
# existing native-expert numeric test into build_p294/. Exits 0 only if everything builds.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
echo "== whole-project build (previous unit's build script) =="
BALOON_BUILD_DIR="${TMPDIR:-/tmp}/baloon_p294_whole" bash .einsteinOS/verify/p42b0ab780a/build.sh
HOSTCXX=""
for c in /usr/local/corex/bin/clang++ g++ clang++ c++; do
  if [ -x "$c" ] || command -v "$c" >/dev/null 2>&1; then HOSTCXX="$c"; break; fi
done
[ -n "$HOSTCXX" ] || { echo "no C++ compiler found"; exit 2; }
OUT="$ROOT/build_p294"; rm -rf "$OUT"; mkdir -p "$OUT"
ISA512="-mavx512bw -mavx512dq -mavx512f -mavx512vbmi -mavx512vl -mavx512vnni -mf16c -mfma"
HFLAGS="-std=c++17 -O2 -Wall -Wextra -Wno-misleading-indentation -ffp-contract=off -pthread -Iinclude"
echo "[host] test_native_expert ($HOSTCXX)"
$HOSTCXX $HFLAGS $ISA512 tests/k53_native_expert/test_native_expert.cpp src/cpu/expert_q2.cpp src/cpu/iq_rows_avx512.cpp -o "$OUT/test_native_expert"
echo "[host] test_k20_native ($HOSTCXX)"
$HOSTCXX $HFLAGS $ISA512 tests/k20_native/test_native.cpp src/cpu/expert_q2.cpp src/cpu/iq_rows_avx512.cpp -o "$OUT/test_k20_native"
echo "BUILD OK"
