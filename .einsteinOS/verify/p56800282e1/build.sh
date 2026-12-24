#!/bin/bash
# Unit p56800282e1 (src/ngram/ple_reader.cpp: PleReader, ReaderStats::percentile and the reader's internal RowCache, Use,
# Job, TicketState, WAYS, EMPTY, LATENCY_RING), ported from the reference onto platform::DirectFile.
# (1) builds the WHOLE project through the previous unit's build script chain (its host link lines of the reader now also
# take src/platform/direct_file.cpp and src/platform/memory.cpp, which the reader reads through);
# (2) builds this unit's host tests into build_p568/. Exits 0 only if everything builds.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
echo "== whole-project build (previous unit's build script) =="
BALOON_BUILD_DIR="${TMPDIR:-/tmp}/baloon_p568_whole" bash .einsteinOS/verify/p29442642b2/build.sh
HOSTCXX=""
for c in /usr/local/corex/bin/clang++ g++ clang++ c++; do
  if [ -x "$c" ] || command -v "$c" >/dev/null 2>&1; then HOSTCXX="$c"; break; fi
done
[ -n "$HOSTCXX" ] || { echo "no C++ compiler found"; exit 2; }
OUT="$ROOT/build_p568"; rm -rf "$OUT"; mkdir -p "$OUT"
HFLAGS="-std=c++17 -O2 -Wall -Wextra -ffp-contract=off -pthread -Iinclude"
PLE="src/ngram/ple_reader.cpp src/platform/direct_file.cpp src/platform/memory.cpp"
echo "[header] include/baloon/ple_reader.hpp"
printf '#include "baloon/ple_reader.hpp"\nint main(){return 0;}\n' > "$OUT/hdr.cpp"; $HOSTCXX $HFLAGS -fsyntax-only "$OUT/hdr.cpp"
echo "[host] test_k21_ple_reader"
$HOSTCXX $HFLAGS tests/k21_ple_reader/test_ple_reader_theory.cpp $PLE -o "$OUT/test_k21_ple_reader"
echo "[host] test_pk3_ple_reader"
$HOSTCXX $HFLAGS -Itests/pk_unit3 tests/pk_unit3/test_ple_reader.cpp $PLE -o "$OUT/test_pk3_ple_reader"
echo "[host] test_ud77"
$HOSTCXX $HFLAGS tests/k42_ud77/test_ud77.cpp src/core/expert_source.cpp src/core/layer.cpp $PLE -o "$OUT/test_ud77"
echo "[host] k39 / k60 ple_reader_test"
$HOSTCXX $HFLAGS tests/k39_integration/ple_reader_test.cpp $PLE -o "$OUT/test_k39_ple"
$HOSTCXX $HFLAGS tests/k60_integration/ple_reader_test.cpp $PLE -o "$OUT/test_k60_ple"
echo "BUILD OK"
