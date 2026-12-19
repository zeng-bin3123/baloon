#!/bin/bash
# Unit u7f1ccea730 (VramMemoryPlan, DenseWeightLoader, NativeDenseOverride, LayerShapeCheck):
#   (1) builds the whole project through u34082f3355's build script;
#   (2) compiles src/core/layout.cpp, src/core/native_dense.cpp, src/core/weights.cpp, and
#       src/plan/plan_cli.cpp with the real toolchain;
#   (3) validates the port table has exactly 24 rows in 4-column TSV format.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
COREX="${COREX:-/usr/local/corex}"
CLANG="$COREX/bin/clang++"
[ -x "$CLANG" ] || { echo "corex toolchain missing at $CLANG"; exit 2; }

echo "== whole-project build (u34082f3355) =="
bash .einsteinOS/verify/u34082f3355/build.sh

OUT="/tmp/baloon_u7f1c_build"; rm -rf "$OUT"; mkdir -p "$OUT"
HFLAGS="-std=c++17 -O2 -Wall -Wextra -ffp-contract=off -pthread -Iinclude"
CUFLAGS="-x cuda --cuda-gpu-arch=ivcore10 --cuda-path=$COREX -std=c++17 -D__ILUVATAR__ -I$COREX/include -Iinclude -Isrc -O2"
LIBS="-L$COREX/lib64 -lcudart -lpthread"

echo "== compile src/core/layout.cpp =="
"$CLANG" $CUFLAGS -c src/core/layout.cpp -o "$OUT/layout.o"

echo "== compile src/core/native_dense.cpp =="
"$CLANG" $CUFLAGS -c src/core/native_dense.cpp -o "$OUT/native_dense.o"

echo "== compile src/core/weights.cpp =="
"$CLANG" $HFLAGS -c src/core/weights.cpp -o "$OUT/weights.o"

echo "== compile src/plan/plan_cli.cpp =="
"$CLANG" $HFLAGS -c src/plan/plan_cli.cpp -DBALOON_PLAN_MAIN_DISABLED=1 -o "$OUT/plan_cli.o"

echo "== link plan_cli =="
"$CLANG" $HFLAGS src/plan/plan_cli.cpp -o "$OUT/plan_cli"

echo "== port table syntax =="
TSV=.einsteinOS/port/u7f1ccea730.tsv
[ -f "$TSV" ] || { echo "missing $TSV"; exit 1; }
awk -F'\t' 'NF!=4 {bad=1; print "bad line " NR} END {exit bad}' "$TSV"
[ "$(wc -l < "$TSV")" -eq 24 ] || { echo "port table must have 24 lines"; exit 1; }
echo "BUILD OK"
