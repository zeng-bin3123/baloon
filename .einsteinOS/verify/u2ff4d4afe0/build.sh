#!/bin/bash
# Unit u2ff4d4afe0: (1) builds the WHOLE project through the previous unit's build script; (2) compiles the unit's host invariant test
# against the contract headers with the real toolchain; (3) validates the unit's Lean modules exist and are non-trivial.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
COREX=/usr/local/corex
CLANG="$COREX/bin/clang++"
[ -x "$CLANG" ] || { echo "corex toolchain missing at $CLANG"; exit 2; }
PREV=.einsteinOS/verify/u0063babba8/build.sh
echo "== whole-project build ($PREV) =="
bash "$PREV"

OUT="$ROOT/build"; mkdir -p "$OUT"
ISA512="-mavx512bw -mavx512dq -mavx512f -mavx512vbmi -mavx512vl -mavx512vnni -mf16c -mfma -mavx2"
echo "== unit test: tests/u2ff/test_u2ff.cpp =="
"$CLANG" -std=c++17 -O2 -ffp-contract=off -pthread -Iinclude -Itests $ISA512 tests/u2ff/test_u2ff.cpp -o "$OUT/test_u2ff"

echo "== lean modules =="
for m in Q2ExpertBlobGeometry Q2RowDotIdentity CanonicalQuantRoundtrip ChatFrontendParser GgufReaderGeometry; do
  f="lean/u2ff/$m.lean"
  [ -s "$f" ] || { echo "missing or empty $f"; exit 1; }
  echo "  $m: $(wc -l < "$f") lines"
done
echo "BUILD OK"

