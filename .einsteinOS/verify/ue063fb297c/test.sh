#!/bin/bash
# Unit ue063fb297c tests. Exits non-zero if any check fails.
#  1. Lean modules: all 10 compiled by lean 4.35.0; every theorem's axioms audited (no sorryAx, native_decide, local axioms);
#  2. the host invariant test (blob geometry + relayout, Q2 row-dot algebra, canonical quant registry, frontend/serve contracts,
#     GGUF header geometry, pack/arena arithmetic), cross-checked against the earlier units' code;
#  3. the port table has no aliases: every local name equals its reference name and is defined in the named file;
#  4. no credential is embedded in any source file (git-tracked, or all files when the tree has no .git) or a git remote URL;
#  5. no Lean module has more than half of its substantive lines copied verbatim from theory.md.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
rc=0
echo "== lean modules: compile with lean 4.35.0 + axiom audit of every theorem =="
LEAN="${LEAN:-}"
[ -n "$LEAN" ] || LEAN="$ROOT/build/lean-4.35.0-linux/bin/lean"
[ -x "$LEAN" ] || LEAN="$(command -v lean || true)"
MODS=""
for m in Q2ExpertBlobGeometry Q2RowDotIdentity CanonicalQuantRoundtrip ChatFrontendParser GgufReaderGeometry IqPackLayout MtpPackQuant PackLayerBlob ServeServerProtocol RefPackBuilder; do
  MODS="$MODS lean/ue06/$m.lean"
done
python3 .einsteinOS/verify/common/lean_check.py "${LEAN:-/nonexistent/lean}" $MODS || rc=1

echo "== lean modules are written, not copied from theory.md =="
python3 .einsteinOS/verify/common/copy_check.py .einsteinOS/theory.md 0.5 $MODS || rc=1

echo "== port table: reference name == local name, really defined =="
python3 .einsteinOS/verify/common/port_check.py .einsteinOS/port/ue063fb297c.tsv || rc=1

echo "== no embedded credentials (source files, remote URLs) =="
bash .einsteinOS/verify/common/secret_check.sh "$ROOT" || rc=1

BIN="$ROOT/build/test_ue06"
[ -x "$BIN" ] || { echo "$BIN missing (run build.sh)"; rc=1; }
if [ -x "$BIN" ]; then
  echo "== test_ue06 =="
  timeout 900 "$BIN" > /tmp/ue06.log 2>&1; r=$?
  tail -8 /tmp/ue06.log
  [ $r -eq 0 ] || { echo "FAIL test_ue06 (exit $r)"; rc=1; }
fi
[ $rc -eq 0 ] && echo "ALL UE06 UNIT TESTS PASSED" || echo "UE06 UNIT TESTS FAILED"
exit $rc
