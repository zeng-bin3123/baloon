#!/bin/bash
# Unit u71db141952 tests: runs the vision tool in synthetic mode and verifies
# parse_enc / quiet_log / main paths work end to end.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
BIN="$ROOT/build/vision_tool_u71db"
[ -x "$BIN" ] || { echo "$BIN missing (run build.sh)"; exit 2; }
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
echo "ENC ${TMP}/input.png ${TMP}/out.sve" | "$BIN" --quiet --synthetic 3 2 8 > "$TMP/reply.txt" 2>/dev/null
grep -q '^OK 6 3 2' "$TMP/reply.txt" || { echo "FAIL: expected OK 6 3 2"; cat "$TMP/reply.txt"; exit 1; }
FSIZE=$(wc -c < "$TMP/out.sve")
[ "$FSIZE" -eq 212 ] || { echo "FAIL: expected 212 bytes, got $FSIZE"; exit 1; }
echo "ENC noseparator" | "$BIN" --quiet --synthetic 2 2 4 > "$TMP/reply2.txt" 2>/dev/null
grep -q '^ERR' "$TMP/reply2.txt" || { echo "FAIL: expected ERR for bad line"; exit 1; }
echo "all tests passed"
