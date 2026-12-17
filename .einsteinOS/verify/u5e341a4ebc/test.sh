#!/bin/bash
# Unit u5e341a4ebc tests: runs the vision tool in synthetic mode and verifies
# parse_enc / quiet_log / main paths work end to end.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
BIN="$ROOT/build/vision_tool_u5e34"
[ -x "$BIN" ] || { echo "$BIN missing (run build.sh)"; exit 2; }
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
# Test 1: valid ENC command produces OK reply and correct file size
echo "ENC ${TMP}/input.png ${TMP}/out.sve" | "$BIN" --quiet --synthetic 3 2 8 > "$TMP/reply.txt" 2>/dev/null
grep -q '^OK 6 3 2' "$TMP/reply.txt" || { echo "FAIL: expected OK 6 3 2"; cat "$TMP/reply.txt"; exit 1; }
FSIZE=$(wc -c < "$TMP/out.sve")
# file_bytes(6, 8) = 20 + 4*6*8 = 212
[ "$FSIZE" -eq 212 ] || { echo "FAIL: expected 212 bytes, got $FSIZE"; exit 1; }
# Test 2: malformed ENC (no space separator) produces ERR
echo "ENC noseparator" | "$BIN" --quiet --synthetic 2 2 4 > "$TMP/reply2.txt" 2>/dev/null
grep -q '^ERR' "$TMP/reply2.txt" || { echo "FAIL: expected ERR for bad line"; exit 1; }
echo "all tests passed"

