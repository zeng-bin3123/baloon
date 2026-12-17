#!/bin/bash
# Unit p2810ea445a: vision tool invariant tests (quiet_log, parse_enc, main end-to-end).
# Tests the 3 ported definitions: quiet_log, parse_enc, main.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="${BALOON_BUILD_DIR:-/tmp/baloon_unit_p2810_build}"
TOUT="${BALOON_TEST_DIR:-/tmp/baloon_unit_p2810_test}"
rm -rf "$TOUT"; mkdir -p "$TOUT"
CXX=""
for c in /usr/local/corex/bin/clang++ g++ clang++ c++; do
  if [ -x "$c" ] || command -v "$c" >/dev/null 2>&1; then CXX="$c"; break; fi
done
[ -n "$CXX" ] || { echo "no C++ compiler"; exit 2; }
F="-std=c++17 -O1 -Wall -Wextra -ffp-contract=off -pthread -Iinclude"
rc=0

# Build the vision tool and both test binaries if not already in OUT.
if [ ! -x "$OUT/vision_tool" ]; then
  echo "[build] vision_tool"
  $CXX $F src/tools/vision_tool.cpp -o "$OUT/vision_tool" || { echo "vision_tool build failed"; exit 2; }
fi
if [ ! -x "$OUT/test_k36_parse_enc" ]; then
  echo "[build] test_k36_parse_enc"
  $CXX $F tests/k36_vision_tool/test_parse_enc.cpp -o "$OUT/test_k36_parse_enc" || { echo "parse_enc test build failed"; exit 2; }
fi
if [ ! -x "$OUT/test_k36_quiet_log" ]; then
  echo "[build] test_k36_quiet_log"
  $CXX $F tests/k36_vision_tool/test_quiet_log.cpp -o "$OUT/test_k36_quiet_log" || { echo "quiet_log test build failed"; exit 2; }
fi

VT="$OUT/vision_tool"

# ==== Test 1: parse_enc invariants ====
echo "== parse_enc invariant tests =="
timeout 60 "$OUT/test_k36_parse_enc" > "$TOUT/parse_enc.log" 2>&1 || { cat "$TOUT/parse_enc.log"; rc=1; }
tail -1 "$TOUT/parse_enc.log"
grep -q "PARSE_ENC TESTS PASSED" "$TOUT/parse_enc.log" || rc=1

# ==== Test 2: quiet_log tests ====
echo "== quiet_log tests =="
BALOON_BUILD_DIR="$OUT" timeout 60 "$OUT/test_k36_quiet_log" > "$TOUT/quiet_log.log" 2>&1 || { cat "$TOUT/quiet_log.log"; rc=1; }
tail -1 "$TOUT/quiet_log.log"
grep -q "QUIET_LOG TESTS PASSED" "$TOUT/quiet_log.log" || rc=1

# ==== Test 3: main() end-to-end ====
echo "== main end-to-end tests =="

# 3a. Basic ENC + QUIT: produces OK with correct token count.
printf 'ENC /dev/null %s/e2e_out.bin\nQUIT\n' "$TOUT" | timeout 30 "$VT" --quiet --synthetic 3 2 8 > "$TOUT/e2e_stdout.log" 2>"$TOUT/e2e_stderr.log"
e2e_rc=$?
if [ "$e2e_rc" != 0 ]; then echo "main e2e exit=$e2e_rc"; rc=1; fi
# Expect "OK 6 3 2 <ms>" (3*2=6 tokens, nx=3, ny=2).
head -1 "$TOUT/e2e_stdout.log" | grep -qE '^OK 6 3 2 [0-9]+$' || { echo "FAIL: unexpected OK line: $(head -1 "$TOUT/e2e_stdout.log")"; rc=1; }

# 3b. Output file is valid SVE1.
[ -f "$TOUT/e2e_out.bin" ] || { echo "FAIL: output file not created"; rc=1; }
if [ -f "$TOUT/e2e_out.bin" ]; then
  # Check magic bytes: S V E 1 (0x53 0x56 0x45 0x31).
  magic=$(xxd -l 4 -p "$TOUT/e2e_out.bin" 2>/dev/null)
  [ "$magic" = "53564531" ] || { echo "FAIL: bad magic $magic"; rc=1; }
  # File size: 20 header + 6*8*4 = 20 + 192 = 212 bytes.
  sz=$(stat -c%s "$TOUT/e2e_out.bin" 2>/dev/null || stat -f%z "$TOUT/e2e_out.bin" 2>/dev/null)
  [ "$sz" = "212" ] || { echo "FAIL: bad file size $sz (expected 212)"; rc=1; }
fi

# 3c. Bad command produces ERR.
printf 'BADCMD\nQUIT\n' | timeout 10 "$VT" --quiet --synthetic 1 1 1 > "$TOUT/badcmd.log" 2>&1
head -1 "$TOUT/badcmd.log" | grep -q '^ERR ' || { echo "FAIL: bad command not rejected"; rc=1; }

# 3d. Bad ENC line (no output path) produces ERR.
printf 'ENC onlyone\nQUIT\n' | timeout 10 "$VT" --quiet --synthetic 1 1 1 > "$TOUT/badenc.log" 2>&1
head -1 "$TOUT/badenc.log" | grep -q '^ERR ' || { echo "FAIL: bad ENC not rejected"; rc=1; }

# 3e. --quiet vs non-quiet: stderr presence.
printf 'ENC /dev/null %s/quiet_check.bin\nQUIT\n' "$TOUT" | timeout 10 "$VT" --quiet --synthetic 1 1 1 > /dev/null 2>"$TOUT/quiet_stderr.log"
[ ! -s "$TOUT/quiet_stderr.log" ] || { echo "FAIL: --quiet produced stderr"; rc=1; }

printf 'ENC /dev/null %s/noquiet_check.bin\nQUIT\n' "$TOUT" | timeout 10 "$VT" --synthetic 1 1 1 > /dev/null 2>"$TOUT/noquiet_stderr.log"
[ -s "$TOUT/noquiet_stderr.log" ] || { echo "FAIL: non-quiet produced no stderr"; rc=1; }

# 3f. Usage error: bad flag exits 2.
"$VT" --badopt > /dev/null 2>&1; [ $? = 2 ] || { echo "FAIL: bad option exit code"; rc=1; }

# 3g. Multiple ENC commands in one session.
printf 'ENC /dev/null %s/multi1.bin\nENC /dev/null %s/multi2.bin\nQUIT\n' "$TOUT" "$TOUT" | timeout 30 "$VT" --quiet --synthetic 2 2 4 > "$TOUT/multi.log" 2>&1
lines=$(grep -c '^OK ' "$TOUT/multi.log")
[ "$lines" = "2" ] || { echo "FAIL: multi-ENC got $lines OK lines (expected 2)"; rc=1; }

# ==== Mutation self-tests (each mutant must be caught) ====
echo "== mutation self-tests =="
mutant() {
  # mutant <name> <old> <new> [target]
  # Builds a mutated vision_tool and runs a battery of checks.
  # The mutant SURVIVES only if ALL checks pass (same as the reference).
  local name="$1" old="$2" new="$3" target="${4:-src/tools/vision_tool.cpp}"
  rm -rf "$TOUT/m"; mkdir -p "$TOUT/m"
  cp -r include src "$TOUT/m/"
  python3 - "$TOUT/m/$target" "$old" "$new" <<'PY' || { echo "mutant $name: pattern not found"; rc=1; return; }
import sys
p, old, new = sys.argv[1:4]
s = open(p).read()
if old not in s: sys.exit(1)
open(p, "w").write(s.replace(old, new, 1))
PY
  $CXX $F -I"$TOUT/m/include" "$TOUT/m/src/tools/vision_tool.cpp" -o "$TOUT/m/vt" 2>/dev/null || { echo "mutant $name: compile failed (killed)"; return; }
  local pass=1
  # Check A: ENC + QUIT with --quiet: stdout must have "OK 6 3 2 ", file 212 bytes SVE1 magic, stderr empty.
  printf 'ENC /dev/null %s/m/mut.bin\nQUIT\n' "$TOUT" | timeout 10 "$TOUT/m/vt" --quiet --synthetic 3 2 8 >"$TOUT/m/out.log" 2>"$TOUT/m/err.log"
  head -1 "$TOUT/m/out.log" | grep -qE '^OK 6 3 2 [0-9]+$' || pass=0
  [ -f "$TOUT/m/mut.bin" ] && [ "$(stat -c%s "$TOUT/m/mut.bin" 2>/dev/null || stat -f%z "$TOUT/m/mut.bin" 2>/dev/null)" = "212" ] || pass=0
  [ -f "$TOUT/m/mut.bin" ] && [ "$(xxd -l 4 -p "$TOUT/m/mut.bin" 2>/dev/null)" = "53564531" ] || pass=0
  [ ! -s "$TOUT/m/err.log" ] || pass=0
  # Check B: without --quiet, stderr must have "encoded".
  printf 'ENC /dev/null %s/m/mut2.bin\nQUIT\n' "$TOUT" | timeout 10 "$TOUT/m/vt" --synthetic 3 2 8 >/dev/null 2>"$TOUT/m/err2.log"
  grep -q "encoded" "$TOUT/m/err2.log" || pass=0
  # Check C: bad command must produce exactly "ERR unknown command".
  local badout; badout=$(printf 'BADCMD\nQUIT\n' | timeout 10 "$TOUT/m/vt" --quiet --synthetic 1 1 1 2>/dev/null)
  echo "$badout" | head -1 | grep -qF 'ERR unknown command' || pass=0
  # Check D: bad ENC (no output path) must produce exactly "ERR bad ENC line".
  local badenc; badenc=$(printf 'ENC onlyone\nQUIT\n' | timeout 10 "$TOUT/m/vt" --quiet --synthetic 1 1 1 2>/dev/null)
  echo "$badenc" | head -1 | grep -qF 'ERR bad ENC line' || pass=0
  # Check E: embedding data bytes 4..7 (second float) must be non-zero (0.5f = 0x3f000000).
  if [ -f "$TOUT/m/mut.bin" ]; then
    local datahex; datahex=$(xxd -s 24 -l 4 -p "$TOUT/m/mut.bin" 2>/dev/null | tr -d '\n')
    [ "$datahex" != "00000000" ] && [ "$datahex" != "" ] || pass=0
  fi
  if [ "$pass" = 1 ]; then echo "mutant $name SURVIVED"; rc=1; else echo "mutant $name killed"; fi
}
mutant quietflip 'if (g_quiet) return;' 'if (!g_quiet) return;'
mutant badprefix 'if (line.rfind("ENC ", 0) != 0)' 'if (false)'
mutant nocheck   'if (!c.ok) { reply(err_reply("bad ENC line")); continue; }' ''
mutant badgrid   'for (size_t i = 0; i < emb.size(); ++i) emb[i] = (float)(i % 251) * 0.5f;' 'for (size_t i = 0; i < emb.size(); ++i) emb[i] = 0.0f;'
mutant wrongtok  'reply(ok_reply(nx * ny, nx, ny, ms));' 'reply(ok_reply(nx * ny + 1, nx, ny, ms));'
mutant swapnxny  'reply(ok_reply(nx * ny, nx, ny, ms));' 'reply(ok_reply(nx * ny, ny, nx, ms));'

[ "$rc" = 0 ] && echo "ALL TESTS PASSED" || echo "TESTS FAILED"
exit $rc

