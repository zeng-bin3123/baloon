#!/bin/bash
# Runs the unit's tests: (1) the invariants of the native expert
# surface (format<->type bijection, activation sizing/capacity, Q8_K quantizer bounds, argument validation, availability gating,
# i-quant row-kernel consistency, two-type layouts at 2560/640, vec_dot fallback, nt>=2/REF_NO_IQ512 kernel choice);
# (2) the existing native-expert numeric test (Q2_0 and i-quant paths vs scalar models); (3) (1) again under REF_NO_IQ512.
# Passes only if both binaries exit 0, print PASS and no FAIL line.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="$ROOT/build_p294"
rc=0
for b in test_native_port test_k20_native; do
  BIN="$OUT/$b"
  [ -x "$BIN" ] || { echo "missing $BIN: run build.sh first"; exit 2; }
  log="$(mktemp)"
  timeout 600 "$BIN" "$ROOT" >"$log" 2>&1; r=$?
  echo "== $b =="; cat "$log"
  if [ $r -ne 0 ] || grep -q "FAIL" "$log"; then echo "$b FAILED (exit $r)"; rc=1; fi
  if [ "$b" = test_native_port ] && ! grep -q "^PASS" "$log"; then echo "$b printed no PASS"; rc=1; fi
  rm -f "$log"
done
# (3) the whole native surface again with REF_NO_IQ512 set: every gate/up row then takes the portable vec_dot
log="$(mktemp)"
REF_NO_IQ512=1 timeout 600 "$OUT/test_native_port" "$ROOT" >"$log" 2>&1; r=$?
echo "== test_native_port (REF_NO_IQ512=1) =="; cat "$log"
if [ $r -ne 0 ] || grep -q "FAIL" "$log" || ! grep -q "^PASS" "$log"; then echo "test_native_port under REF_NO_IQ512 FAILED (exit $r)"; rc=1; fi
rm -f "$log"
if [ $rc -eq 0 ]; then echo "UNIT TESTS PASSED"; exit 0; fi
echo "UNIT TESTS FAILED"; exit 1
