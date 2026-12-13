#!/bin/bash
# Runs the unit's test: the invariants of the kernel math
# (bf16 rounding, RoPE/M-RoPE, KV-Q8 sizing, GEMV equivalences, GDN, gated residual, QSA select, router, MoE combine, IQ4,
# native switches, QSA attention pools). Passes only if the binary exits 0, prints PASS and no FAIL line.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
BIN="$ROOT/build_p5a6/test_kernels_port"
[ -x "$BIN" ] || { echo "missing $BIN: run build.sh first"; exit 2; }
log="$(mktemp)"
timeout 600 "$BIN" "$ROOT" >"$log" 2>&1; r=$?
cat "$log"
if [ $r -eq 0 ] && grep -q "^PASS" "$log" && ! grep -q "FAIL" "$log"; then echo "UNIT TESTS PASSED"; rm -f "$log"; exit 0; fi
echo "UNIT TESTS FAILED (exit $r)"; rm -f "$log"; exit 1
