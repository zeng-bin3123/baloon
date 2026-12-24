#!/bin/bash
# Unit u127587a7be test: run the QSA cache-step GPU test suite on a real device.
# The binary opens /dev/iluvatar* or /dev/nvidia* devices to exercise qsa_select
# (block_scores_kernel, block_topk_kernel, order_key) and native_qsa_score
# (score_kernel with TileA/B/C, Span validation) end-to-end.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
export LD_LIBRARY_PATH="/usr/local/corex/lib64:${LD_LIBRARY_PATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${EINSTEINOS_GPUS:-0}}"
rc=0

echo "== GPU test =="
BIN="$ROOT/build/test_u127587a7be"
[ -x "$BIN" ] || { echo "$BIN missing (run build.sh)"; rc=1; }
if [ -x "$BIN" ]; then
    timeout 600 "$BIN" > /tmp/u127587a7be.log 2>&1; r=$?
    tail -6 /tmp/u127587a7be.log
    if [ $r -ne 0 ]; then echo "FAIL test_u127587a7be (exit $r)"; rc=1; fi
fi
[ $rc -eq 0 ] && echo "ALL U127587A7BE TESTS PASSED" || echo "U127587A7BE TESTS FAILED"
exit $rc
