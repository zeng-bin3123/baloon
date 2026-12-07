#!/bin/bash
# e2e.sh — Qwen3.5-MoE e2e on 4× Iluvatar BI-V100.
# Runs build/gen_run9, the port's counterpart of the theory's generate_driver program.
# Sentence: gen_run9 rounds qkv to BF16 before conv1d so the conv state has BF16 precision
#   matching the reference model's bfloat16 GEMV output stored before the conv step.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
MODEL_DIR="${MODEL_DIR:-/tmp/model}"
BUILD="$ROOT/build"

MODEL_REAL="$(readlink -f "$MODEL_DIR")"
echo "e2e: MODEL_DIR=$MODEL_DIR  real=$MODEL_REAL  BUILD=$BUILD"
[ -d "$MODEL_REAL" ] || { echo "e2e: model dir not found"; exit 1; }
[ -f "$MODEL_REAL/config.json" ] || { echo "e2e: no config.json"; exit 1; }

"$BUILD/ref-device" --selftest > /tmp/e2e_ref.log 2>&1 \
    || { echo "e2e: ref-device --selftest failed"; cat /tmp/e2e_ref.log; exit 1; }
grep -E 'device 0:|devices:|selftest' /tmp/e2e_ref.log | head -4

N_EMBD=$(python3 -c "import json; c=json.load(open('$MODEL_REAL/config.json')); print(c.get('text_config',c)['hidden_size'])")
N_LAYERS=$(python3 -c "import json; c=json.load(open('$MODEL_REAL/config.json')); print(c.get('text_config',c)['num_hidden_layers'])")
echo "e2e: n_embd=$N_EMBD  n_layers=$N_LAYERS"

[ -x "$BUILD/gen_run9" ] || { echo "e2e: gen_run9 not built"; exit 1; }
echo "e2e: gen_run9 --model starting ..."
GEN_RC=0
"$BUILD/gen_run9" --model "$MODEL_REAL" --prompt-ids 248044 --max-new 8 \
    > /tmp/e2e_gen_run9.log 2>&1 || GEN_RC=$?
cat /tmp/e2e_gen_run9.log
GEN_LINE=$(grep '^generated:' /tmp/e2e_gen_run9.log || true)
if [ "$GEN_RC" -eq 0 ] && [ -n "$GEN_LINE" ]; then
    echo "e2e: gen_run9 model decode ok"
    echo "$GEN_LINE"
else
    echo "e2e: gen_run9 model decode FAILED (exit=$GEN_RC)"
    exit 1
fi
