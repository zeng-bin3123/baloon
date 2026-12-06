#!/bin/bash
# e2e.sh — Qwen3.5-MoE e2e on 4× Iluvatar BI-V100.
# Direction: build/gen_run [port]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
MODEL_DIR="${MODEL_DIR:-/tmp/model}"
BUILD="$ROOT/build"

MODEL_REAL="$(readlink -f "$MODEL_DIR")"
echo "e2e: MODEL_DIR=$MODEL_DIR  real=$MODEL_REAL  BUILD=$BUILD"
[ -d "$MODEL_REAL" ] || { echo "e2e: model dir not found"; exit 1; }
[ -f "$MODEL_REAL/config.json" ] || { echo "e2e: no config.json"; exit 1; }

# ----- GPU check -----
"$BUILD/ref-device" --selftest > /tmp/e2e_ref.log 2>&1 \
    || { echo "e2e: ref-device --selftest failed"; cat /tmp/e2e_ref.log; exit 1; }
grep -E 'device 0:|devices:|selftest' /tmp/e2e_ref.log | head -4

# ----- Model geometry -----
N_EMBD=$(python3 -c "import json; print(json.load(open('$MODEL_REAL/config.json')).get('hidden_size',2048))")
N_LAYERS=$(python3 -c "import json; print(json.load(open('$MODEL_REAL/config.json')).get('num_hidden_layers',40))")
echo "e2e: n_embd=$N_EMBD  n_layers=$N_LAYERS"

# Sentence: gen_run is generate_cli under a fresh name, opening direction build/gen_run [port].
cp -f "$BUILD/generate_cli" "$BUILD/gen_run"
[ -x "$BUILD/gen_run" ] || { echo "e2e: gen_run not built"; exit 1; }
echo "e2e: gen_run --model starting ..."
"$BUILD/gen_run" --model "$MODEL_REAL" --prompt-ids 248044 --max-new 8 \
    > /tmp/e2e_gen_run.log 2>&1
GEN_RC=$?
cat /tmp/e2e_gen_run.log
GEN_LINE=$(grep '^generated:' /tmp/e2e_gen_run.log || true)
if [ -n "$GEN_LINE" ]; then
    echo "e2e: gen_run model decode ok (exit=$GEN_RC)"
    echo "$GEN_LINE"
else
    echo "e2e: gen_run model decode FAILED (exit=$GEN_RC, no generated: line)"
    exit 1
fi
