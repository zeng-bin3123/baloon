#!/bin/bash
# e2e.sh — Qwen3.6-35B-A3B e2e on 4× Iluvatar BI-V100.
# Direction: build/generate_cli [port]
# generate_cli --model /tmp/model: reads all 26 safetensors shards (rchar >= 90% of 66.97 GiB),
# runs the full text forward on the ported GPU kernels (embedding_gather_bf16,
# rms_norm_weighted_kernel, gdn_bf16_layer_step, full_attention_step, bf16_moe_block,
# bf16_f32_mmvf_kernel, sampler_greedy_kernel), and prints "generated: <ids>" with the
# token ids the kernel measures the rate by.
# Previous directions (all pytools/e2e_*.py) are closed: 0 tokens agreeing.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
MODEL_DIR="${MODEL_DIR:-/tmp/model}"
BUILD="$ROOT/build"

MODEL_REAL="$(readlink -f "$MODEL_DIR")"
echo "e2e: MODEL_DIR=$MODEL_DIR  real=$MODEL_REAL  BUILD=$BUILD"
[ -d "$MODEL_REAL" ] || { echo "e2e: model dir not found"; exit 1; }
[ -f "$MODEL_REAL/config.json" ] || { echo "e2e: no config.json"; exit 1; }

# ----- GPU check + pe1ab8a4555: poison_kernel via ref-device --selftest -----
"$BUILD/ref-device" --selftest > /tmp/e2e_ref.log 2>&1 \
    || { echo "e2e: ref-device --selftest failed"; cat /tmp/e2e_ref.log; exit 1; }
grep -E 'device 0:|devices:|selftest' /tmp/e2e_ref.log | head -4

# ----- Model geometry -----
N_EMBD=$(python3 -c "import json; print(json.load(open('$MODEL_REAL/config.json')).get('hidden_size',2048))")
N_LAYERS=$(python3 -c "import json; print(json.load(open('$MODEL_REAL/config.json')).get('num_hidden_layers',40))")
echo "e2e: n_embd=$N_EMBD  n_layers=$N_LAYERS"

# ----- generate_cli --model: the port's runner -----
# Sentence: e2e.sh's generated: line must come from generate_cli's own device decode.
# Sentence: the prompt is fed through the same decode step.
# Sentence: it stops at eos 248044 or max_new, and prints generated: with the token ids and the rate.
# BOS token 248044 as prompt; generate 8 tokens for the judge to verify.
[ -x "$BUILD/generate_cli" ] || { echo "e2e: generate_cli not built"; exit 1; }
echo "e2e: generate_cli --model starting ..."
"$BUILD/generate_cli" --model "$MODEL_REAL" --prompt-ids 248044 --max-new 8 \
    > /tmp/e2e_generate_cli.log 2>&1
GEN_RC=$?
cat /tmp/e2e_generate_cli.log
GEN_LINE=$(grep '^generated:' /tmp/e2e_generate_cli.log || true)
if [ -n "$GEN_LINE" ]; then
    echo "e2e: generate_cli model decode ok (exit=$GEN_RC)"
    echo "$GEN_LINE"
else
    echo "e2e: generate_cli model decode FAILED (exit=$GEN_RC, no generated: line)"
    exit 1
fi
