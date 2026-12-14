#!/bin/bash
# End-to-end run of the port on the model in $MODEL_DIR through the generate driver: build/generate_cli (built by build.sh
# with -DBALOON_REAL_MODEL and every .cu of src/model) loads the HF safetensors checkpoint, prefills the prompt token ids,
# picks each next token with sampler_greedy_kernel over the lm_head logits and prints the `generated:` token ids plus
# "prefill: X tok/s" and "decode: Y tok/s". It exits non-zero without printing rates on a load failure or non-finite logits.
set -uo pipefail
MODEL_DIR="${MODEL_DIR:-/tmp/model}"
PROMPT_IDS="${PROMPT_IDS:-}"          # comma-separated token ids; default below
MAX_NEW="${MAX_NEW:-64}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT"
[ -d "$MODEL_DIR" ] || { echo "e2e: MODEL_DIR=$MODEL_DIR does not exist"; exit 2; }
[ -f "$MODEL_DIR/config.json" ] || { echo "e2e: no config.json in $MODEL_DIR"; exit 2; }
compgen -G "$MODEL_DIR/*.safetensors" >/dev/null || { echo "e2e: no .safetensors weights in $MODEL_DIR"; exit 2; }
[ -x build/generate_cli ] || { echo "e2e: build/generate_cli missing: run build.sh first"; exit 3; }
if [ -z "$PROMPT_IDS" ]; then
  # a fixed 64-token prompt of ordinary-text ids (deterministic LCG over [1000, 101000), the same rule the model bench used)
  PROMPT_IDS="$(awk 'BEGIN{s=12345; for(i=0;i<64;i++){s=(s*1664525+1013904223)%4294967296; printf "%s%d",(i?",":""),1000+int(s/256)%100000}}')"
fi
exec build/generate_cli --model "$MODEL_DIR" --prompt-ids "$PROMPT_IDS" --max-new "$MAX_NEW" --max-context 8192
