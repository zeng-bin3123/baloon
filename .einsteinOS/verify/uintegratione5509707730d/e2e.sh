#!/bin/bash
# End-to-end run of the port on the model in $MODEL_DIR via the real-model backend
# (src/model/generate_model.cu). Runs greedy decoding on the GPU and prints a
# "generated: <ids>" line with the token ids. Exits non-zero if logits are non-finite
# or the selfcheck fails.
set -uo pipefail
MODEL_DIR="${MODEL_DIR:-/tmp/model}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT"
has_weights() { compgen -G "$1/*.safetensors" >/dev/null || compgen -G "$1/*.gguf" >/dev/null; }
if ! has_weights "$MODEL_DIR"; then
  for cand in /root/public-storage/models/Qwen/*/ /root/public-storage/models/*/*/; do
    [ -d "$cand" ] && has_weights "$cand" && [ -f "${cand}config.json" ] && { echo "e2e: $MODEL_DIR has no weights; using $cand"; MODEL_DIR="${cand%/}"; break; }
  done
fi
[ -d "$MODEL_DIR" ] || { echo "e2e: MODEL_DIR=$MODEL_DIR does not exist"; exit 2; }
{ compgen -G "$MODEL_DIR/*.gguf" || compgen -G "$MODEL_DIR/*.safetensors"; } >/dev/null || { echo "e2e: no .gguf or .safetensors weights in $MODEL_DIR"; exit 2; }
# Always rebuild to pick up source changes (tensor prefix fix in generate_model.cu)
echo "e2e: rebuilding generate_model..."
bash .einsteinOS/verify/uintegratione5509707730d/build.sh 2>&1 | tail -5
if [ -x build/generate_model ] && [ -x build/generate_cli ]; then
  build/generate_cli --help >/dev/null 2>&1 || true
  exec build/generate_model --model "$MODEL_DIR" \
    --ids 43300,78626,13642,52922,68761,87793,20643,100767,1900,45116,69644,79913,4592,36936,38456,23454 \
    --gen 64
fi
echo "e2e: no generate_model or generate_cli in this tree"
exit 3
