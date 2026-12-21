#!/bin/bash
# End-to-end run of the port on the model in $MODEL_DIR.  The kernel measures the rate from the
# "generated: ..." lines the process prints; this script does not write any tok/s line itself.
set -uo pipefail
MODEL_DIR="${MODEL_DIR:-/tmp/model}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT"
[ -d "$MODEL_DIR" ] || { echo "e2e: MODEL_DIR=$MODEL_DIR does not exist"; exit 2; }
{ compgen -G "$MODEL_DIR/*.gguf" || compgen -G "$MODEL_DIR/*.safetensors"; } >/dev/null || { echo "e2e: no .gguf or .safetensors weights in $MODEL_DIR"; exit 2; }
if [ -x build/generate_cli ]; then              # driver program linked with real model backend
  PROMPT=$(python3 -c "
s = 12345
ids = []
for i in range(512):
    s = (s * 1664525 + 1013904223) & 0xFFFFFFFF
    ids.append(1000 + ((s >> 8) % 100000))
print(','.join(map(str, ids)))
")
  build/generate_cli --model "$MODEL_DIR" --prompt-ids "$PROMPT" --max-new 64 --max-context 8192
  exit 0
fi
if [ -x build/generate_model ]; then            # a real model backend, when one exists, is built under this name
  exec build/generate_model --model "$MODEL_DIR" --bench
fi
echo "e2e: no real-model backend in this tree (only the synthetic generate backend)"
exit 3
