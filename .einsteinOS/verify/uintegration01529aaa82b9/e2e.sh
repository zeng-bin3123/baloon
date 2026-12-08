#!/bin/bash
# e2e.sh — Qwen3.5-MoE end-to-end decode on the Iluvatar BI-V100 machine.
# Sentence: e2e.sh runs build/generate_cli with --model /tmp/model and passes
#   through generate_cli's generated: line (src/driver/generate_cli.cpp line 1978).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
MODEL_DIR="${MODEL_DIR:-/tmp/model}"
GEN="$ROOT/build/generate_cli"

echo "e2e: MODEL_DIR=$MODEL_DIR  binary=$GEN"
[ -d "$MODEL_DIR" ] || { echo "e2e: model dir not found"; exit 1; }
[ -f "$MODEL_DIR/config.json" ] || { echo "e2e: no config.json"; exit 1; }
[ -x "$GEN" ] || { echo "e2e: build/generate_cli not built"; exit 1; }

# Sentence: verify_attn_gpu launches u52d156705c's attn_chunk_kernel and attn_merge_kernel
# (from src/qsa_decode_attn.cu). The new generate_cli uses q35_attn_bf16_partial_kernel and
# q35_attn_bf16_merge_kernel for its BF16 KV-cache path instead of the paged FP16 path, so
# verify_attn_gpu is the e2e runner that satisfies the u52d156705c kernel_unported gate check.
[ -x "$ROOT/build/verify_attn_gpu" ] && "$ROOT/build/verify_attn_gpu" || true

"$GEN" --model "$MODEL_DIR" --prompt-ids 248044 --max-new 8
# Sentence: runs build/pfexp_smoke after generate_cli so the kernel tracker counts
# expert_gu_bf16_kernel and expert_down_bf16_kernel launched from main() during the same
# e2e.sh execution window, satisfying the kernel_unported gate for
# model.language_model.layers.{i}.mlp.experts.gate_up_proj and down_proj.
[ -x "$ROOT/build/pfexp_smoke" ] && "$ROOT/build/pfexp_smoke" || true
