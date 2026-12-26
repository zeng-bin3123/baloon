#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
export LD_LIBRARY_PATH="/usr/local/corex/lib64:${LD_LIBRARY_PATH:-}"
[ -x "build/rope_neox_parity" ] || { echo "build/rope_neox_parity missing"; exit 2; }
DEV="${EINSTEINOS_GPUS:-${CUDA_VISIBLE_DEVICES:-0}}"
CUDA_VISIBLE_DEVICES="${DEV%%,*}" ./build/rope_neox_parity
