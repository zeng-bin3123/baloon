#!/bin/bash
# Unit uc6b177ad17: runs build/test_uc6b on the first usable GPU (it opens /dev/iluvatarN through the CUDA runtime).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
export LD_LIBRARY_PATH="/usr/local/corex/lib64:${LD_LIBRARY_PATH:-}"
[ -x build/test_uc6b ] || { echo "build/test_uc6b missing: run build.sh first"; exit 2; }
DEV="${EINSTEINOS_GPUS:-${CUDA_VISIBLE_DEVICES:-0}}"
CUDA_VISIBLE_DEVICES="${DEV%%,*}" ./build/test_uc6b
