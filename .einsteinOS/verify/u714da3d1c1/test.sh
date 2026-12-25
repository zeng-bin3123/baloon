#!/bin/bash
# Unit u714da3d1c1: the CPU test (AVX2 Q2_0 fallback, native_fmt) and the GPU parity test on the first usable GPU
# (it opens /dev/iluvatarN through the CUDA runtime).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
export LD_LIBRARY_PATH="/usr/local/corex/lib64:${LD_LIBRARY_PATH:-}"
for b in u714_cpu_test u714_gpu_parity; do [ -x "build/$b" ] || { echo "build/$b missing: run build.sh first"; exit 2; }; done
echo "== CPU =="
./build/u714_cpu_test
echo "== GPU =="
DEV="${EINSTEINOS_GPUS:-${CUDA_VISIBLE_DEVICES:-0}}"
CUDA_VISIBLE_DEVICES="${DEV%%,*}" ./build/u714_gpu_parity
