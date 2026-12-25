#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/../../.."
export CUDA_VISIBLE_DEVICES="${EINSTEINOS_GPUS:-0,1,2,3}"
./build/uad/uad_parity
echo "test.sh: OK"
