#!/bin/bash
# Integration unit uintegration0f8b5d4938ac (the qwen3.5 MoE checkpoint on the port): builds into $BALOON_BUILD_DIR
# (default build/u0f8b) (1) every model part's object - src/model/qwen35_{weights,gdn,attn,moe}.cu - with the corex
# toolchain, and (2) the attn part's device self-test qwen35_attn_selftest (QWEN35_ATTN_SELFTEST), linked with the ported
# kernels it launches. Exits 0 only if everything builds.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
COREX=/usr/local/corex
CLANG="$COREX/bin/clang++"
[ -x "$CLANG" ] || { echo "corex toolchain missing at $CLANG"; exit 2; }
OUT="${BALOON_BUILD_DIR:-$ROOT/build/u0f8b}"
OBJ="$OUT/.obj"
rm -rf "$OBJ"; mkdir -p "$OBJ"
CUFLAGS="-x cuda --cuda-gpu-arch=ivcore10 --cuda-path=$COREX -std=c++17 -D__ILUVATAR__ -I$COREX/include -Isrc -Isrc/cu -Isrc/model -Iinclude -O2"
LIBS="-rdynamic -L$COREX/lib64 -lcudart -lpthread"
cuobj() { local f="$1" o="$2"; shift 2; echo "[cuda] $f $*"; "$CLANG" $CUFLAGS "$@" -c "$f" -o "$o"; }

echo "== model parts =="
for p in weights gdn attn moe; do
  f="src/model/qwen35_$p.cu"
  [ -f "$f" ] || { echo "missing $f"; exit 1; }
  cuobj "$f" "$OBJ/q35_$p.o"
done

echo "== attn part: ported kernels it launches =="
# bf16_gemv_fp32_mmvf (q/k/v/o projections), rms_norm_weighted / add_inplace / f32_to_bf16_bulk, kv_append + qsa_attend +
# qsa_gate_apply_f32, attn_chunk + attn_merge (beyond qsa_attend's width), dequant_f32 (bf16 round trip)
cuobj src/kernels/gpu/bf16_native.cu "$OBJ/kg_bf16.o" -Isrc/kernels/gpu
cuobj src/kernels/gpu/ew_ops.cu "$OBJ/kg_ew.o" -Isrc/kernels/gpu
cuobj src/kernels/gpu/rope_core.cu "$OBJ/kg_rope.o" -Isrc/kernels/gpu
cuobj src/ilu_qsa_step.cu "$OBJ/ilu_qsa.o"
cuobj src/kernels/cuda/qsa_decode_attn.cu "$OBJ/qsa_attn.o"
cuobj src/cu/dequant_bf16.cu "$OBJ/cu_dequant_bf16.o"

echo "== attn part: device self-test =="
cuobj src/model/qwen35_attn.cu "$OBJ/q35_attn_selftest.o" -DQWEN35_ATTN_SELFTEST
echo "[link] $OUT/qwen35_attn_selftest"
"$CLANG" "$OBJ/q35_attn_selftest.o" "$OBJ/kg_bf16.o" "$OBJ/kg_ew.o" "$OBJ/kg_rope.o" "$OBJ/ilu_qsa.o" "$OBJ/qsa_attn.o" \
         "$OBJ/cu_dequant_bf16.o" -o "$OUT/qwen35_attn_selftest" $LIBS
echo "BUILD OK"
