#!/bin/bash
# build_generate_cli.sh - builds ONLY generate_cli (the real-model driver) without
# compiling the full project or any integration-test binaries.  This is the driver
# part's scope: parse prompt ids, load /tmp/model, run forward once per token,
# print "generated:" ids.  Exit 0 on success, non-zero on any build failure.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
COREX=/usr/local/corex
CLANG="$COREX/bin/clang++"
[ -x "$CLANG" ] || { echo "corex toolchain missing at $CLANG"; exit 2; }

OUT="${BALOON_BUILD_DIR:-$ROOT/build}"
mkdir -p "$OUT"
OBJ="$OUT/.obj_gcli"; mkdir -p "$OBJ"

HFLAGS="-std=c++17 -O2 -Wall -Wextra -ffp-contract=off -pthread -Iinclude -Itests/k39_integration -Itests/k60_integration"
CUFLAGS="-x cuda --cuda-gpu-arch=ivcore10 --cuda-path=$COREX -std=c++17 -D__ILUVATAR__ -I$COREX/include -Isrc -Isrc/cu -Itests -Itests/pk_unit3 -Iinclude -Itests/k39_integration -Itests/k60_integration -O2"
LIBS="-rdynamic -L$COREX/lib64 -lcudart -lpthread"

cuobj() { local f="$1" o="$2"; shift 2; echo "[cuda] $f"; "$CLANG" $CUFLAGS "$@" -c "$f" -o "$o"; }
link()  { local o="$1"; shift; echo "[link] $o"; "$CLANG" "$@" -o "$o" $LIBS; }

# src/kernels/gpu/*.cu  — the full KG library that generate_cli is linked against; compiled in parallel
KG=""
pids=(); outs=()
for f in src/kernels/gpu/*.cu; do
    o="$OBJ/kg__$(basename "$f").o"
    echo "[cuda] $f"
    "$CLANG" $CUFLAGS -Isrc/kernels/gpu -c "$f" -o "$o" &
    pids+=($!); outs+=("$o"); KG="$KG $o"
done
cuobj src/native_flash_attn.cu "$OBJ/native_flash_attn.o" &
pids+=($!); outs+=("$OBJ/native_flash_attn.o"); KG="$KG $OBJ/native_flash_attn.o"
for pid in "${pids[@]}"; do wait "$pid" || { echo "parallel KG build failed"; exit 1; }; done

# GDN preprocessing and step kernels
GDN_K=""
for f in src/kernels/cuda/ilu_native_gdn_pre.cu src/kernels/cuda/ix_gdn_port.cu src/kernels/cuda/ilu_native_gdn.cu; do
    [ -f "$f" ] || continue; o="$OBJ/gdnk__$(basename "$f").o"; cuobj "$f" "$o"; GDN_K="$GDN_K $o"
done

# QSA decode attention and step kernels
QSA_K=""
cuobj src/kernels/cuda/qsa_decode_attn.cu "$OBJ/qsak__qsa_decode_attn.o"; QSA_K="$QSA_K $OBJ/qsak__qsa_decode_attn.o"
cuobj src/ilu_qsa_step.cu                 "$OBJ/qsak__ilu_qsa_step.o";    QSA_K="$QSA_K $OBJ/qsak__ilu_qsa_step.o"

# qwen35 model components (weights, GDN, full-attention, MoE)
Q35=""
for f in src/model/qwen35_weights.cu src/model/qwen35_gdn.cu src/model/qwen35_attn.cu src/model/qwen35_moe.cu; do
    o="$OBJ/q35__$(basename "$f").o"; cuobj "$f" "$o" -Isrc/model; Q35="$Q35 $o"
done

# model_weights.cu  — verify_config / weight_file_count / load_text_weights
MW=""
if [ -f src/model/model_weights.cu ]; then
    cuobj src/model/model_weights.cu "$OBJ/model_weights.o"; MW="$OBJ/model_weights.o"
fi

# prefill kernels (swiglu_pair_kernel for MoE and GDN gates)
cuobj src/prefill/kernels.cu              "$OBJ/pk_kernels.o"
# grouped-expert kernels (swiglu_kernel for routed experts)
cuobj src/kernels/cuda/s2_expert_grouped.cu "$OBJ/s2_grouped.o"
# sampler (greedy argmax)
cuobj src/cu/sampler.cu                   "$OBJ/cu_sampler.o"
# the port backend
cuobj src/model/generate_model_port.cu   "$OBJ/genmodel_port.o" -Isrc/model

# dequant BF16 (required by generate_model_port)
cuobj src/cu/dequant_bf16.cu             "$OBJ/cu__dequant_bf16.cu.o"

# generate_cli: parse prompt ids, load the model, call forward once per token, print "generated:"
if [ -f include/baloon/generate_model.hpp ]; then
    "$CLANG" $HFLAGS -DBALOON_HAS_REAL_MODEL -c src/driver/generate_cli.cpp -o "$OBJ/generate_cli.o"
    # model_weights.cu embeds qwen35_weights.cu; drop the separate object unless BALOON_Q35W_DEF is defined
    grep -q BALOON_Q35W_DEF src/model/qwen35_weights.cu || Q35="${Q35/$OBJ\/q35__qwen35_weights.cu.o/}"
    # native_flash_attn.o is already in KG; remove the duplicate before the link
    KG="${KG/ $OBJ\/native_flash_attn.o/}"
    link "$OUT/generate_cli" "$OBJ/generate_cli.o" "$OBJ/genmodel_port.o" $Q35 $KG $GDN_K $QSA_K \
         "$OBJ/native_flash_attn.o" "$OBJ/cu_sampler.o" "$OBJ/cu__dequant_bf16.cu.o" \
         "$OBJ/pk_kernels.o" "$OBJ/s2_grouped.o" $MW
    echo "build_generate_cli: generate_cli ready at $OUT/generate_cli"
else
    echo "build_generate_cli: include/baloon/generate_model.hpp missing"
    exit 1
fi
