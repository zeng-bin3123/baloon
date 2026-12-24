// kern_ple.hpp - GPU half of the PLE block: S2/BF16/native key paths, grouped-norm key/query,
// signed-sqrt sigmoid gate, value broadcast, gnorm conv input, dilated causal conv, residual.
// Extended struct (unit u7fb2c42158) adds key-path fields and per-stage debug outputs.
#pragma once
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace baloon {
namespace kern {

struct PleWeights {
    // S2 canonical key path (default; used when key_bf16 and key_native are both null):
    const uint8_t*  key_codes       = nullptr;  // 2-bit codes: hc_dim * (n_embd/4) bytes
    const float*    key_scales      = nullptr;  // group-64 fp32 scales: hc_dim * (n_embd/64)
    // BF16 key path (overrides S2 when non-null):
    const uint16_t* key_bf16        = nullptr;  // bf16, hc_dim rows × n_embd cols
    // Native quantized key path (used when key_bf16 is null and key_native is non-null):
    const void*     key_native      = nullptr;  // quantized key data (type given by key_native_type)
    int             key_native_type = 0;        // GGML type id (42 = Q2_0 is the only supported)
    void*           key_native_q8   = nullptr;  // Q8_1 scratch: native_q8_1_bytes(n_embd) bytes
    // Value projection:
    const uint16_t* value_bf16      = nullptr;  // bf16, n_embd rows × n_embd cols
    // Per-stage RMS norm weights:
    const float*    key_norm        = nullptr;  // hc_dim (applied after key GEMV)
    const float*    query_norm      = nullptr;  // hc_dim (applied to hidden)
    const float*    conv_norm       = nullptr;  // hc_dim (applied to gated, → conv input)
    // Conv weights (tap k of channel c at index k + 4*c):
    const float*    conv_w          = nullptr;  // 4 * hc_dim
    // Legacy fields kept for backward compatibility:
    const float*    norm_w          = nullptr;
    const uint16_t* gate_w          = nullptr;
    const uint16_t* proj_w          = nullptr;
};

struct PleOut {
    float* result     = nullptr;  // hc_dim final results (main output; may alias hidden exactly)
    float* key        = nullptr;  // hc_dim gnorm'd key (optional debug output)
    float* value      = nullptr;  // n_embd value projection (optional debug output)
    float* gate       = nullptr;  // hc gate values (optional)
    float* gated      = nullptr;  // hc_dim gated value = value[d] * gate[c] (optional)
    float* normalized = nullptr;  // hc_dim gnorm'd gated (conv input, optional)
    float* conv       = nullptr;  // hc_dim dilated conv output (optional)
    // Legacy field (alias for result in callers that use the old API):
    float* out        = nullptr;
};

// True when a CUDA device is usable for the block.
bool ple_block_available();
// Bytes of the caller-owned scratch workspace.
// = 4*(5*hc_dim + n_embd + hc) + native_q8_1_bytes(n_embd) + 2*n_embd
size_t ple_block_scratch_bytes();

// PLE block: computes key (via chosen path), gnorm-key, query=gnorm(hidden), gate,
// value=proj(emb), gated, normalized=gnorm(gated), dilated_conv, result=hidden+gated+silu(conv).
// emb: n_embd embedding; hidden: hc_dim residual; hist: NG_HIST * hc_dim history (read-only).
// scratch: ple_block_scratch_bytes() bytes, disjoint from every other buffer.
// result may alias hidden exactly; all non-null outputs must be disjoint from scratch.
cudaError_t ple_block(const PleWeights& w, const float* emb, const float* hidden,
                      const float* hist, const PleOut& out, void* scratch, cudaStream_t s);

// Shift every channel column left by one and append new_row[c] (row-fastest layout).
cudaError_t ple_history_advance(float* history, const float* new_row, cudaStream_t stream);

// Projection consumes bf16-rounded activations (true) or the float activations (false, default).
void ple_set_native_bf16(bool on);
// Residual add of `hidden` is done inside the block (true) or left to the caller (false, default).
void ple_set_native_postops(bool on);
bool ple_native_postops_enabled();

}  // namespace kern
}  // namespace baloon
