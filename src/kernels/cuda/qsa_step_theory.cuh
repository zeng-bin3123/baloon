// qsa_step_theory.cuh — compile-time guards for the invariants proved in
// QsaCacheIndexerAttention.lean and QsaDecodeAttnSplitK.lean (unit u71ef63b603).
//
// § QsaCacheIndexerAttention (qsa.cu)
// pickWidth_prod_cap:   selWidth(kTopK=2048, r=kBlockR=4, n) ≤ 2051 = kMaxWidth
// prefixCount_weakly_increasing: monotone block reduction used in topk_512
// stepFill deriveBuf:   n_kv=pos+1, n_bid=n_kv/r, width=min(n_kv,kTopK+kBlockR-1)
// sorted key monotone:  order_key -0≡+0, NaN→0 (below every finite key)
// relu_per_head:        relu applied PER indexer head, not on the sum
// pooling order-fixed:  rounding is not associative; pool in CELL order on both sides
//
// § QsaDecodeAttnSplitK (qsa_decode_attn.cu)
// geometry_consts:      G=12 query heads/KV head, WARPS=8, THREADS=HD=256
// merge identity:       Σ_c l_c·exp(m_c−M) = Σ_i exp(s_i−M) (split-K = single softmax)
// scratch_layout_fits:  numTiles*nHead*(HD+2)+64 floats hold acc+m+l
#pragma once
#include "baloon/qsa_step_kernels.hpp"
#include "baloon/decode_attn_kernels.hpp"

namespace baloon {
namespace qsa_theory {

// pickWidth_prod_cap: the maximum selection width is kTopK + kBlockR - 1.
static_assert(qsa_step::kMaxWidth == qsa_step::kTopK + qsa_step::kBlockR - 1,
    "pickWidth_prod_cap: kMaxWidth must equal kTopK + kBlockR - 1 (Lean: pickWidth 2048 4 n <= 2051)");

// stepFill block-size constant: production r=4 (kBlockR).
static_assert(qsa_step::kBlockR == 4,
    "deriveBuf: production block size r must be 4 (Lean: pickWidth 2048 4 n <= 2051)");

// stepFill topK constant: production top-k is 2048.
static_assert(qsa_step::kTopK == 2048,
    "deriveBuf: production top-k must be 2048");

// geometry_consts: the split-K kernel runs G=12 query heads per KV head.
static_assert(attn_kernels::kG == 12,
    "geometry_consts: G must equal 24/2=12 (Lean: G = 24 / 2)");

// geometry_consts: THREADS=HD=256 so each thread owns exactly one dimension.
static_assert(attn_kernels::kHD == 256,
    "geometry_consts: HD must be 256 (Lean: THREADS = HD)");

// geometry_consts: CHUNK=64 cells per split-K tile.
static_assert(attn_kernels::kChunk == 64,
    "geometry_consts: CHUNK must be 64 (Lean: kTile = 64)");

} // namespace qsa_theory
} // namespace baloon
