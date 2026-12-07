// ew_ops_bf16w_detail.cuh — included from ew_ops.cu inside namespace baloon::kg, after rms_norm_weighted.
// Defines no kernel. Every decoder RMSNorm launches pcd027bc02f's rms_norm_weighted_kernel
// (const float*, const float*, float*, int, float) through rms_norm_weighted, with f32 weights that are the
// direct scale factors loaded kRaw (Qwen3.5-MoE stores them as direct scales, not zero-centred offsets),
// eps 1e-6, into a separate output buffer.  rms_norm_weighted_kernel computes y = x * rms_inv * w directly.

// ---- decoder RMSNorm over hidden 2048, eps 1e-6 ----------------------------------------------------------------------------
// input_layernorm, post_attention_layernorm and model.language_model.norm: norm_w is the f32 direct scale; xn must not alias x.
constexpr int kNormEmbedHidden = 2048;
constexpr float kNormEmbedEps = 1e-6f;
cudaError_t decoder_rms_norm(const float* x, const float* norm_w, float* xn, int rows, cudaStream_t s) {
    if (!x || !norm_w || !xn || rows <= 0 || x == xn) return cudaErrorInvalidValue;
    return rms_norm_weighted(x, norm_w, xn, rows, kNormEmbedHidden, kNormEmbedEps, s);
}

// ---- untied lm_head, f32 logits, greedy pick ------------------------------------------------------------------
// logits = lm_head.weight [vocab, hidden] (BF16, its own tensor, not the embedding) · h, in f32 on the device; the logits
// are copied to logits_host (vocab floats, caller-owned) and the token is their argmax, ties to the lowest index and NaN
// never winning (the rule of the ported greedy sampler). Synchronizes `s`. token gets -1 only if every logit is NaN.
cudaError_t lm_head_greedy(const uint16_t* lm_head_w, const float* h, float* logits, float* logits_host, long long vocab,
                           long long hidden, int32_t* token, cudaStream_t s) {
    if (vocab <= 0 || hidden <= 0 || !lm_head_w || !h || !logits || !logits_host || !token) return cudaErrorInvalidValue;
    cudaError_t e = bf16_gemv_fp32_mmvf(lm_head_w, h, logits, vocab, hidden, s);
    if (e == cudaSuccess) e = cudaMemcpyAsync(logits_host, logits, (size_t)vocab * sizeof(float), cudaMemcpyDeviceToHost, s);
    if (e == cudaSuccess) e = cudaStreamSynchronize(s);
    if (e != cudaSuccess) return e;
    long long best = -1;
    for (long long i = 0; i < vocab; ++i) {
        const float v = logits_host[i];
        if (v != v) continue;
        if (best < 0 || v > logits_host[best]) best = i;
    }
    *token = (int32_t)best;
    return cudaSuccess;
}

// ---- residual layout of a decoder layer -----------------------------------------------------------------------
// h = x + mixer(norm_in(x)); out = h + moe(norm_post(h)). The residual stream x [rows, cols] is never normalized in place:
//   decoder_pre_norm(x, input_layernorm, xn)                         -> xn = norm_in(x), the mixer's input
//   decoder_residual_norm(x, mixer_out, post_attention_layernorm, xn) -> x = h = x + mixer_out; xn = norm_post(h), the MoE input
//   decoder_residual_norm(x, moe_out, next layer's input_layernorm (or model.language_model.norm after the last), xn)
//                                                                     -> x = out = h + moe_out; xn = the next norm of out
// eps must be the decoder's 1e-6 (kNormEmbedEps): any other value is refused rather than silently used.
cudaError_t decoder_pre_norm(const float* x, const float* norm_w, float* xn, int rows, int cols, float eps, cudaStream_t s) {
    if (rows <= 0 || cols <= 0 || !x || !norm_w || !xn || x == xn || eps != kNormEmbedEps) return cudaErrorInvalidValue;
    return rms_norm_weighted(x, norm_w, xn, rows, cols, eps, s);
}
cudaError_t decoder_residual_norm(float* x, const float* sublayer_out, const float* next_norm_w, float* xn, int rows, int cols,
                                  float eps, cudaStream_t s) {
    if (rows <= 0 || cols <= 0 || !x || !sublayer_out || !next_norm_w || !xn || x == xn || sublayer_out == x ||
        eps != kNormEmbedEps)
        return cudaErrorInvalidValue;
    const cudaError_t e = add_inplace(x, sublayer_out, (long long)rows * (long long)cols, s);
    if (e != cudaSuccess) return e;
    return rms_norm_weighted(x, next_norm_w, xn, rows, cols, eps, s);
}
