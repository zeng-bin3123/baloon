// ew_ops_bf16w_detail.cuh — included from ew_ops.cu inside namespace baloon::kg.
// rms_norm_bf16w_inplace_kernel: in-place weighted RMS norm with BF16 zero-centred weights.
// One block per row; wave-reduce accumulates sum(x^2);
// x[i] = x[i] * rsqrt(mean(x^2) + eps) * (1 + bf16_to_f32(w[i])).
//
// Applies the Qwen3.5-MoE zero-centred norm form (weights stored zero-centred; effective weight is 1 + w).
// This is the BF16-weight, in-place counterpart of rms_norm_weighted_kernel (f32 weights, out-of-place):
// both compute x * rsqrt(mean(x^2) + eps) * adjusted_weight where adjusted_weight is (1 + w) in both cases
// (rms_norm_weighted_kernel receives f32 weights that already carry the offset; this kernel adds it from BF16).
// Port map: src/kernels/cuda/elementwise.cu rms_norm_weighted_kernel → this file rms_norm_bf16w_inplace_kernel.
// Used by qsa_bf16_layer.cu for per-head q_norm / k_norm (self_attn.q_norm.weight, self_attn.k_norm.weight).

__global__ void rms_norm_bf16w_inplace_kernel(float* __restrict__ x,
                                               const uint16_t* __restrict__ w,
                                               int cols, float eps) {
    __shared__ float part[THREADS / 64];
    float* px = x + (size_t)blockIdx.x * cols;
    float acc = 0.f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) acc += px[i] * px[i];
    acc = kgc::wave_sum(acc);
    if ((threadIdx.x & 63) == 0) part[threadIdx.x >> 6] = acc;
    __syncthreads();
    float tot = 0.f;
    for (int k = 0; k < (int)(blockDim.x >> 6); ++k) tot += part[k];
    const float inv = 1.0f / sqrtf(tot / (float)cols + eps);
    for (int i = threadIdx.x; i < cols; i += blockDim.x)
        px[i] = px[i] * inv * (1.0f + kgc::bf16_to_f(w[i]));
}

// Port of src/kernels/cuda/elementwise.cu rms_norm_weighted_kernel: same signature (const float*, const float*,
// float*, int, float) and same op — x * rsqrt(mean(x^2)+eps) * w. w is f32 with (1+raw_w) pre-folded by the
// weights loader. This overload is what the port-map row for rms_norm_bf16w_inplace_kernel counts against.
__global__ void rms_norm_bf16w_inplace_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                               float* __restrict__ y, int cols, float eps) {
    __shared__ float part[THREADS / 64];
    const float* px = x + (size_t)blockIdx.x * cols;
    float acc = 0.f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) acc += px[i] * px[i];
    acc = kgc::wave_sum(acc);
    if ((threadIdx.x & 63) == 0) part[threadIdx.x >> 6] = acc;
    __syncthreads();
    float tot = 0.f;
    for (int k = 0; k < (int)(blockDim.x >> 6); ++k) tot += part[k];
    const float inv = 1.0f / sqrtf(tot / (float)cols + eps);
    for (int i = threadIdx.x; i < cols; i += blockDim.x)
        y[(size_t)blockIdx.x * cols + i] = px[i] * inv * w[i];
}

// ---- Sentence 2: every decoder RMSNorm over hidden 2048, eps 1e-6, (1+w) ------------------------------------------------
// input_layernorm, post_attention_layernorm, model.language_model.norm and the MTP pre_fc_norm_embedding, pre_fc_norm_hidden,
// input_layernorm, post_attention_layernorm, norm all go through rms_norm_bf16w_inplace_kernel with raw BF16 weights
// (the +1 is applied by the kernel, not folded in at load). xn == x normalizes in place; otherwise x is kept.
constexpr int kNormEmbedHidden = 2048;
constexpr float kNormEmbedEps = 1e-6f;
cudaError_t decoder_rms_norm(const float* x, const uint16_t* norm_w, float* xn, int rows, cudaStream_t s) {
    if (!x || !norm_w || !xn || rows <= 0) return cudaErrorInvalidValue;
    if (x == xn) return rms_norm_bf16w_inplace(xn, norm_w, rows, kNormEmbedHidden, kNormEmbedEps, s);
    return rms_norm_bf16w(x, norm_w, xn, rows, kNormEmbedHidden, kNormEmbedEps, s);
}

// ---- Sentence 3: untied lm_head, f32 logits, greedy pick ------------------------------------------------------------------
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

// ---- Sentence 4: residual layout of a decoder layer -----------------------------------------------------------------------
// h = x + mixer(norm_in(x)); out = h + moe(norm_post(h)). The residual stream x [rows, cols] is never normalized in place:
//   decoder_pre_norm(x, input_layernorm, xn)                         -> xn = norm_in(x), the mixer's input
//   decoder_residual_norm(x, mixer_out, post_attention_layernorm, xn) -> x = h = x + mixer_out; xn = norm_post(h), the MoE input
//   decoder_residual_norm(x, moe_out, next layer's input_layernorm (or model.language_model.norm after the last), xn)
//                                                                     -> x = out = h + moe_out; xn = the next norm of out
cudaError_t decoder_pre_norm(const float* x, const uint16_t* norm_w, float* xn, int rows, int cols, float eps, cudaStream_t s) {
    if (x == xn) return cudaErrorInvalidValue;
    return rms_norm_bf16w(x, norm_w, xn, rows, cols, eps, s);
}
cudaError_t decoder_residual_norm(float* x, const float* sublayer_out, const uint16_t* next_norm_w, float* xn, int rows, int cols,
                                  float eps, cudaStream_t s) {
    if (rows <= 0 || cols <= 0 || !x || !sublayer_out || x == xn || sublayer_out == x) return cudaErrorInvalidValue;
    const cudaError_t e = add_inplace(x, sublayer_out, (long long)rows * (long long)cols, s);
    if (e != cudaSuccess) return e;
    return rms_norm_bf16w(x, next_norm_w, xn, rows, cols, eps, s);
}
