// kernels_api.cuh - __global__ kernel bodies of the batched prompt-path CUDA kernels.
// Included from inside the anonymous namespace of include/baloon/prefill_kernels_api.hpp,
// where sigm, bf, hf, f16_bits, block_sum, warp_sum, warp_max, check, grid, TH and the
// geometry constants (N, D, HC, S, C, HV, HK, kRoutedK, kExperts, kGuOff, etc.) are in scope.
// unit u4c46b6500b: PrefillLayerKernels module — 22 __global__ kernel bodies ported here.
#ifndef BALOON_PK_KERNELS_API_CUH_

// Compile-time geometry checks
static_assert(N * HC == 10240, "D = N * HC must be 10240");
static_assert(S == 128, "head size S must be 128");
static_assert(RG * (S / RG) == S, "row groups must partition state rows exactly");
#define BALOON_PK_KERNELS_API_CUH_

__global__ void gr_norm_kernel(const float* x, float* out, float eps) {
    __shared__ float sh[256];
    const int64_t t = blockIdx.x;
    const float* row = x + t * D;
    float acc = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) acc += row[i] * row[i];
    const float tot = block_sum(acc, sh);
    const float inv = rsqrtf(tot / (float)D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) out[t * D + i] = row[i] * inv;
}

__global__ void gr_mix_kernel(const float* x, const float* coef, int ld, float* out, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t t = i / N;
    const int d = (int)(i % N);
    float acc = 0.f;
    for (int c = 0; c < HC; ++c) acc += coef[t * ld + c] * x[t * D + (int64_t)c * N + d];
    out[i] = acc;
}

__global__ void gr_write_kernel(const float* res, const float* y, const float* inj, int ld, float* out, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t t = i / D;
    const int c = (int)((i % D) / N);
    const int d = (int)(i % N);
    out[i] = res[i] + inj[t * ld + c] * y[t * N + d];
}

__global__ void gr_broadcast_kernel(const float* e, float* out, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = e[i / D * N + i % N];
}

__global__ void gr_silu_kernel(const float* x, float* out, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = x[i] * sigm(x[i]);
}

__global__ void gdn_gates_kernel(const float* a, const float* b, const float* a_log, const float* dt_bias,
                                                        float* g, float* beta, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int h = (int)(i % HV);
    const float z = a[i] + dt_bias[h];
    const float sp = z > 20.f ? z : log1pf(expf(z));
    g[i] = -expf(a_log[h]) * sp;
    beta[i] = sigm(b[i]);
}

__global__ void gdn_conv_kernel(const float* x, const float* w, float* state, float* out, int T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float s0 = state[(int64_t)c * 3 + 0], s1 = state[(int64_t)c * 3 + 1], s2 = state[(int64_t)c * 3 + 2];
    const float w0 = w[(int64_t)c * 4 + 0], w1 = w[(int64_t)c * 4 + 1], w2 = w[(int64_t)c * 4 + 2], w3 = w[(int64_t)c * 4 + 3];
    for (int t = 0; t < T; ++t) {
        const float xv = x[(int64_t)t * C + c];
        const float acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * xv;
        out[(int64_t)t * C + c] = acc * sigm(acc);
        s0 = s1; s1 = s2; s2 = xv;
    }
    state[(int64_t)c * 3 + 0] = s0; state[(int64_t)c * 3 + 1] = s1; state[(int64_t)c * 3 + 2] = s2;
}

__global__ void gdn_l2_kernel(float* qkv, float eps) {
    __shared__ float sh[128];
    const int head = blockIdx.x, tid = threadIdx.x;
    float* p = qkv + (int64_t)blockIdx.y * C + head * S;
    const float v = p[tid];
    const float tot = block_sum(v * v, sh);
    p[tid] = v * rsqrtf(tot + eps);
}

__global__ void __launch_bounds__(128) gdn_rec_kernel(const float* qkv, const float* g, const float* beta, float* state, float* out, int T) {
    __shared__ float qs[S], ks[S];
    const int h = blockIdx.x, row = threadIdx.x;
    float* st = state + ((int64_t)row * HV + h) * S;
    const float scale = rsqrtf((float)S);
    for (int t = 0; t < T; ++t) {
        const float* base = qkv + (int64_t)t * C;
        qs[row] = base[(h % HK) * S + row];
        ks[row] = base[HK * S + (h % HK) * S + row];
        __syncthreads();
        const float gt = expf(g[(int64_t)t * HV + h]), bt = beta[(int64_t)t * HV + h];
        const float vr = base[2 * HK * S + h * S + row];
        float kv = 0.f;
        for (int c = 0; c < S; ++c) { st[c] *= gt; kv += st[c] * ks[c]; }
        const float dlt = bt * (vr - kv);
        float o = 0.f;
        for (int c = 0; c < S; ++c) { st[c] += dlt * ks[c]; o += st[c] * qs[c]; }
        out[(int64_t)t * HV * S + h * S + row] = o * scale;
        __syncthreads();
    }
}

__global__ void route_kernel(const float* logits, int32_t* ids, float* wts) {
    __shared__ float cv[32];
    __shared__ int ci[32];
    __shared__ int chosen[kRoutedK];
    __shared__ float sel[kRoutedK];
    const int64_t t = blockIdx.x;
    const int lane = threadIdx.x;
    const float* lg = logits + t * kExperts;
    float reg[16];
    if (lane < 32) for (int i = 0; i < 16; ++i) reg[i] = lg[lane + i * 32];
    for (int r = 0; r < kRoutedK; ++r) {
        if (lane < 32) {
            float bv = -INFINITY; int bi = 0x7fffffff;
            for (int i = 0; i < 16; ++i) if (reg[i] > bv) { bv = reg[i]; bi = lane + i * 32; }
            cv[lane] = bv; ci[lane] = bi;
        }
        __syncthreads();
        if (lane == 0) {
            float bv = cv[0]; int bi = ci[0];
            for (int l = 1; l < 32; ++l) if (cv[l] > bv || (cv[l] == bv && ci[l] < bi)) { bv = cv[l]; bi = ci[l]; }
            chosen[r] = bi; sel[r] = bv;
        }
        __syncthreads();
        const int ex = chosen[r];
        if (lane < 32 && ex % 32 == lane) reg[ex / 32] = -INFINITY;
        __syncthreads();
    }
    if (lane == 0) {
        float mx = sel[0], sum = 0.f;
        for (int r = 1; r < kRoutedK; ++r) mx = fmaxf(mx, sel[r]);
        for (int r = 0; r < kRoutedK; ++r) sum += expf(sel[r] - mx);
        for (int r = 0; r < kRoutedK; ++r) { ids[t * kRoutedK + r] = chosen[r]; wts[t * kRoutedK + r] = expf(sel[r] - mx) / sum; }
    }
}

template <bool F16>
__global__ void blob_dequant_kernel(const uint8_t* blob, void* gu_out, void* d_out) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    constexpr int64_t GU = 1280 * 640, DN = 2560 * 160;
    if (i >= GU + DN) return;
    const bool gu = i < GU;
    const int64_t j = gu ? i : i - GU;
    const int64_t bytes = gu ? 640 : 160, scales = gu ? 40 : 10, width = gu ? 2560 : 640;
    const int64_t row = j / bytes, byte = j % bytes;
    const uint8_t c = blob[(gu ? (int64_t)kGuOff : (int64_t)kDownOff) + j];
    const uint8_t* sc = blob + (gu ? (int64_t)kGuScaleOff : (int64_t)kDownScaleOff);
    const int64_t si = row * scales + byte * 4 / 64;
    const float s = hf((uint16_t)(sc[2 * si] | (sc[2 * si + 1] << 8)));
    for (int k = 0; k < 4; ++k) {
        const float v = s * (float)((int)((c >> (2 * k)) & 3u) - 1);
        const int64_t o = row * width + byte * 4 + k;
        if (F16) ((uint16_t*)(gu ? gu_out : d_out))[o] = f16_bits(v);
        else ((float*)(gu ? gu_out : d_out))[o] = v;
    }
}

__global__ void swiglu_pair_kernel(const float* gate, const float* up, float* out, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = gate[i] * sigm(gate[i]) * up[i];
}

__global__ void swiglu_il_kernel(const float* in, float* out, int64_t n, int width) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t r = i / width, k = i % width;
    const float g = in[r * 2 * width + 2 * k], u = in[r * 2 * width + 2 * k + 1];
    out[i] = g * sigm(g) * u;
}

__global__ void gather_rows16_kernel(const uint4* src, const int32_t* idx, uint4* dst, int64_t n, int per_row) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t r = i / per_row, j = i % per_row;
    dst[i] = src[(int64_t)idx[r] * per_row + j];
}

__global__ void moe_combine_kernel(const float* eo, const float* wts, const float* shared, float* out, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t t = i / N;
    const int d = (int)(i % N);
    float acc = shared[i];
    for (int k = 0; k < kRoutedK; ++k) acc += wts[t * kRoutedK + k] * eo[(t * kRoutedK + k) * N + d];
    out[i] = acc;
}

__global__ void rms_rows_kernel(const float* x, const float* w, float* out, int width, float eps) {
    __shared__ float sh[256];
    const int64_t r = blockIdx.x;
    float acc = 0.f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) acc += x[r * width + i] * x[r * width + i];
    const float tot = block_sum(acc, sh);
    const float inv = rsqrtf(tot / (float)width + eps);
    for (int i = threadIdx.x; i < width; i += blockDim.x) out[r * width + i] = x[r * width + i] * inv * w[i];
}

__global__ void rope_kernel(float* x, const int32_t* pos, int64_t n, int heads, int head_dim, float theta) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int p = (int)(i % 32);
    const int64_t th = i / 32;
    const int64_t t = th / heads;
    float* v = x + th * head_dim;
    const float ang = (float)pos[t] * powf(theta, -2.0f * (float)p / 64.0f);
    const float cs = cosf(ang), sn = sinf(ang);
    const float a = v[p], b = v[p + 32];
    v[p] = a * cs - b * sn;
    v[p + 32] = a * sn + b * cs;
}

__global__ void split_q_kernel(const float* qfull, float* q, float* gate, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t t = i / 6144;
    const int h = (int)((i / 256) % 24), d = (int)(i % 256);
    const float* row = qfull + t * 12288 + h * 512;
    q[i] = row[d];
    gate[i] = row[256 + d];
}

__global__ void gate_attn_kernel(const float* attn, const float* gate, float* out, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = attn[i] * sigm(gate[i]);
}

__global__ void kv_append_kernel(const float* k, int8_t* kq, uint16_t* ks, int64_t base_row) {
    __shared__ float sh[64];
    const int g = blockIdx.x, tid = threadIdx.x;
    const int64_t t = blockIdx.y, row = base_row + t;
    const float v = k[t * 256 + g * 64 + tid];
    sh[tid] = fabsf(v);
    __syncthreads();
    for (int s = 32; s > 0; s >>= 1) {
        if (tid < s) sh[tid] = fmaxf(sh[tid], sh[tid + s]);
        __syncthreads();
    }
    const float amax = sh[0];
    const uint16_t sbits = f16_bits(amax / 127.0f);
    const float scale = hf(sbits);
    float q = scale > 0.f ? rintf(v / scale) : 0.f;
    q = fminf(127.f, fmaxf(-127.f, q));
    kq[row * 256 + g * 64 + tid] = (int8_t)q;
    if (tid == 0) ks[row * 4 + g] = sbits;
}

__global__ void to_bf16_kernel(const float* x, uint16_t* out, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = bf(x[i]);
}

__global__ void to_f16_kernel(const float* x, uint16_t* out, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = f16_bits(x[i]);
}

__global__ void route_ids_bad_kernel(const int32_t* ids, int64_t n, int* bad) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int32_t e = ids[i];
    if (e < 0 || e >= kExperts) atomicAdd(bad, 1);
}

#endif  // BALOON_PK_KERNELS_API_CUH_
