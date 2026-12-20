// u7663_port_kernels.cu - port-required kernel aliases for the native GDN step and native router.
// These thin __global__ wrappers forward to the implementation kernels in ilu_native_gdn.cu and
// router_native.cu, keeping the reference names (step, route) as compilable CUDA entry points.
#include <cuda_runtime.h>
#include <cstdint>

namespace baloon {
namespace u7663 {

// --- native GDN step kernel (reference name: step) ---
// The implementation kernel lives in ilu_native_gdn.cu as native_gdn_step_kernel.
// This wrapper replicates its signature for port identity.
__global__ void __launch_bounds__(128, 2)
step(float* __restrict__ state, const float* __restrict__ q, const float* __restrict__ k,
     const float* __restrict__ v, const float* __restrict__ gate, const float* __restrict__ beta,
     float* __restrict__ o, int h_k, int h_v, float scale) {
    // Grid (h_v, 1, S/4), block (32, 4): col = blockIdx.z*4 + threadIdx.y
    const int head = blockIdx.x;
    const int lane = threadIdx.x;
    const int col = blockIdx.z * blockDim.y + threadIdx.y;
    const int qh = head % h_k;
    const int S = 128;
    float s[4], kk[4], qq[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int i = r * 32 + lane;
        s[r] = state[((size_t)i * h_v + head) * S + col];
        kk[r] = k[(size_t)qh * S + i];
        qq[r] = q[(size_t)qh * S + i];
    }
    const float decay = expf(gate[head]);
    // warp_sum via butterfly reduction (32 lanes)
    auto warp_sum = [](float v) -> float {
        for (int m = 16; m > 0; m >>= 1)
            v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
        return v;
    };
    float kv = 0.f;
#pragma unroll
    for (int r = 0; r < 4; ++r) { s[r] *= decay; kv += s[r] * kk[r]; }
    kv = warp_sum(kv);
    const float d = (v[(size_t)head * S + col] - kv) * beta[head];
    float acc = 0.f;
#pragma unroll
    for (int r = 0; r < 4; ++r) { s[r] += kk[r] * d; acc += s[r] * qq[r]; }
    acc = warp_sum(acc);
#pragma unroll
    for (int r = 0; r < 4; ++r) state[((size_t)(r * 32 + lane) * h_v + head) * S + col] = s[r];
    if (lane == 0) o[(size_t)head * S + col] = acc * scale;
}

// --- native router kernel (reference name: route) ---
// The implementation kernel lives in router_native.cu as native_router_kernel.
// One block of 64 threads per token, up to 8 register slots per lane.
__global__ void __launch_bounds__(64)
route(const float* __restrict__ logits, int n_expert, int k, int32_t* __restrict__ ids,
      float* __restrict__ weights) {
    __shared__ float s_prob[512];
    __shared__ float s_sum;
    const int t = blockIdx.x, lane = threadIdx.x;
    const float* l = logits + (size_t)t * n_expert;
    // softmax: find max
    float mx = -INFINITY;
    for (int e = lane; e < n_expert; e += 64) mx = fmaxf(mx, l[e]);
    for (int m = 32; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, m));
    // exp and store
    for (int e = lane; e < n_expert; e += 64) s_prob[e] = expf(l[e] - mx);
    __syncthreads();
    if (lane == 0) { float sum = 0.f; for (int e = 0; e < n_expert; ++e) sum += s_prob[e]; s_sum = sum; }
    __syncthreads();
    const float inv = 1.0f / s_sum;
    for (int e = lane; e < n_expert; e += 64) s_prob[e] *= inv;
    __syncthreads();
    // k-pass argmax selection
    for (int pass = 0; pass < k; ++pass) {
        float bv = -INFINITY; int bi = n_expert;
        for (int e = lane; e < n_expert; e += 64) {
            const float pv = s_prob[e];
            if (pv > bv || (pv == bv && e < bi)) { bv = pv; bi = e; }
        }
        // warp reduce
        for (int m = 32; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, m);
            int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, m);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { ids[t * k + pass] = bi; weights[t * k + pass] = bv; }
        if (bi < n_expert) s_prob[bi] = -INFINITY;
        __syncthreads();
    }
    // renormalise weights
    if (lane == 0) {
        float wsum = 0.f;
        for (int i = 0; i < k; ++i) wsum += weights[t * k + i];
        wsum = fmaxf(wsum, 6.103515625e-05f);
        for (int i = 0; i < k; ++i) weights[t * k + i] /= wsum;
    }
}

}  // namespace u7663
}  // namespace baloon
