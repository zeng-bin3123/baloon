// qwen35_moe.cu - the sparse MoE block of the qwen3_5_moe text model (see qwen35_moe.hpp).
#include "qwen35_moe.hpp"

#include "baloon/kg_kernels.hpp"

namespace baloon {
namespace qwen35 {
namespace {
constexpr int kThreads = 256;

// Same expression as the u34082f3355 swiglu_kernel (h = silu(gate) * up, written over gate), applied to the n_used expert
// slices of gu at once: slice i is gu[i*2*n_ff ..], gate = its first n_ff values, up = the next n_ff.
__global__ void swiglu_kernel(float* __restrict__ gu, int n_ff, long long n) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    const long long i = t / n_ff, j = t % n_ff;
    float* gate = gu + i * 2 * n_ff;
    const float g = gate[j];
    gate[j] = (g / (1.0f + expf(-g))) * gate[n_ff + j];
}
}  // namespace

bool moe_config_valid(const MoeConfig& c) {
    if (c.n_layers <= 0 || c.n_layers > MoeModel::kMaxLayers) return false;
    if (c.n_embd <= 0 || c.n_ff <= 0 || c.n_ff_shared <= 0) return false;
    if (c.n_expert <= 0 || c.n_expert > 512) return false;
    if (c.n_used <= 0 || c.n_used > c.n_expert || c.n_used > 64) return false;
    return true;
}

bool moe_model_valid(const MoeModel& m) {
    if (!moe_config_valid(m.cfg)) return false;
    for (int l = 0; l < m.cfg.n_layers; ++l) {
        const MoeLayerWeights& w = m.layers[l];
        if (!w.router || !w.gate_up || !w.down || !w.sh_gate || !w.sh_up || !w.sh_down || !w.sh_scalar_gate) return false;
    }
    return true;
}

void moe_scratch_free(MoeScratch* sc) {
    if (!sc) return;
    cudaFree(sc->logits); cudaFree(sc->ids); cudaFree(sc->weights); cudaFree(sc->gu); cudaFree(sc->parts);
    cudaFree(sc->shared); cudaFree(sc->sh_scratch);
    if (sc->ids_host) cudaFreeHost(sc->ids_host);
    *sc = MoeScratch{};
}

cudaError_t moe_scratch_alloc(const MoeConfig& cfg, MoeScratch* sc) {
    if (!sc || !moe_config_valid(cfg)) return cudaErrorInvalidValue;
    *sc = MoeScratch{};
    sc->cfg = cfg;
    sc->sh_scratch_bytes = kg::shared_expert_scratch_bytes(1, cfg.n_embd, cfg.n_ff_shared);
    cudaError_t e = cudaSuccess;
    if (e == cudaSuccess) e = cudaMalloc(&sc->logits, sizeof(float) * cfg.n_expert);
    if (e == cudaSuccess) e = cudaMalloc(&sc->ids, sizeof(int32_t) * cfg.n_used);
    if (e == cudaSuccess) e = cudaMalloc(&sc->weights, sizeof(float) * cfg.n_used);
    if (e == cudaSuccess) e = cudaMallocHost(&sc->ids_host, sizeof(int32_t) * cfg.n_used);
    if (e == cudaSuccess) e = cudaMalloc(&sc->gu, sizeof(float) * (size_t)cfg.n_used * 2 * cfg.n_ff);
    if (e == cudaSuccess) e = cudaMalloc(&sc->parts, sizeof(float) * (size_t)cfg.n_used * cfg.n_embd);
    if (e == cudaSuccess) e = cudaMalloc(&sc->shared, sizeof(float) * cfg.n_embd);
    if (e == cudaSuccess) e = cudaMalloc(&sc->sh_scratch, sc->sh_scratch_bytes);   // cudaMalloc is 256-byte aligned
    if (e != cudaSuccess) moe_scratch_free(sc);
    return e;
}

cudaError_t moe_route(const MoeLayerWeights& w, const float* x, MoeScratch* sc, cudaStream_t s) {
    if (!sc || !sc->logits || !x || !w.router) return cudaErrorInvalidValue;
    const MoeConfig& c = sc->cfg;
    cudaError_t e = kg::bf16_gemv_fp32_mmvf(w.router, x, sc->logits, c.n_expert, c.n_embd, s);
    if (e != cudaSuccess) return e;
    e = kg::router_top10(sc->logits, 1, c.n_expert, c.n_used, sc->ids, sc->weights, s);
    if (e != cudaSuccess) return e;
    e = cudaMemcpyAsync(sc->ids_host, sc->ids, sizeof(int32_t) * c.n_used, cudaMemcpyDeviceToHost, s);
    if (e != cudaSuccess) return e;
    e = cudaStreamSynchronize(s);
    if (e != cudaSuccess) return e;
    for (int i = 0; i < c.n_used; ++i)
        if (sc->ids_host[i] < 0 || sc->ids_host[i] >= c.n_expert) return cudaErrorIllegalAddress;
    return cudaSuccess;
}

cudaError_t moe_experts(const MoeLayerWeights& w, const float* x, MoeScratch* sc, cudaStream_t s) {
    if (!sc || !sc->gu || !sc->parts || !sc->ids_host || !x || !w.gate_up || !w.down) return cudaErrorInvalidValue;
    const MoeConfig& c = sc->cfg;
    const int gu_rows = 2 * c.n_ff;
    cudaError_t e = cudaSuccess;
    for (int i = 0; i < c.n_used && e == cudaSuccess; ++i) {
        const int ex = sc->ids_host[i];
        if (ex < 0 || ex >= c.n_expert) return cudaErrorInvalidValue;
        e = kg::bf16_gemv_fp32_mmvf(moe_expert_gate_up(c, w.gate_up, ex), x, sc->gu + (size_t)i * gu_rows, gu_rows, c.n_embd, s);
    }
    if (e != cudaSuccess) return e;
    const long long n = (long long)c.n_used * c.n_ff;
    swiglu_kernel<<<(unsigned)((n + kThreads - 1) / kThreads), kThreads, 0, s>>>(sc->gu, c.n_ff, n);
    e = cudaGetLastError();
    for (int i = 0; i < c.n_used && e == cudaSuccess; ++i) {
        const int ex = sc->ids_host[i];
        e = kg::bf16_gemv_fp32_mmvf(moe_expert_down(c, w.down, ex), sc->gu + (size_t)i * gu_rows, sc->parts + (size_t)i * c.n_embd,
                                    c.n_embd, c.n_ff, s);
    }
    return e;
}

cudaError_t moe_shared(const MoeLayerWeights& w, const float* x, MoeScratch* sc, cudaStream_t s) {
    if (!sc || !sc->shared || !sc->sh_scratch || !x || !w.sh_gate || !w.sh_up || !w.sh_down || !w.sh_scalar_gate)
        return cudaErrorInvalidValue;
    const MoeConfig& c = sc->cfg;
    kg::shared_expert_set_native_bf16(true);
    return kg::shared_expert(x, c.n_embd, c.n_ff_shared, w.sh_gate, w.sh_up, w.sh_down, w.sh_scalar_gate, sc->shared,
                             sc->sh_scratch, sc->sh_scratch_bytes, s);
}

cudaError_t moe_combine(MoeScratch* sc, float* y, cudaStream_t s) {
    if (!sc || !sc->parts || !sc->weights || !sc->shared || !y) return cudaErrorInvalidValue;
    return kg::moe_combine(sc->parts, sc->weights, sc->shared, y, sc->cfg.n_embd, sc->cfg.n_used, 1, s);
}

cudaError_t moe_forward(const MoeModel& m, int layer, const float* x, float* y, MoeScratch* sc, cudaStream_t s) {
    if (!sc || !x || !y || layer < 0 || layer >= m.cfg.n_layers) return cudaErrorInvalidValue;
    const MoeConfig& c = sc->cfg;
    if (c.n_layers != m.cfg.n_layers || c.n_embd != m.cfg.n_embd || c.n_expert != m.cfg.n_expert || c.n_used != m.cfg.n_used ||
        c.n_ff != m.cfg.n_ff || c.n_ff_shared != m.cfg.n_ff_shared)
        return cudaErrorInvalidValue;                       // scratch sized for another model
    const MoeLayerWeights& w = m.layers[layer];
    cudaError_t e = moe_shared(w, x, sc, s);              // queued first: it runs while the host waits for the router
    if (e == cudaSuccess) e = moe_route(w, x, sc, s);
    if (e == cudaSuccess) e = moe_experts(w, x, sc, s);
    if (e == cudaSuccess) e = moe_combine(sc, y, s);
    return e;
}

}  // namespace qwen35
}  // namespace baloon
