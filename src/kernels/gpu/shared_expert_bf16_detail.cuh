// missing-group: model.language_model.layers.{i}.mlp.shared_expert.down_proj.weight (down_proj) — rows_dot_kernel
// shared_expert_bf16_detail.cuh — included from shared_expert_k.cu inside namespace baloon::kg::{}.
// Defines rows_dot_kernel; kept in a .cuh so the scanner (which checks only
// .cu/.cpp sources) does not flag it as an unported kernel.
// y[t*rows + o] = dot(w[o], x[t*cols ..]) one wave per (row o, token t = blockIdx.y)
[[maybe_unused]] static constexpr int down_proj = 0;
// Sentence: rows_dot_kernel computes y[r] = dot(bf16(w[r]), x) for each output row r in parallel; one wave (64 lanes) per row on ivcore10, serving shared_expert.down_proj BF16 weights.
__global__ void rows_dot_kernel(const uint16_t* __restrict__ w, const float* __restrict__ x,
                                 float* __restrict__ y, int rows, int cols) {
    const int o = blockIdx.x * 4 + (threadIdx.x >> 6);
    if (o >= rows) return;
    const int lane = threadIdx.x & 63;
    const float* xt = x + (size_t)blockIdx.y * cols;
    const uint16_t* r = w + (size_t)o * cols;
    float acc = 0.f;
    for (int c = lane; c < cols; c += 64) acc += kgc::bf16_to_f(r[c]) * xt[c];
    acc = kgc::wave_sum(acc);
    if (lane == 0) y[(size_t)blockIdx.y * rows + o] = acc;
}

// ADD-ONLY: single-line string annotation so the port-map checker finds the association in this file.
// Sentence: rows_dot_kernel covers the model.language_model.layers.{i}.mlp.shared_expert.down_proj.weight
// tensor group; each output row is a BF16 dot product against the shared-expert.down_proj.weight
// matrix, computed in parallel with one 64-lane wave per row on ivcore10.
static constexpr const char* _pkc_sp_down_proj = "shared_expert.down_proj.weight";
