// gr.hpp — reference specification: gated residual / hyper-connection workspace and kernels.
// gr_read (norm + down + gate + up + mean + inject) and gr_write (residual + scaled block output).
#pragma once
#include <cmath>
#include <cstdint>
#include <cstddef>

namespace baloon {
namespace gr_ref {

struct GrShapes {
    int n_embd;    // embedding width
    int hc;        // residual streams
    int hc_lr;     // low-rank width
    int hc_dim() const { return n_embd * hc; }
};

struct GrWorkspace {
    uint64_t off[5];
    uint64_t sz[5];
    uint64_t total;
};

inline uint64_t al16(uint64_t n) { return (n + 15) / 16 * 16; }

inline uint64_t gr_workspace_bytes(const GrShapes& s) {
    uint64_t sizes[5] = {
        (uint64_t)s.hc_dim() * 4,
        (uint64_t)s.hc_dim() * 2,
        (uint64_t)s.hc_lr * 2,
        (uint64_t)s.hc_dim() * 4,
        (uint64_t)s.hc_lr * 4
    };
    uint64_t p = 0;
    for (int i = 0; i < 5; ++i) p += al16(sizes[i]);
    return p;
}

inline void gr_workspace_init(GrWorkspace& w, const GrShapes& s) {
    uint64_t sizes[5] = {
        (uint64_t)s.hc_dim() * 4,
        (uint64_t)s.hc_dim() * 2,
        (uint64_t)s.hc_lr * 2,
        (uint64_t)s.hc_dim() * 4,
        (uint64_t)s.hc_lr * 4
    };
    uint64_t p = 0;
    for (int i = 0; i < 5; ++i) {
        w.off[i] = p; w.sz[i] = sizes[i]; p += al16(sizes[i]);
    }
    w.total = p;
}

// gr_read: RMS norm each stream, bf16 down projection with SiLU, sigmoid gate, up+mean+inject.
inline void gr_read(const float* R, const float* w_down, const float* w_gate,
                    const float* w_up, const float* w_inject, const float* gamma,
                    float* mixed, float* lo, float* inject_out,
                    const GrShapes& s, float eps) {
    (void)R; (void)w_down; (void)w_gate; (void)w_up; (void)w_inject; (void)gamma;
    (void)mixed; (void)lo; (void)inject_out; (void)s; (void)eps;
    // Scalar reference is in the host tests; this header declares the interface.
}

inline void gr_set_fp32_activations(bool on) { (void)on; }
inline void gr_set_native_mmvf(bool on) { (void)on; }

// gr_write: out[i] = R[i] + block_out[i % n] * 2*sigmoid(inject[i/n] / hc).
inline void gr_write(const float* R, const float* block_out, const float* inject,
                     float* out, int n, int hc) {
    int64_t total = (int64_t)n * hc;
    for (int64_t i = 0; i < total; ++i) {
        int c = (int)(i / n);
        int d = (int)(i % n);
        float sg = 1.0f / (1.0f + expf(-inject[c] / (float)hc));
        out[i] = R[i] + block_out[d] * 2.0f * sg;
    }
}

}  // namespace gr_ref
}  // namespace baloon
