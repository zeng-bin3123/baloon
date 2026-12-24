// cpu_native_expert.hpp - native (GGUF-form) experts on the CPU, after the reference's kernels/cpu/native_expert.
//
// An expert layer has TWO weight types: gate/up (gu_type, rows of n_embd values) and down (d_type, rows of n_ff
// values). native_fmt() derives the expert blob's layout from both types and the shape, and refuses whatever this
// path cannot compute (the error names the offending type):
//   - both types need a dot product (vec_dot) and both activation (vec_dot) types a quantizer (from_float);
//   - n_embd is whole blocks of gu_type and of its activation type, n_ff of d_type and of its activation type;
//   - one token's quantized activations fit the pool's buffers (kNativeActBytes / kNativeHBytes).
// The blob is gate (n_ff rows of gu_row) | up (n_ff rows) | down (n_embd rows of d_row):
//   up_off = gu_row * n_ff, down_off = 2 * up_off, bytes = down_off + d_row * n_embd.
// Gate/up rows take the AVX-512 multi-token i-quant kernel iff AVX-512 is usable, REF_NO_IQ512 is not set, nt >= 2
// and gu_type is supported by it; otherwise the per-(row, token) vec_dot with ff = SiLU(g) * u. Down rows always take
// the vec_dot. (The vec_dot is cpu_native_vec_dot.hpp; for Q2_0 it is the SIMD q2_rows_any where the CPU has it.)
//
// Quantized activation buffers hold nt tokens back to back, in the layout of the activation type:
//   Q8_1x32 (Q2_0):  q[nt*n] int8 | pad to 4 | d[nt*(n/32)] f32 | hx[nt*(n/32)] i32
//   Q8_K (i-quants): nt * (n/256) blocks of 292 bytes
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

#include "baloon/cpu_expert_layout.hpp"
#include "baloon/cpu_native_vec_dot.hpp"
#include "baloon/kern_cpu_iq.hpp"

namespace baloon {

// ---- one weight type ------------------------------------------------------------------------------------------
enum class NativeKind : int { None = 0, Q2_0, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ3_S, IQ2_S };

inline NativeKind native_kind(int ggml_type) {
    switch (ggml_type) {
        case 42: return NativeKind::Q2_0;
        case 16: return NativeKind::IQ2_XXS;
        case 17: return NativeKind::IQ2_XS;
        case 18: return NativeKind::IQ3_XXS;
        case 21: return NativeKind::IQ3_S;
        case 22: return NativeKind::IQ2_S;
        default: return NativeKind::None;
    }
}
inline int native_type_id(NativeKind k) {
    switch (k) {
        case NativeKind::Q2_0: return 42;
        case NativeKind::IQ2_XXS: return 16;
        case NativeKind::IQ2_XS: return 17;
        case NativeKind::IQ3_XXS: return 18;
        case NativeKind::IQ3_S: return 21;
        case NativeKind::IQ2_S: return 22;
        default: return 0;
    }
}

// The activation (vec_dot) type of a weight type: Q2_0 dots against Q8_1x32, the i-quants against Q8_K.
enum class NativeVecType : int { None = 0, Q8_1x32, Q8K };
inline NativeVecType native_vec_type(NativeKind k) {
    return k == NativeKind::None ? NativeVecType::None : k == NativeKind::Q2_0 ? NativeVecType::Q8_1x32 : NativeVecType::Q8K;
}
inline uint32_t native_vec_block(NativeVecType v) { return v == NativeVecType::Q8_1x32 ? 32u : v == NativeVecType::Q8K ? 256u : 0u; }
// This path has a dot product for the type (ggml-cpu: type_traits_cpu[type].vec_dot != NULL).
inline bool native_has_vec_dot(int ggml_type) { return native_kind(ggml_type) != NativeKind::None; }
// This path can quantize activations to the vec type (ggml-cpu: type_traits_cpu[vec_dot_type].from_float != NULL).
inline bool native_has_from_float(NativeVecType v) { return v != NativeVecType::None; }

namespace native_detail {
constexpr uint64_t kQ8KBytes = 292;
constexpr uint64_t align4(uint64_t x) { return (x + 3) / 4 * 4; }
// Bytes of nt quantized vectors of n values of activation type v; 0 unless n is a whole number of v's blocks.
inline uint64_t vec_bytes(NativeVecType v, uint64_t n, uint64_t nt) {
    const uint32_t blk = native_vec_block(v);
    if (blk == 0 || n == 0 || nt == 0 || n % blk) return 0;
    if (v == NativeVecType::Q8_1x32) return align4(nt * n) + 8ull * nt * (n / 32);
    return nt * (n / 256) * kQ8KBytes;
}
}  // namespace native_detail

inline uint64_t native_act_bytes(NativeKind k, uint32_t n, uint32_t nt) { return native_detail::vec_bytes(native_vec_type(k), n, nt); }

// Capacity of one token's quantized hidden vector (n_embd = 2560) and quantized SwiGLU vector (n_ff = 640), over every
// activation type (Q8_1x32: n + 8 bytes per 32 values; Q8_K: 292 bytes per 256 values).
constexpr uint64_t kNativeActBytes = 3200;   // max(2560 + 80*8, 10*292)
constexpr uint64_t kNativeHBytes = 876;      // max(640 + 20*8, 3*292): bounds a Q8_K n_ff up to 768 as well
static_assert(kNativeActBytes == 2560 + 80 * 8 && kNativeActBytes >= 10 * native_detail::kQ8KBytes, "act capacity");
static_assert(kNativeHBytes == 3 * native_detail::kQ8KBytes && kNativeHBytes >= 640 + 20 * 8, "h capacity");

// ---- the two-type expert format -----------------------------------------------------------------------------
struct NativeFmt {
    int gu_type = 0, d_type = 0;                                  // ggml type ids
    NativeKind gu = NativeKind::None, d = NativeKind::None;
    NativeVecType gu_vec = NativeVecType::None, d_vec = NativeVecType::None;
    uint32_t n_embd = 0, n_ff = 0;
    uint64_t gu_row = 0, d_row = 0;                               // ggml_row_size(gu_type, n_embd), (d_type, n_ff)
    uint64_t up_off = 0, down_off = 0, bytes = 0;
    uint64_t act_bytes = 0, h_bytes = 0;                          // one token's quantized x (gu_vec) and h (d_vec)
    bool ok = false;
};

namespace native_detail {
inline bool fail(std::string* err, const std::string& m) { if (err) *err = m; return false; }
}  // namespace native_detail

// Derives the layout of experts with gate/up of gu_type and down of d_type. false (out reset, err set) on refusal.
inline bool native_fmt(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, NativeFmt* out, std::string* err = nullptr) {
    using native_detail::fail;
    if (out) *out = NativeFmt{};
    if (!out) return fail(err, "native_fmt: no output");
    const bool gdot = native_has_vec_dot(gu_type), ddot = native_has_vec_dot(d_type);
    if (!gdot || !ddot) return fail(err, "native experts: ggml type " + std::to_string(gdot ? d_type : gu_type) + " has no CPU vec_dot");
    NativeFmt f;
    f.gu_type = gu_type; f.d_type = d_type;
    f.gu = native_kind(gu_type); f.d = native_kind(d_type);
    f.gu_vec = native_vec_type(f.gu); f.d_vec = native_vec_type(f.d);
    if (!native_has_from_float(f.gu_vec)) return fail(err, "native experts: activation type of ggml type " + std::to_string(gu_type) + " has no from_float");
    if (!native_has_from_float(f.d_vec)) return fail(err, "native experts: activation type of ggml type " + std::to_string(d_type) + " has no from_float");
    const int64_t bgu = expert_layout_ns::block_values(gu_type), bd = expert_layout_ns::block_values(d_type);
    const int64_t bga = native_vec_block(f.gu_vec), bda = native_vec_block(f.d_vec);
    if (n_embd <= 0 || n_ff <= 0 || n_embd > UINT32_MAX || n_ff > UINT32_MAX || n_embd % bgu || n_embd % bga || n_ff % bd || n_ff % bda)
        return fail(err, "native experts: n_embd " + std::to_string(n_embd) + " / n_ff " + std::to_string(n_ff) + " are not whole blocks of types " +
                             std::to_string(gu_type) + " / " + std::to_string(d_type));
    f.n_embd = (uint32_t)n_embd; f.n_ff = (uint32_t)n_ff;
    f.gu_row = (uint64_t)expert_layout_ns::row_bytes(gu_type, n_embd);
    f.d_row = (uint64_t)expert_layout_ns::row_bytes(d_type, n_ff);
    f.up_off = f.gu_row * f.n_ff;
    f.down_off = 2 * f.up_off;
    f.bytes = f.down_off + f.d_row * f.n_embd;
    f.act_bytes = native_detail::vec_bytes(f.gu_vec, f.n_embd, 1);
    f.h_bytes = native_detail::vec_bytes(f.d_vec, f.n_ff, 1);
    if (f.act_bytes > kNativeActBytes || f.h_bytes > kNativeHBytes)
        return fail(err, "native experts: quantized activations (" + std::to_string(f.act_bytes) + " / " + std::to_string(f.h_bytes) +
                             " bytes) exceed the pool buffers");
    f.ok = true;
    *out = f;
    if (err) err->clear();
    return true;
}

// REF_NO_IQ512 (any value) disables the AVX-512 multi-token kernel: every row then takes the vec_dot.
inline bool native_iq512_disabled() { return std::getenv("REF_NO_IQ512") != nullptr; }

// The gate/up path choice: the AVX-512 multi-token kernel iff AVX-512 is usable, not disabled, nt >= 2 and the type
// is supported by it (and its codebooks are registered).
inline bool native_use_iq512(int gu_type, uint32_t nt) {
    return cpu_avx512_ok() && !native_iq512_disabled() && nt >= 2 && kern::iq512_supported((uint32_t)gu_type) &&
           kern::iq512_tables_ready((uint32_t)gu_type);
}

namespace native_detail {
// The vec_dot of one type can run on this machine: Q2_0 everywhere (SIMD or scalar), an i-quant once its codebook is
// registered (scalar vec_dot needs no ISA).
inline bool vec_dot_ready(NativeKind k) {
    if (k == NativeKind::Q2_0) return true;
    if (k == NativeKind::None) return false;
    return native_vec::iq_tables_ok(native_type_id(k), kern::iq512_tables());
}
}  // namespace native_detail

// True when experts of these types and shape can be evaluated here: native_fmt accepts them and both dot products run.
inline bool native_experts_available(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) {
    NativeFmt f;
    if (!native_fmt(gu_type, d_type, n_embd, n_ff, &f)) return false;
    return native_detail::vec_dot_ready(f.gu) && native_detail::vec_dot_ready(f.d);
}
// One type for gate/up and down.
inline bool native_experts_available(int ggml_type, int64_t n_embd, int64_t n_ff) { return native_experts_available(ggml_type, ggml_type, n_embd, n_ff); }

// ---- activation quantizers ------------------------------------------------------------------------------------
namespace native_detail {
inline bool quant(NativeVecType v, const float* x, uint32_t n, uint32_t nt, void* out) {
    if (!x || !out || vec_bytes(v, n, nt) == 0) return false;
    if (v == NativeVecType::Q8_1x32) {
        uint8_t* base = (uint8_t*)out;
        const uint32_t nc = n / 32;
        int8_t* q = (int8_t*)base;
        float* d = (float*)(base + align4((uint64_t)nt * n));
        int32_t* hx = (int32_t*)(d + (size_t)nt * nc);
        for (uint32_t t = 0; t < nt; ++t) act_quant_any(x + (size_t)t * n, n, q + (size_t)t * n, d + (size_t)t * nc, hx + (size_t)t * nc);
        return true;
    }
    kern::Q8KBlock* b = (kern::Q8KBlock*)out;
    for (uint32_t t = 0; t < nt; ++t) iquant512::q8k_quantize(x + (size_t)t * n, n, b + (size_t)t * (n / 256));
    return true;
}
inline float silu(float v) { return v / (1.f + std::exp(-v)); }

// Q8_1x32 views of nt quantized vectors of n values.
struct Q81View { const int8_t* q; const float* d; const int32_t* hx; uint32_t n, nc; };
inline Q81View q81_view(const void* p, uint32_t n, uint32_t nt) {
    const uint8_t* base = (const uint8_t*)p;
    const float* d = (const float*)(base + align4((uint64_t)nt * n));
    return {(const int8_t*)base, d, (const int32_t*)(d + (size_t)nt * (n / 32)), n, n / 32};
}

// out[t*stride + r] = row_r . x_t for r in [r0, r1), t < nt: the per-(row, token) vec_dot of weight kind k.
inline bool vec_dot_rows(NativeKind k, const uint8_t* w, uint64_t row_bytes, uint32_t n, uint32_t r0, uint32_t r1, const void* xq, uint32_t nt,
                         float* out, size_t stride) {
    if (k == NativeKind::Q2_0) {
        const Q81View a = q81_view(xq, n, nt);
        if (q2_rows_any(w, r0, r1, n / 64, nt, a.q, n, a.d, a.hx, a.nc, out, stride)) return true;   // SIMD vec_dot
        for (uint32_t r = r0; r < r1; ++r)
            for (uint32_t t = 0; t < nt; ++t)
                out[(size_t)t * stride + r] = native_vec::q2_0_vec_dot(w + (size_t)r * row_bytes, n, a.q + (size_t)t * n, a.d + (size_t)t * a.nc,
                                                                       a.hx + (size_t)t * a.nc);
        return true;
    }
    const int type = native_type_id(k);
    const kern::IqTables& tb = kern::iq512_tables();
    if (!native_vec::iq_tables_ok(type, tb)) return false;
    const kern::Q8KBlock* a = (const kern::Q8KBlock*)xq;
    const uint32_t nb = n / 256;
    for (uint32_t r = r0; r < r1; ++r)
        for (uint32_t t = 0; t < nt; ++t) out[(size_t)t * stride + r] = native_vec::iq_vec_dot(type, w + (size_t)r * row_bytes, nb, a + (size_t)t * nb, tb);
    return true;
}
}  // namespace native_detail

// Quantize nt hidden vectors (nt*n_embd floats) to gu_type's activation type / nt SwiGLU vectors (nt*n_ff floats) to
// d_type's, into `out` (nt * f.act_bytes / nt * f.h_bytes bytes, 4-byte aligned).
inline bool native_quant_act(const NativeFmt& f, const float* x, uint32_t nt, void* out) {
    return f.ok && native_detail::quant(f.gu_vec, x, f.n_embd, nt, out);
}
inline bool native_quant_h(const NativeFmt& f, const float* h, uint32_t nt, void* out) {
    return f.ok && native_detail::quant(f.d_vec, h, f.n_ff, nt, out);
}

// act[t*act_stride + r] = silu(gate_r . x_t) * (up_r . x_t) for r in [r0, r1), t < nt.
inline bool native_gu_rows(const NativeFmt& f, const uint8_t* blob, uint32_t r0, uint32_t r1, const void* xq, uint32_t nt, float* act, size_t act_stride) {
    if (!f.ok || !blob || !xq || !act || r0 > r1 || r1 > f.n_ff || nt == 0 || act_stride < r1) return false;
    if (native_use_iq512(f.gu_type, nt)) {
        kern::iq512_gu_rows((uint32_t)f.gu_type, blob, (size_t)f.gu_row, f.n_ff, r0, r1, f.n_embd / 256, (const kern::Q8KBlock*)xq, nt, act, act_stride);
        return true;
    }
    std::vector<float> g((size_t)nt * f.n_ff), u((size_t)nt * f.n_ff);
    if (!native_detail::vec_dot_rows(f.gu, blob, f.gu_row, f.n_embd, r0, r1, xq, nt, g.data(), f.n_ff)) return false;
    if (!native_detail::vec_dot_rows(f.gu, blob + f.up_off, f.gu_row, f.n_embd, r0, r1, xq, nt, u.data(), f.n_ff)) return false;
    for (uint32_t t = 0; t < nt; ++t)
        for (uint32_t r = r0; r < r1; ++r) act[(size_t)t * act_stride + r] = native_detail::silu(g[(size_t)t * f.n_ff + r]) * u[(size_t)t * f.n_ff + r];
    return true;
}

// out[t*out_stride + r] = down_r . h_t for r in [r0, r1) of the n_embd output rows (always the vec_dot).
inline bool native_down_rows(const NativeFmt& f, const uint8_t* blob, uint32_t r0, uint32_t r1, const void* hq, uint32_t nt, float* out, size_t out_stride) {
    if (!f.ok || !blob || !hq || !out || r0 > r1 || r1 > f.n_embd || nt == 0 || out_stride < r1) return false;
    return native_detail::vec_dot_rows(f.d, blob + f.down_off, f.d_row, f.n_ff, r0, r1, hq, nt, out, out_stride);
}

// ---- one-type conveniences (gate/up and down of the same kind) ------------------------------------------------
inline bool native_quant_act(NativeKind k, const float* x, uint32_t n_embd, uint32_t nt, void* out) { return native_detail::quant(native_vec_type(k), x, n_embd, nt, out); }
inline bool native_quant_h(NativeKind k, const float* h, uint32_t n_ff, uint32_t nt, void* out) { return native_detail::quant(native_vec_type(k), h, n_ff, nt, out); }
inline bool native_gu_rows(NativeKind k, const uint8_t* blob, uint32_t n_embd, uint32_t n_ff, uint32_t r0, uint32_t r1, const void* xq, uint32_t nt,
                           float* act, size_t act_stride) {
    NativeFmt f;
    const int t = native_type_id(k);
    return native_fmt(t, t, n_embd, n_ff, &f) && native_gu_rows(f, blob, r0, r1, xq, nt, act, act_stride);
}
inline bool native_down_rows(NativeKind k, const uint8_t* blob, uint32_t n_embd, uint32_t n_ff, uint32_t r0, uint32_t r1, const void* hq, uint32_t nt,
                             float* out, size_t out_stride) {
    NativeFmt f;
    const int t = native_type_id(k);
    return native_fmt(t, t, n_embd, n_ff, &f) && native_down_rows(f, blob, r0, r1, hq, nt, out, out_stride);
}

}  // namespace baloon
