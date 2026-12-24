// cpu_expert_layout.hpp - layout of one routed expert stored in the GGUF block formats (Q2_0 or an i-quant) and the
// runtime-dispatched row/activation entry points used by the CPU expert path.
//
// Blob layout (one expert, one quant type): gate rows [n_ff][n_embd] | up rows [n_ff][n_embd] | down rows [n_embd][n_ff].
//   up_off = n_ff * gu_row_bytes, down_off = 2 * up_off, bytes = down_off + n_embd * down_row_bytes.
// Types: Q2_0 = ggml id 42 (64 values / 18 bytes), IQ2_XXS 16 (66 B), IQ2_XS 17 (74 B), IQ3_XXS 18 (98 B),
//        IQ3_S 21 (110 B), IQ2_S 22 (82 B); the i-quants hold 256 values per block.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

#include "baloon/kern_cpu_expert.hpp"

namespace baloon {
namespace expert_layout_ns {

constexpr int kTypeQ2_0 = 42;

// Values and bytes per block of a supported type; 0 for an unsupported one.
constexpr int64_t block_values(int type) {
    return type == kTypeQ2_0 ? 64 : (type == 16 || type == 17 || type == 18 || type == 21 || type == 22) ? 256 : 0;
}
constexpr int64_t block_bytes(int type) {
    return type == kTypeQ2_0 ? 18 : type == 16 ? 66 : type == 17 ? 74 : type == 18 ? 98 : type == 21 ? 110 : type == 22 ? 82 : 0;
}
// Bytes of a row of n_in values; 0 when the type is unsupported or n_in is not a positive whole number of blocks.
constexpr int64_t row_bytes(int type, int64_t n_in) {
    return (block_values(type) == 0 || n_in <= 0 || n_in % block_values(type)) ? 0 : n_in / block_values(type) * block_bytes(type);
}

}  // namespace expert_layout_ns

struct ExpertLayout {
    int type = 0;
    int64_t n_embd = 0, n_ff = 0;
    int64_t gu_row_bytes = 0, down_row_bytes = 0;
    int64_t up_off = 0, down_off = 0, bytes = 0;
    bool ok = false;
};

// Layout of an expert of `type` with hidden width n_embd and FFN width n_ff. ok == false (everything else zero) when the
// type is unsupported or a width is not a whole number of blocks.
inline ExpertLayout expert_layout(int type, int64_t n_embd, int64_t n_ff) {
    ExpertLayout l;
    const int64_t gu = expert_layout_ns::row_bytes(type, n_embd), dn = expert_layout_ns::row_bytes(type, n_ff);
    if (gu == 0 || dn == 0) return l;
    l.type = type; l.n_embd = n_embd; l.n_ff = n_ff;
    l.gu_row_bytes = gu; l.down_row_bytes = dn;
    l.up_off = n_ff * gu;
    l.down_off = 2 * l.up_off;
    l.bytes = l.down_off + n_embd * dn;
    l.ok = true;
    return l;
}

// Validates a stored expert blob of `blob_bytes` bytes: succeeds only when the layout is valid and the blob has exactly
// the size the layout tiles (no slack, no truncation). On failure `out` is a default (ok == false) layout.
inline bool expert_layout_load(ExpertLayout& out, int type, int64_t n_embd, int64_t n_ff, uint64_t blob_bytes) {
    const ExpertLayout l = expert_layout(type, n_embd, n_ff);
    if (!l.ok || blob_bytes != (uint64_t)l.bytes) { out = ExpertLayout{}; return false; }
    out = l;
    return true;
}

// ---- the per-layer expert table (the pack's native_experts.txt) -------------------------------------------------
// Without the table every layer holds n_expert fixed-size S2 blobs (kern::q2geo::BLOB bytes). With it each layer l
// has its own gate/up and down GGUF types and blob size; layer l occupies [offset_l, offset_l + blob_l * n_expert)
// and the offsets must be the running sum in layer order. A line is `l gt dt off blob` (v1), plus the layer's three
// GGUF tensor offsets `gate up down` (v2), plus its shard file (v3).
#ifndef REF_NATIVE_EXPERTS
#define REF_NATIVE_EXPERTS 1   // this engine computes native experts; build with -DREF_NATIVE_EXPERTS=0 to refuse packs
#endif
constexpr bool kBuiltNativeExperts = REF_NATIVE_EXPERTS != 0;
constexpr uint64_t kLayerMissing = ~0ull;   // offset of a layer no table line mentioned

struct ExpertTableLayout {
    bool native = false;                  // a native_experts.txt was loaded
    int version = 0;                      // 1, 2 (GGUF offsets) or 3 (shard files); 0 for the fallback
    int64_t n_layers = 0, n_expert = 0;
    std::vector<int> gu_type, d_type;     // per layer (42 = Q2_0 in the fallback)
    std::vector<uint64_t> offset, blob;   // per layer: start in the pack, bytes of one expert blob
    std::vector<uint64_t> gguf_off;       // v2/v3: 3 * n_layers, gate/up/down of layer l at 3l, 3l+1, 3l+2
    std::vector<std::string> shard;       // v3: the layer's shard file
    uint64_t total = 0, max_blob = 0;     // pack bytes, largest blob (sizes the staging slots)
    // Byte offset of expert e of layer l.
    uint64_t expert_off(int64_t l, int64_t e) const { return offset[(size_t)l] + (uint64_t)e * blob[(size_t)l]; }
};

// The fallback layout: not native, total = n_layers * n_expert * BLOB.
ExpertTableLayout expert_layout(int64_t n_layers, int64_t n_expert);
// Load `dir`/native_experts.txt for a model of n_layers x n_expert experts of shape (n_embd, n_ff). A missing file
// gives the fallback (true). A table is refused (false, err set, out reset) when this engine is built without
// REF_NATIVE_EXPERTS, a line is malformed or names a layer outside [0, n_layers), a blob is not the bytes its formats
// make, a layer repeats or is missing, or the offsets are not the running sum.
bool expert_layout_load(const std::string& dir, int64_t n_layers, int64_t n_expert, int64_t n_embd, int64_t n_ff,
                        ExpertTableLayout& out, std::string& err);
// Parse the table's text (what expert_layout_load reads from the file).
bool expert_layout_parse(const std::string& text, int64_t n_layers, int64_t n_expert, int64_t n_embd, int64_t n_ff,
                         ExpertTableLayout& out, std::string& err);

// The AVX-512 decision from its inputs: REF_FORCE_AVX2 off, CPUID leaf >= 7, OSXSAVE (CPUID.1:ECX bit 27), the OS saving
// SSE/AVX/opmask/ZMM state (XCR0 & 0xE6 == 0xE6) and the five CPU features (F, BW, VL, VNNI, VBMI).
constexpr bool avx512_decision(bool force_avx2, uint32_t max_leaf, uint32_t cpuid1_ecx, uint64_t xcr0, bool cpu_feat) {
    return !force_avx2 && max_leaf >= 7 && ((cpuid1_ecx >> 27) & 1u) == 1u && (xcr0 & 0xE6u) == 0xE6u && cpu_feat;
}
// REF_FORCE_AVX2=1 forces the AVX2 path.
inline bool force_avx2_env() {
    const char* v = std::getenv("REF_FORCE_AVX2");
    return v && v[0] == '1' && v[1] == 0;
}
// Whether the CPU and OS can run the AVX-512 kernels, decided once per process (kern::cpu_features() already reads
// the leaf count, OSXSAVE and XCR0 before the leaf-7 bits).
inline bool cpu_avx512_ok() {
    static const bool ok = !force_avx2_env() && kern::cpu_features().usable();
    return ok;
}

// Activation quantizer (per-32 scale, int8 in [-127, 127], chunk sums) on any CPU: AVX2 when available, scalar otherwise;
// both forms are bit-identical. n % 32 == 0.
inline void act_quant_any(const float* x, uint32_t n, int8_t* q, float* d, int32_t* hx) {
    if (cpu_avx512_ok()) kern::act_quant_q8_1(x, n, q, d, hx);             // the AVX-512 kernels' own quantizer
    else if (kern::cpu_features().avx2) kern::act_quant_q8_1_avx2(x, n, q, d, hx);
    else kern::act_quant_q8_1(x, n, q, d, hx);
}

// Rows [row0, row1) of a GGUF-layout Q2_0 matrix against nt quantized activations, on whatever the CPU offers.
// Returns false (writing nothing) when the CPU has neither AVX-512 nor AVX2.
inline bool q2_rows_any(const uint8_t* w, uint32_t row0, uint32_t row1, uint32_t nb, uint32_t nt, const int8_t* q,
                        size_t q_stride, const float* xd, const int32_t* hx, size_t ch_stride, float* out, size_t out_stride) {
    const kern::CpuFeatures f = kern::cpu_features();
    if (cpu_avx512_ok()) {
        kern::q2_0_gguf_rows_multi(w, row0, row1, nb, nt, q, q_stride, xd, hx, ch_stride, out, out_stride);
        return true;
    }
    if (f.avx2) {
        kern::q2_0_gguf_rows_multi_avx2(w, row0, row1, nb, nt, q, q_stride, xd, hx, ch_stride, out, out_stride);
        return true;
    }
    return false;
}

}  // namespace baloon
