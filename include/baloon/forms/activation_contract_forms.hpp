// activation_contract_forms.hpp - the ActivationContract theory module (include/ref/core/layer.hpp, src/core/layer.cpp) as code.
// Form identifiers: Act <- {block_q8_0, block_q8_K, FP32 native input}; actOf <- the dispatch in gemv_quantized (act_of);
// PlaneSizes <- WeightRef::{codes_bytes, scales_bytes, offset_bytes, bytes}; perByte <- 8 / code_bits (per_byte).
#pragma once
#include <cstddef>
#include <cstdint>

namespace baloon {
namespace forms {

// § activation dispatch: a property of the tensor, not its role. Both quantized images are produced per layer.
enum class Act : uint8_t { q8_0, q8k, native };
inline Act act_of(bool native, int code_bits, bool wants_q8k) {
    if (native) return Act::native;            // native tensors use the FP32 input
    if (code_bits == 2) return Act::q8_0;      // a 2-bit (S2 / Q2_0) form uses Q8_0 whatever wants_q8k says
    if (wants_q8k) return Act::q8k;            // a K-quant uses Q8_K
    return Act::q8_0;                          // a legacy 4/8-bit form uses Q8_0
}

// § plane layout: codes | scales | offsets, contiguous in that order, adding up to the tensor's bytes
struct PlaneSizes { size_t codes, scales, offset, bytes; };
inline bool planes_ok(const PlaneSizes& p, int code_bits, bool has_offset) {
    return (code_bits == 2 || code_bits == 4 || code_bits == 8) && p.codes != 0 && p.scales != 0 &&
           p.codes + p.scales + p.offset == p.bytes && (has_offset == (p.offset != 0));
}
inline size_t scales_start(const PlaneSizes& p) { return p.codes; }
inline size_t offset_start(const PlaneSizes& p) { return p.codes + p.scales; }
struct PlanePtrs { const uint8_t* codes; const uint8_t* scales; const uint8_t* offset; };
// plane_ptrs: refuses a plane list that does not tile the tensor (e.g. scales read as 4-byte floats instead of halves)
inline bool plane_pointers(const uint8_t* base, const PlaneSizes& p, int code_bits, bool has_offset, PlanePtrs* out) {
    if (!base || !planes_ok(p, code_bits, has_offset)) return false;
    out->codes = base; out->scales = base + scales_start(p); out->offset = p.offset ? base + offset_start(p) : nullptr;
    return true;
}

// § embedding column decode: element i is the code_bits-wide field at bit (i % per_byte) * code_bits of byte i / per_byte
inline int per_byte(int code_bits) { return code_bits == 2 ? 4 : code_bits == 4 ? 2 : code_bits == 8 ? 1 : 0; }
inline uint32_t embed_code(const uint8_t* row, size_t i, int code_bits) {
    const int pb = per_byte(code_bits);
    const uint32_t shift = (uint32_t)(i % (size_t)pb) * (uint32_t)code_bits;
    return (row[i / (size_t)pb] >> shift) & ((1u << code_bits) - 1u);
}

}  // namespace forms
}  // namespace baloon
