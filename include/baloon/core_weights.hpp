// core_weights.hpp - the dense-weight loader (host model): reads index.txt, places each tensor in the arena (256-byte
// aligned, optionally compacted by a skip set) and streams it plane by plane in 8 MiB chunks, converting widths.
// A quantized tensor is segments codes | scales | offsets; an fp16 scale plane is half as large in the pack as in the
// arena and is widened exactly (fp16 -> f32). Segment totals are checked against the index's src_bytes/dst_bytes before
// any byte moves. Index kinds 4/5 (raw 16-bit BF16/F16) are copied and take engine forms 1 and 3; promoted rows (kind
// 1/3 from f32 containers) are 4 B/elem in and 2 B/elem out.
//
// index.txt line:  name kind src_off src_bytes dst_bytes codes scales offset scales_fp16
// (codes/scales/offset = 0 for unquantized rows; scales_fp16 is 0 or 1).
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace baloon {
namespace core {

constexpr uint64_t kWeightChunk = 8388608ull;     // 8 MiB of source per staging round

enum class WConv { Copy, WidenF16, Bf16High, ToF16 };

// How an unquantized tensor sits in the pack (engine form, after map_kind): Verbatim bytes; BF16 values held in f32 (take
// the high 16 bits - exact, since the low half is zero); plain f32; f16 values held in f32 (a real round-to-nearest-even
// f32 -> f16 conversion, not a truncation).
enum class WeightKind : int { Verbatim = 0, Bf16InF32 = 1, F32 = 2, F16InF32 = 3 };
constexpr WeightKind weight_kind(int engine_kind) {
    return engine_kind == 1 ? WeightKind::Bf16InF32 : engine_kind == 2 ? WeightKind::F32 : engine_kind == 3 ? WeightKind::F16InF32 : WeightKind::Verbatim;
}
// fp16 scale planes are widened to f32: the arena always holds 4 B per scale, the pack 2 B. Widening changes no value;
// for the 90 of 303 quantized tensors that carry fp16 scales it costs 11,407,360 B (10.88 MiB).
constexpr uint64_t fp16_scale_src_bytes(uint64_t arena_scale_bytes) { return arena_scale_bytes / 2; }
constexpr uint64_t widened_scale_bytes(uint64_t pack_fp16_scale_bytes) { return pack_fp16_scale_bytes * 2; }
constexpr uint64_t kWidenedScaleCostBytes = 11407360ull;
static_assert(widened_scale_bytes(kWidenedScaleCostBytes) - kWidenedScaleCostBytes == kWidenedScaleCostBytes, "widening doubles the plane");
static_assert(kWidenedScaleCostBytes * 100 / (1024 * 1024) == 1087, "10.88 MiB");

struct WSeg { uint64_t src_off = 0, dst_off = 0, src_bytes = 0, dst_bytes = 0; WConv conv = WConv::Copy; };

struct WIndexRow {
    std::string name;
    int kind = 0;                                  // index kind as written
    uint64_t src_off = 0, src_bytes = 0, dst_bytes = 0;
    uint64_t codes = 0, scales = 0, offset = 0;
    bool scales_fp16 = false;
    // filled by load():
    int engine_kind = 0;                           // mapKind(kind)
    bool placed = false;
    uint64_t arena_off = 0;
    // A skipped tensor keeps its metadata but has no data in the arena.
    bool resident() const { return placed; }
    bool quantized() const { return codes != 0 || scales != 0 || offset != 0; }   // codes | scales | offsets, in that order
};

constexpr int map_kind(int k) { return k == 4 ? 1 : (k == 5 ? 3 : k); }
constexpr bool is_raw16(int k) { return k == 4 || k == 5; }
constexpr uint64_t chunk_len_of(uint64_t rem) { return rem < kWeightChunk ? rem : kWeightChunk; }
constexpr uint64_t weight_align256(uint64_t n) { return (n + 255) / 256 * 256; }
// Conversion applied to an unquantized row: raw 16-bit rows copy, promoted BF16 takes the high half, promoted F16 converts.
constexpr WConv conv_for(bool raw16, int kind) {
    return raw16 ? WConv::Copy
                 : (weight_kind(kind) == WeightKind::Bf16InF32 ? WConv::Bf16High
                                                               : (weight_kind(kind) == WeightKind::F16InF32 ? WConv::ToF16 : WConv::Copy));
}

// Segment list of a row; false when the segment totals disagree with src_bytes / dst_bytes.
bool plan_segments(const WIndexRow& r, std::vector<WSeg>& segs);
// Stream one segment (chunked) from `src` (read via the reader) into dst. Returns bytes written, UINT64_MAX on error.
using WReader = std::function<bool(uint64_t off, uint64_t n, uint8_t* buf)>;
uint64_t convert_segment(const WSeg& s, const WReader& read, uint8_t* dst, uint64_t dst_cap, uint64_t chunk = kWeightChunk);

bool parse_index(const std::string& text, std::vector<WIndexRow>& rows, std::string* err = nullptr);

class WeightTable {
public:
    // Reads dir/index.txt and dir/weights.bin; rows named in `skip` are not placed (the arena is compacted).
    bool load(const std::string& dir, uint8_t* arena, uint64_t arena_bytes, const std::set<std::string>& skip = {},
              std::string* err = nullptr);
    bool load_from(const std::string& index_text, const WReader& read, uint8_t* arena, uint64_t arena_bytes,
                   const std::set<std::string>& skip = {}, std::string* err = nullptr);
    // Placement only (no bytes move): fills arena offsets and pool_bytes().
    bool place(const std::string& index_text, const std::set<std::string>& skip = {}, std::string* err = nullptr);
    const WIndexRow* find(const std::string& name) const;
    uint64_t pool_bytes() const;
    double last_load_ms() const { return last_ms_; }
    const std::vector<WIndexRow>& rows() const { return rows_; }

private:
    std::vector<WIndexRow> rows_;
    uint64_t pool_ = 0;
    double last_ms_ = 0;
};


// ---- port of the reference dense-weight loader (src/core/weights.cpp) ----------------------------------------------------
// Parses the pack's index.txt (a "# align A pool P tensors N" header and 19-field rows), optionally compacts the arena
// around a skip set, and streams every tensor through two staging buffers in CHUNK-byte source rounds, converting plane
// by plane (copy, bf16 high half, f32 -> f16, exact fp16 -> f32 widening) on the way to the arena.
namespace dense {

constexpr uint64_t kChunk = 8ull << 20;     // CHUNK: 8 MiB of SOURCE per staging round

struct WeightRef {
    const void* data = nullptr;             // inside the arena; null for a skipped tensor
    uint64_t bytes = 0;
    int64_t ne0 = 0, ne1 = 0, elements = 0; // the manifest's shape, ne0 the contiguous axis
    WeightKind kind = WeightKind::Verbatim;
    int code_bits = 0, code_bias = 0, group_elems = 0;
    bool codebook_iq4nl = false, has_offset = false;
    uint64_t codes_bytes = 0, scales_bytes = 0, offset_bytes = 0;   // scales: 4 B per scale in the arena
    uint64_t src_off = 0, src_bytes = 0;
    int file_id = 0;
    bool scales_fp16 = false;               // the pack's width, before the loader widened it
    int act_kind = 0;
    bool resident = true;
    bool wants_q8k() const { return act_kind == 1; }
    bool quantized() const { return code_bits != 0; }
};
struct LoadReport {
    size_t tensors = 0;
    uint64_t arena_bytes = 0;
    size_t re_rounded = 0;                  // tensors written as 16 bits out of a 32-bit container
    uint64_t bytes_saved = 0;
    double read_ms = 0.0, upload_ms = 0.0;
};
class WeightTable {
public:
    static bool pool_bytes(const std::string& pack_dir, uint64_t& out, std::string& err,
                           const std::set<std::string>* skip = nullptr);
    bool load(const std::string& pack_dir, void* arena_base, uint64_t arena_bytes, std::string& err,
              const std::set<std::string>* skip = nullptr);
    const WeightRef* find(const std::string& name) const;
    const std::map<std::string, WeightRef>& all() const { return table_; }
    const LoadReport& report() const { return report_; }

private:
    std::map<std::string, WeightRef> table_;
    LoadReport report_;
};

}  // namespace dense
}  // namespace core
}  // namespace baloon

#include "baloon/core_weights_legacy.hpp"   // the legacy loader, inline
