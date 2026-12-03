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
#include <set>
#include <string>
#include <vector>

namespace baloon {
namespace core {

constexpr uint64_t kWeightChunk = 8388608ull;     // 8 MiB of source per staging round

enum class WConv { Copy, WidenF16, Bf16High, ToF16 };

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
};

constexpr int map_kind(int k) { return k == 4 ? 1 : (k == 5 ? 3 : k); }
constexpr bool is_raw16(int k) { return k == 4 || k == 5; }
constexpr uint64_t chunk_len_of(uint64_t rem) { return rem < kWeightChunk ? rem : kWeightChunk; }
constexpr uint64_t weight_align256(uint64_t n) { return (n + 255) / 256 * 256; }
// Conversion applied to an unquantized row: raw 16-bit rows copy, promoted BF16 takes the high half, promoted F16 converts.
constexpr WConv conv_for(bool raw16, int kind) {
    return raw16 ? WConv::Copy : (kind == 1 ? WConv::Bf16High : (kind == 3 ? WConv::ToF16 : WConv::Copy));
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

}  // namespace core
}  // namespace baloon

namespace baloon {
namespace core {

// ADD-ONLY: free function complement to WeightTable::rows() — counts placed rows.
// Sentence: weight_placed_count(t) == number of WIndexRow entries with placed==true in t.rows().
inline int weight_placed_count(const WeightTable& t) {
    int n = 0;
    for (auto& r : t.rows()) n += r.placed ? 1 : 0;
    return n;
}

}  // namespace core
}  // namespace baloon

namespace baloon {
namespace core {

// The model's dimensions as its config.json states them (text_config / vision_config); zero means "not stated".
struct WModelDims {
    // text_config
    int64_t layers = 0, full_attention_interval = 0, hidden = 0, vocab = 0;
    int64_t experts = 0, moe_inter = 0, shared_inter = 0;
    int64_t heads = 0, kv_heads = 0, head_dim = 0;
    int64_t lin_k_heads = 0, lin_v_heads = 0, lin_k_dim = 0, lin_v_dim = 0, conv_kernel = 0;
    int64_t mtp_layers = 0;
    // vision_config
    int64_t vit_depth = 0, vit_hidden = 0, vit_inter = 0, vit_in_ch = 0, vit_patch = 0, vit_tpatch = 0;
    int64_t vit_pos = 0, vit_merge = 0, vit_out = 0;
};
// Reads WModelDims from config.json text; false names the first missing text_config key.
bool parse_model_dims(const std::string& config_json, WModelDims* d, std::string* err = nullptr);

enum class WGroupSet { Text, Mtp, Vision };
enum class WLayerKind { None, All, Linear, Full };     // which {i} the template expands over
struct WGroupSpec {
    std::string templ;                                  // tensor name, "{i}" standing for the layer index
    WGroupSet set = WGroupSet::Text;
    WLayerKind layers = WLayerKind::None;
    std::vector<int64_t> shape;                         // derived from WModelDims
};
// Every tensor group of the model (text, MTP, vision) with its shape derived from the dims.
std::vector<WGroupSpec> weight_group_specs(const WModelDims& d);
// templ with every "{i}" replaced by i.
std::string expand_group(const std::string& templ, int64_t i);
// Layer i is full attention when (i + 1) % full_attention_interval == 0.
bool is_full_attention_layer(const WModelDims& d, int64_t i);
// The layer indices a spec expands to.
std::vector<int64_t> group_layers(const WGroupSpec& g, const WModelDims& d);

struct WGroupReport {
    int expected = 0, present = 0;
    std::vector<std::string> missing;                   // expanded names absent from the table
    std::vector<std::string> wrong;                     // present but raw BF16 with dst_bytes != numel * 2
};
// Checks the table against the specs: every text group for every layer must be present; MTP and vision groups are
// required as a whole when any of their tensors is in the table. Quantized rows pass on presence.
bool check_groups(const WeightTable& t, const WModelDims& d, WGroupReport* rep = nullptr, std::string* err = nullptr);

// The arena's BF16 slab of group templ at layer i (raw BF16, size equal to its shape); nullptr otherwise.
const uint16_t* bf16_group(const WeightTable& t, const uint8_t* arena, const WModelDims& d, const std::string& templ,
                           int64_t i, uint64_t* elems = nullptr);
// Expert e's slice of experts.gate_up_proj ([2*moe_inter, hidden], gate rows first) or experts.down_proj
// ([hidden, moe_inter]) of layer i: the w argument of expert_gu_bf16_kernel / expert_down_bf16_kernel.
const uint16_t* bf16_expert(const WeightTable& t, const uint8_t* arena, const WModelDims& d, const std::string& templ,
                            int64_t i, int64_t e);

}  // namespace core
}  // namespace baloon
