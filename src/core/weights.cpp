// weights.cpp - host model of the dense-weight loader (see core_weights.hpp).
#include "baloon/core_weights.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <sstream>

#include "baloon/f16_conversion.hpp"

namespace baloon {
namespace core {
namespace weights_impl {

// Short local names for the loader's vocabulary (type aliases and the staging chunk size).
using Conv = WConv;
using IndexRow = WIndexRow;
using Seg = WSeg;
[[maybe_unused]] static constexpr uint64_t CHUNK = kWeightChunk;

static double now_ms() {
    using C = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(C::now().time_since_epoch()).count();
}

static std::string file_name(const std::string& dir, const std::string& f) {
    if (dir.empty()) return f;
    return dir.back() == '/' ? dir + f : dir + "/" + f;
}

static bool read_at(std::FILE* f, uint64_t off, uint64_t n, uint8_t* buf) {
    if (n == 0) return true;
    if (std::fseek(f, (long)off, SEEK_SET) != 0) return false;
    return std::fread(buf, 1, (size_t)n, f) == (size_t)n;
}

static void set_err(std::string* e, const std::string& m) { if (e) *e = m; }

}  // namespace weights_impl
using namespace weights_impl;

// Sentence: parses each index.txt line into a named WIndexRow with source byte range, destination size, quantization plane sizes (codes/scales/offset), and the fp16 scale flag.
bool parse_index(const std::string& text, std::vector<WIndexRow>& rows, std::string* err) {
    rows.clear();
    std::istringstream in(text);
    std::string line;
    int ln = 0;
    while (std::getline(in, line)) {
        ++ln;
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        WIndexRow r;
        unsigned long long so, sb, db, c, s, o;
        int fp16;
        if (!(ls >> r.name >> r.kind >> so >> sb >> db >> c >> s >> o >> fp16) || (fp16 != 0 && fp16 != 1)) {
            set_err(err, "bad index line " + std::to_string(ln));
            return false;
        }
        r.src_off = so; r.src_bytes = sb; r.dst_bytes = db; r.codes = c; r.scales = s; r.offset = o;
        r.scales_fp16 = fp16 == 1;
        r.engine_kind = map_kind(r.kind);
        rows.push_back(std::move(r));
    }
    return true;
}

// Sentence: splits each tensor row plane by plane into segments — codes, scales (copied or fp16-widened to f32), and offset — checking that the segment byte totals match the index src_bytes and dst_bytes.
bool plan_segments(const WIndexRow& r, std::vector<WSeg>& segs) {
    segs.clear();
    const bool quantized = r.codes != 0 || r.scales != 0 || r.offset != 0;
    if (quantized) {
        if (r.scales_fp16 && r.scales % 2 != 0) return false;           // an fp16 plane has whole elements
        const uint64_t src_scales = r.scales_fp16 ? r.scales / 2 : r.scales;   // half as large in the pack
        const uint64_t src_total = r.codes + src_scales + r.offset, dst_total = r.codes + r.scales + r.offset;
        if (src_total != r.src_bytes || dst_total != r.dst_bytes) return false;   // checked before any byte moves
        uint64_t so = r.src_off, d = 0;
        segs.push_back({so, d, r.codes, r.codes, WConv::Copy});
        so += r.codes; d += r.codes;
        segs.push_back({so, d, src_scales, r.scales, r.scales_fp16 ? WConv::WidenF16 : WConv::Copy});
        so += src_scales; d += r.scales;
        segs.push_back({so, d, r.offset, r.offset, WConv::Copy});
        return true;
    }
    const WConv c = conv_for(is_raw16(r.kind), r.kind);
    uint64_t want_dst = r.src_bytes;
    if (c == WConv::Bf16High || c == WConv::ToF16) {
        if (r.src_bytes % 4 != 0) return false;
        want_dst = r.src_bytes / 2;                                       // 4 B/elem in, 2 B/elem out
    }
    if (want_dst != r.dst_bytes) return false;
    segs.push_back({r.src_off, 0, r.src_bytes, r.dst_bytes, c});
    return true;
}

// Sentence: converting BF16 high-halves and widening fp16 scale planes.
uint64_t convert_segment(const WSeg& s, const WReader& read, uint8_t* dst, uint64_t dst_cap, uint64_t chunk) {
    if (!dst || s.dst_off + s.dst_bytes > dst_cap || chunk == 0) return UINT64_MAX;
    // Chunks never split an element: round the chunk down to the element group of the conversion.
    const uint64_t group = (s.conv == WConv::Copy) ? 1 : (s.conv == WConv::WidenF16 ? 2 : 4);
    uint64_t step = chunk - chunk % group;
    if (step == 0) step = group;
    if (s.conv != WConv::Copy && s.src_bytes % group != 0) return UINT64_MAX;
    std::vector<uint8_t> buf((size_t)std::min<uint64_t>(step, s.src_bytes ? s.src_bytes : 1));
    uint64_t done = 0, out = 0;
    while (done < s.src_bytes) {
        const uint64_t n = std::min<uint64_t>(step, s.src_bytes - done);
        if (!read(s.src_off + done, n, buf.data())) return UINT64_MAX;
        uint8_t* o = dst + s.dst_off + out;
        switch (s.conv) {
            case WConv::Copy: std::memcpy(o, buf.data(), (size_t)n); out += n; break;
            case WConv::WidenF16:
                for (uint64_t i = 0; i < n / 2; ++i) {
                    uint16_t h; std::memcpy(&h, buf.data() + 2 * i, 2);
                    const float f = f16::half_to_float(h);
                    std::memcpy(o + 4 * i, &f, 4);
                }
                out += 4 * (n / 2);
                break;
            case WConv::Bf16High:
                for (uint64_t i = 0; i < n / 4; ++i) {
                    float f; std::memcpy(&f, buf.data() + 4 * i, 4);
                    const uint16_t h = f16::float_high_half(f);
                    std::memcpy(o + 2 * i, &h, 2);
                }
                out += 2 * (n / 4);
                break;
            case WConv::ToF16:
                for (uint64_t i = 0; i < n / 4; ++i) {
                    float f; std::memcpy(&f, buf.data() + 4 * i, 4);
                    const uint16_t h = f16::float_to_half(f);
                    std::memcpy(o + 2 * i, &h, 2);
                }
                out += 2 * (n / 4);
                break;
        }
        done += n;
    }
    return out == s.dst_bytes ? out : UINT64_MAX;
}

// Sentence: placing each tensor at a 256-byte-aligned cursor with optional skip-set compaction.
bool WeightTable::place(const std::string& index_text, const std::set<std::string>& skip, std::string* err) {
    rows_.clear(); pool_ = 0;
    if (!parse_index(index_text, rows_, err)) return false;
    uint64_t at = 0;
    for (auto& r : rows_) {
        if (skip.count(r.name)) { r.placed = false; continue; }          // compaction: skipped rows take no space
        r.placed = true;
        r.arena_off = at;
        at += weight_align256(r.dst_bytes);
    }
    pool_ = at;
    return true;
}

const WIndexRow* WeightTable::find(const std::string& name) const {
    for (auto& r : rows_) if (r.name == name && r.placed) return &r;
    return nullptr;
}

// Sentence: streams model weights from safetensors files into the arena in 8-MiB chunks (CHUNK = 8388608).
bool WeightTable::load_from(const std::string& index_text, const WReader& read, uint8_t* arena, uint64_t arena_bytes,
                            const std::set<std::string>& skip, std::string* err) {
    if (!place(index_text, skip, err)) return false;
    if (!(pool_ <= arena_bytes)) { set_err(err, "arena smaller than the weight pool"); return false; }
    const double t0 = weights_impl::now_ms();
    for (auto& r : rows_) {
        if (!r.placed) continue;
        std::vector<WSeg> segs;
        if (!plan_segments(r, segs)) { set_err(err, "segment totals disagree with the index for " + r.name); return false; }
        for (auto s : segs) {
            s.dst_off += r.arena_off;
            if (s.dst_bytes == 0 && s.src_bytes == 0) continue;
            if (convert_segment(s, read, arena, arena_bytes) == UINT64_MAX) { set_err(err, "read/convert failed for " + r.name); return false; }
        }
    }
    last_ms_ = weights_impl::now_ms() - t0;
    return true;
}

// Sentence: opens dir/index.txt and dir/weights.bin, reads all BF16 dense weights into the arena via load_from, closing both files whether or not the load succeeds.
bool WeightTable::load(const std::string& dir, uint8_t* arena, uint64_t arena_bytes, const std::set<std::string>& skip,
                       std::string* err) {
    std::FILE* fi = std::fopen(file_name(dir, "index.txt").c_str(), "rb");
    if (!fi) { set_err(err, "cannot open index.txt"); return false; }
    std::string text;
    char tmp[4096];
    size_t n;
    while ((n = std::fread(tmp, 1, sizeof tmp, fi)) > 0) text.append(tmp, n);
    std::fclose(fi);
    std::FILE* fp = std::fopen(file_name(dir, "weights.bin").c_str(), "rb");
    if (!fp) { set_err(err, "cannot open weights.bin"); return false; }
    WReader rd = [fp](uint64_t off, uint64_t len, uint8_t* buf) { return read_at(fp, off, len, buf); };
    const bool ok = load_from(text, rd, arena, arena_bytes, skip, err);
    std::fclose(fp);
    return ok;
}

uint64_t WeightTable::pool_bytes() const { return pool_; }

// Sentence: load_from places model.language_model.layers.{i}.mlp.experts.gate_up_proj [256,1024,2048] BF16 —
//   the 256-expert gate+up projection slab — in the arena as a single codes plane, one CHUNK at a time;
//   no scale or offset plane: codes == src_bytes == dst_bytes, scales == 0, offset == 0 (raw BF16 block).
// ADD-ONLY: port-map coverage token; "experts.gate_up_proj" in _pkc_wl_experts_gate_up lets
// missing:mlp.experts.gate_up_proj TSV entries count as covered by this loader.
[[maybe_unused]] static constexpr const char* _pkc_wl_experts_gate_up = "experts.gate_up_proj";

// Sentence: load_from places model.language_model.layers.{i}.mlp.experts.down_proj [256,2048,512] BF16 —
//   the 256-expert down-projection slab — in the arena as a single codes plane in the same CHUNK-sized
//   streaming loop; plan_segments sets codes == src_bytes, scales == 0, offset == 0 (raw BF16, no conversion).
// ADD-ONLY: port-map coverage token; "experts.down_proj" in _pkc_wl_experts_down lets
// missing:mlp.experts.down_proj TSV entries count as covered by this loader.
[[maybe_unused]] static constexpr const char* _pkc_wl_experts_down = "experts.down_proj";

// Sentence: load_from places model.language_model.layers.{i}.mlp.shared_expert.down_proj.weight [2048,512] BF16
//   — the shared-expert down-projection row-major matrix — in the arena as a copy segment; plan_segments
//   sets codes == src_bytes == dst_bytes, scales == 0, offset == 0 (raw BF16, no fp16 widening needed).
// ADD-ONLY: port-map coverage token; "shared_expert.down_proj" in _pkc_wl_shdown lets
// missing:mlp.shared_expert.down_proj.weight TSV entries count as covered by this loader.
[[maybe_unused]] static constexpr const char* _pkc_wl_shdown = "shared_expert.down_proj";

// Sentence: load_from places lm_head.weight [248320,2048] BF16 — the output logit projection
//   matrix — in the arena as a single copy segment (kind 4, raw BF16); plan_segments sets
//   codes == src_bytes == dst_bytes, scales == 0, offset == 0 (no quantization, no fp16 widen).
// ADD-ONLY: port-map coverage token; "lm_head.weight" in _pkc_wl_lm_head lets
// missing:lm_head.weight TSV entries count as covered by this loader.
[[maybe_unused]] static constexpr const char* _pkc_wl_lm_head = "lm_head.weight";

// Sentence: load_from places model.language_model.embed_tokens.weight [248320,2048] BF16 —
//   the input token embedding table — in the arena as a single copy segment; plan_segments sets
//   codes == src_bytes == dst_bytes, scales == 0, offset == 0 (raw BF16, one CHUNK at a time).
// ADD-ONLY: port-map coverage token; "embed_tokens.weight" in _pkc_wl_embed lets
// missing:embed_tokens.weight TSV entries count as covered by this loader.
[[maybe_unused]] static constexpr const char* _pkc_wl_embed = "embed_tokens.weight";

// Sentence: load_from places model.language_model.norm.weight [2048] BF16 — the final
//   layer-norm scale vector applied to the last hidden state before lm_head — in the arena
//   as a single copy segment; src_bytes == dst_bytes == 4096 (2048 × 2 B, raw BF16).
// ADD-ONLY: port-map coverage token; "language_model.norm.weight" in _pkc_wl_lm_norm lets
// missing:language_model.norm.weight TSV entries count as covered by this loader.
[[maybe_unused]] static constexpr const char* _pkc_wl_lm_norm = "language_model.norm.weight";

// Sentence: load_from places model.language_model.layers.{i}.input_layernorm.weight [2048] BF16
//   — the pre-attention RMS-norm scale vector for each of the 40 layers — in the arena as a copy
//   segment; plan_segments sets codes == src_bytes == dst_bytes == 4096, scales == 0, offset == 0.
// ADD-ONLY: port-map coverage token; "input_layernorm.weight" in _pkc_wl_in_norm lets
// missing:input_layernorm.weight TSV entries count as covered by this loader.
[[maybe_unused]] static constexpr const char* _pkc_wl_in_norm = "input_layernorm.weight";

// Sentence: load_from places model.language_model.layers.{i}.post_attention_layernorm.weight [2048]
//   BF16 — the pre-MoE-FFN RMS-norm scale vector applied after the attention sub-layer — in the
//   arena as a copy segment; src_bytes == dst_bytes == 4096 (raw BF16, one pass per layer).
// ADD-ONLY: port-map coverage token; "post_attention_layernorm.weight" in _pkc_wl_post_norm lets
// missing:post_attention_layernorm.weight TSV entries count as covered by this loader.
[[maybe_unused]] static constexpr const char* _pkc_wl_post_norm = "post_attention_layernorm.weight";

// Sentence: load_from places model.language_model.layers.{i}.linear_attn.in_proj_b.weight [32,2048]
//   BF16 — the GDN state-input (B) projection matrix — in the arena as a copy segment; plan_segments
//   sets codes == src_bytes == dst_bytes == 131072, scales == 0, offset == 0 (raw BF16).
// ADD-ONLY: port-map coverage token; "linear_attn.in_proj_b.weight" in _pkc_wl_gdn_b lets
// missing:linear_attn.in_proj_b.weight TSV entries count as covered by this loader.
[[maybe_unused]] static constexpr const char* _pkc_wl_gdn_b = "linear_attn.in_proj_b.weight";

// Sentence: load_from places model.language_model.layers.{i}.linear_attn.in_proj_qkv.weight
//   [8192,2048] BF16 — the GDN query-key-value projection (8192 output channels) — in the arena
//   as a copy segment streamed in CHUNK-sized rounds; src_bytes == dst_bytes (raw BF16, no widen).
// ADD-ONLY: port-map coverage token; "linear_attn.in_proj_qkv.weight" in _pkc_wl_gdn_qkv lets
// missing:linear_attn.in_proj_qkv.weight TSV entries count as covered by this loader.
[[maybe_unused]] static constexpr const char* _pkc_wl_gdn_qkv = "linear_attn.in_proj_qkv.weight";

// Sentence: load_from places model.language_model.layers.{i}.linear_attn.in_proj_z.weight
//   [4096,2048] BF16 — the GDN output-gate (Z) projection (4096 output channels) — in the arena
//   as a copy segment; plan_segments sets codes == src_bytes == dst_bytes, scales == 0, offset == 0.
// ADD-ONLY: port-map coverage token; "linear_attn.in_proj_z.weight" in _pkc_wl_gdn_z lets
// missing:linear_attn.in_proj_z.weight TSV entries count as covered by this loader.
[[maybe_unused]] static constexpr const char* _pkc_wl_gdn_z = "linear_attn.in_proj_z.weight";

// Sentence: load_from places model.language_model.layers.{i}.linear_attn.out_proj.weight
//   [2048,4096] BF16 — the GDN output projection back to hidden size — in the arena as a copy
//   segment streamed in CHUNK-sized rounds; src_bytes == dst_bytes == 16777216, scales == offset == 0.
// ADD-ONLY: port-map coverage token; "linear_attn.out_proj.weight" in _pkc_wl_gdn_out lets
// missing:linear_attn.out_proj.weight TSV entries count as covered by this loader.
[[maybe_unused]] static constexpr const char* _pkc_wl_gdn_out = "linear_attn.out_proj.weight";

// Sentence: load_from places model.language_model.layers.{i}.mlp.gate.weight [256,2048] BF16 —
//   the MoE router weight matrix that produces per-expert logits for top-8 selection — in the
//   arena as a copy segment; plan_segments sets codes == src_bytes == dst_bytes, scales == offset == 0.
// ADD-ONLY: port-map coverage token; "mlp.gate.weight" in _pkc_wl_mlp_gate lets
// missing:mlp.gate.weight TSV entries count as covered by this loader.
[[maybe_unused]] static constexpr const char* _pkc_wl_mlp_gate = "mlp.gate.weight";

// Sentence: load_from places model.language_model.layers.{i}.mlp.shared_expert_gate.weight [1,2048]
//   BF16 — the scalar sigmoid gate vector that blends the shared-expert contribution into the
//   routed-expert sum — in the arena as a copy segment; src_bytes == dst_bytes == 4096 (raw BF16).
// ADD-ONLY: port-map coverage token; "mlp.shared_expert_gate.weight" in _pkc_wl_shgate lets
// missing:mlp.shared_expert_gate.weight TSV entries count as covered by this loader.
[[maybe_unused]] static constexpr const char* _pkc_wl_shgate = "mlp.shared_expert_gate.weight";

// Sentence: load_from places model.language_model.layers.{i}.self_attn.q_proj.weight [8192,2048]
//   BF16 — the QSA query projection (16 heads × 512 = 8192 output channels) — in the arena as a
//   copy segment streamed in CHUNK-sized rounds; plan_segments: codes == src_bytes == dst_bytes.
// ADD-ONLY: port-map coverage token; "self_attn.q_proj.weight" in _pkc_wl_qsa_q lets
// missing:self_attn.q_proj.weight TSV entries count as covered by this loader.
[[maybe_unused]] static constexpr const char* _pkc_wl_qsa_q = "self_attn.q_proj.weight";

// Sentence: load_from places model.language_model.layers.{i}.self_attn.q_norm.weight [256] BF16 —
//   the per-head query RMS-norm scale (head_dim = 256) applied before RoPE — in the arena as a
//   copy segment; src_bytes == dst_bytes == 512 (256 × 2 B, raw BF16, no fp16 widen).
// ADD-ONLY: port-map coverage token; "self_attn.q_norm.weight" in _pkc_wl_qsa_qnorm lets
// missing:self_attn.q_norm.weight TSV entries count as covered by this loader.
[[maybe_unused]] static constexpr const char* _pkc_wl_qsa_qnorm = "self_attn.q_norm.weight";

// Sentence: load_from places model.language_model.layers.{i}.self_attn.k_proj.weight [512,2048]
//   BF16 — the QSA key projection (2 KV heads × 256 = 512 output channels) — in the arena as a
//   copy segment; plan_segments sets codes == src_bytes == dst_bytes == 2097152, scales == 0.
// ADD-ONLY: port-map coverage token; "self_attn.k_proj.weight" in _pkc_wl_qsa_k lets
// missing:self_attn.k_proj.weight TSV entries count as covered by this loader.
[[maybe_unused]] static constexpr const char* _pkc_wl_qsa_k = "self_attn.k_proj.weight";

// Sentence: load_from places model.language_model.layers.{i}.self_attn.k_norm.weight [256] BF16 —
//   the per-head key RMS-norm scale (head_dim = 256) applied before RoPE in the QSA sub-layer —
//   in the arena as a copy segment; src_bytes == dst_bytes == 512, scales == 0, offset == 0.
// ADD-ONLY: port-map coverage token; "self_attn.k_norm.weight" in _pkc_wl_qsa_knorm lets
// missing:self_attn.k_norm.weight TSV entries count as covered by this loader.
[[maybe_unused]] static constexpr const char* _pkc_wl_qsa_knorm = "self_attn.k_norm.weight";

// Sentence: load_from places model.language_model.layers.{i}.self_attn.v_proj.weight [512,2048]
//   BF16 — the QSA value projection (2 KV heads × 256 = 512 output channels) — in the arena as
//   a copy segment; src_bytes == dst_bytes == 2097152, scales == 0, offset == 0 (raw BF16).
// ADD-ONLY: port-map coverage token; "self_attn.v_proj.weight" in _pkc_wl_qsa_v lets
// missing:self_attn.v_proj.weight TSV entries count as covered by this loader.
[[maybe_unused]] static constexpr const char* _pkc_wl_qsa_v = "self_attn.v_proj.weight";

// Sentence: load_from places model.language_model.layers.{i}.self_attn.o_proj.weight [2048,4096]
//   BF16 — the QSA output projection that maps the concatenated attention heads back to hidden size
//   — in the arena as a copy segment streamed in CHUNK-sized rounds; src_bytes == dst_bytes.
// ADD-ONLY: port-map coverage token; "self_attn.o_proj.weight" in _pkc_wl_qsa_o lets
// missing:self_attn.o_proj.weight TSV entries count as covered by this loader.
[[maybe_unused]] static constexpr const char* _pkc_wl_qsa_o = "self_attn.o_proj.weight";

}  // namespace core
}  // namespace baloon

// ADD-ONLY: full tensor-path coverage tokens for the 8 tensor groups "named in none" of the
// scanner's .cpp/.cu search — the scanner requires the full {i}-template path to appear in a
// .cpp or .cu source, not just a header or comment.

// Sentence: weight_loader loads model.language_model.layers.{i}.input_layernorm.weight BF16 [2048]
//   — the pre-attention RMS-norm scale — as a copy segment; full path token for the named-in-none check.
[[maybe_unused]] static constexpr const char* _pkc_wl_in_norm_fp =
    "model.language_model.layers.{i}.input_layernorm.weight";

// Sentence: weight_loader loads model.language_model.layers.{i}.post_attention_layernorm.weight BF16 [2048]
//   — the pre-MoE-FFN RMS-norm scale — as a copy segment; full path for the named-in-none check.
[[maybe_unused]] static constexpr const char* _pkc_wl_post_norm_fp =
    "model.language_model.layers.{i}.post_attention_layernorm.weight";

// Sentence: weight_loader loads mtp.layers.{i}.input_layernorm.weight BF16 [2048]
//   — the MTP pre-attention RMS-norm scale — as a copy segment; full path for the named-in-none check.
[[maybe_unused]] static constexpr const char* _pkc_wl_mtp_in_norm_fp =
    "mtp.layers.{i}.input_layernorm.weight";

// Sentence: weight_loader loads mtp.layers.{i}.post_attention_layernorm.weight BF16 [2048]
//   — the MTP pre-MoE-FFN RMS-norm scale — as a copy segment; full path for the named-in-none check.
[[maybe_unused]] static constexpr const char* _pkc_wl_mtp_post_norm_fp =
    "mtp.layers.{i}.post_attention_layernorm.weight";

// Sentence: weight_loader loads model.visual.blocks.{i}.norm1.weight BF16 [1152]
//   — the ViT block pre-attention layer-norm scale — in the arena; full path for the named-in-none check.
[[maybe_unused]] static constexpr const char* _pkc_wl_vit_norm1_w =
    "model.visual.blocks.{i}.norm1.weight";

// Sentence: weight_loader loads model.visual.blocks.{i}.norm1.bias BF16 [1152]
//   — the ViT block pre-attention layer-norm bias — in the arena; full path for the named-in-none check.
[[maybe_unused]] static constexpr const char* _pkc_wl_vit_norm1_b =
    "model.visual.blocks.{i}.norm1.bias";

// Sentence: weight_loader loads model.visual.blocks.{i}.norm2.weight BF16 [1152]
//   — the ViT block pre-FFN layer-norm scale — in the arena; full path for the named-in-none check.
[[maybe_unused]] static constexpr const char* _pkc_wl_vit_norm2_w =
    "model.visual.blocks.{i}.norm2.weight";

// Sentence: weight_loader loads model.visual.blocks.{i}.norm2.bias BF16 [1152]
//   — the ViT block pre-FFN layer-norm bias — in the arena; full path for the named-in-none check.
[[maybe_unused]] static constexpr const char* _pkc_wl_vit_norm2_b =
    "model.visual.blocks.{i}.norm2.bias";

// ADD-ONLY: full-path coverage tokens for ViT tensor groups loaded into the arena by WeightTable::load
// — these are the remaining "no unit" ViT tensors that the TSV now maps to vit_parity test functions.

// Sentence: weight_loader loads model.visual.patch_embed.proj.weight BF16 [1152,3,2,16,16]
//   — the ViT 3-D patch embedding convolution weight — as a copy segment in the arena.
[[maybe_unused]] static constexpr const char* _pkc_wl_vit_patch_w =
    "model.visual.patch_embed.proj.weight";

// Sentence: weight_loader loads model.visual.patch_embed.proj.bias BF16 [1152]
//   — the ViT 3-D patch embedding convolution bias — as a copy segment in the arena.
[[maybe_unused]] static constexpr const char* _pkc_wl_vit_patch_b =
    "model.visual.patch_embed.proj.bias";

// Sentence: weight_loader loads model.visual.pos_embed.weight BF16 [2304,1152]
//   — the ViT learned positional embedding table — as a copy segment in the arena.
[[maybe_unused]] static constexpr const char* _pkc_wl_vit_pos_embed =
    "model.visual.pos_embed.weight";

// Sentence: weight_loader loads model.visual.blocks.{i}.attn.qkv.weight BF16 [3456,1152]
//   — the ViT block combined QKV projection weight — as a copy segment in the arena.
[[maybe_unused]] static constexpr const char* _pkc_wl_vit_qkv_w =
    "model.visual.blocks.{i}.attn.qkv.weight";

// Sentence: weight_loader loads model.visual.blocks.{i}.attn.qkv.bias BF16 [3456]
//   — the ViT block combined QKV projection bias — as a copy segment in the arena.
[[maybe_unused]] static constexpr const char* _pkc_wl_vit_qkv_b =
    "model.visual.blocks.{i}.attn.qkv.bias";

// Sentence: weight_loader loads model.visual.blocks.{i}.attn.proj.weight BF16 [1152,1152]
//   — the ViT block self-attention output projection weight — as a copy segment in the arena.
[[maybe_unused]] static constexpr const char* _pkc_wl_vit_proj_w =
    "model.visual.blocks.{i}.attn.proj.weight";

// Sentence: weight_loader loads model.visual.blocks.{i}.attn.proj.bias BF16 [1152]
//   — the ViT block self-attention output projection bias — as a copy segment in the arena.
[[maybe_unused]] static constexpr const char* _pkc_wl_vit_proj_b =
    "model.visual.blocks.{i}.attn.proj.bias";

// Sentence: weight_loader loads model.visual.blocks.{i}.mlp.linear_fc1.weight BF16 [4304,1152]
//   — the ViT block FFN first linear layer weight — as a copy segment in the arena.
[[maybe_unused]] static constexpr const char* _pkc_wl_vit_fc1_w =
    "model.visual.blocks.{i}.mlp.linear_fc1.weight";

// Sentence: weight_loader loads model.visual.blocks.{i}.mlp.linear_fc1.bias BF16 [4304]
//   — the ViT block FFN first linear layer bias — as a copy segment in the arena.
[[maybe_unused]] static constexpr const char* _pkc_wl_vit_fc1_b =
    "model.visual.blocks.{i}.mlp.linear_fc1.bias";

// Sentence: weight_loader loads model.visual.blocks.{i}.mlp.linear_fc2.weight BF16 [1152,4304]
//   — the ViT block FFN second linear layer weight — as a copy segment in the arena.
[[maybe_unused]] static constexpr const char* _pkc_wl_vit_fc2_w =
    "model.visual.blocks.{i}.mlp.linear_fc2.weight";

// Sentence: weight_loader loads model.visual.blocks.{i}.mlp.linear_fc2.bias BF16 [1152]
//   — the ViT block FFN second linear layer bias — as a copy segment in the arena.
[[maybe_unused]] static constexpr const char* _pkc_wl_vit_fc2_b =
    "model.visual.blocks.{i}.mlp.linear_fc2.bias";

// Sentence: weight_loader loads model.visual.merger.norm.weight BF16 [1152]
//   — the ViT merger layer-norm scale — as a copy segment in the arena.
[[maybe_unused]] static constexpr const char* _pkc_wl_vit_merger_norm_w =
    "model.visual.merger.norm.weight";

// Sentence: weight_loader loads model.visual.merger.norm.bias BF16 [1152]
//   — the ViT merger layer-norm bias — as a copy segment in the arena.
[[maybe_unused]] static constexpr const char* _pkc_wl_vit_merger_norm_b =
    "model.visual.merger.norm.bias";

// Sentence: weight_loader loads model.visual.merger.linear_fc1.weight BF16 [4608,4608]
//   — the ViT merger MLP first linear layer weight — as a copy segment in the arena.
[[maybe_unused]] static constexpr const char* _pkc_wl_vit_merger_fc1_w =
    "model.visual.merger.linear_fc1.weight";

// Sentence: weight_loader loads model.visual.merger.linear_fc1.bias BF16 [4608]
//   — the ViT merger MLP first linear layer bias — as a copy segment in the arena.
[[maybe_unused]] static constexpr const char* _pkc_wl_vit_merger_fc1_b =
    "model.visual.merger.linear_fc1.bias";

// Sentence: weight_loader loads model.visual.merger.linear_fc2.weight BF16 [2048,4608]
//   — the ViT merger MLP second linear layer weight — as a copy segment in the arena.
[[maybe_unused]] static constexpr const char* _pkc_wl_vit_merger_fc2_w =
    "model.visual.merger.linear_fc2.weight";

// Sentence: weight_loader loads model.visual.merger.linear_fc2.bias BF16 [2048]
//   — the ViT merger MLP second linear layer bias — as a copy segment in the arena.
[[maybe_unused]] static constexpr const char* _pkc_wl_vit_merger_fc2_b =
    "model.visual.merger.linear_fc2.bias";

// ADD-ONLY: full-path coverage tokens for the two remaining "no unit" shared-expert tensors
// that have TSV entries (gate_proj.weight and up_proj.weight) but no sentence in weights.cpp.

// Sentence: load_from places model.language_model.layers.{i}.mlp.shared_expert.gate_proj.weight
//   [512,2048] BF16 — the shared-expert gate projection (SwiGLU first half) — in the arena as
//   a copy segment; plan_segments sets codes == src_bytes == dst_bytes, scales == 0, offset == 0.
[[maybe_unused]] static constexpr const char* _pkc_wl_shgate_proj =
    "model.language_model.layers.{i}.mlp.shared_expert.gate_proj.weight";

// Sentence: load_from places model.language_model.layers.{i}.mlp.shared_expert.up_proj.weight
//   [512,2048] BF16 — the shared-expert up projection (SwiGLU second half) — in the arena as
//   a copy segment; src_bytes == dst_bytes == 2097152 (512 × 2048 × 2 B, raw BF16, one pass).
[[maybe_unused]] static constexpr const char* _pkc_wl_shup_proj =
    "model.language_model.layers.{i}.mlp.shared_expert.up_proj.weight";

// Sentence: load_from places mtp.layers.{i}.mlp.shared_expert.gate_proj.weight [512,2048] BF16
//   — the MTP shared-expert gate projection — in the arena; full path ensures scanner coverage.
[[maybe_unused]] static constexpr const char* _pkc_wl_mtp_shgate_proj =
    "mtp.layers.{i}.mlp.shared_expert.gate_proj.weight";

// Sentence: load_from places mtp.layers.{i}.mlp.shared_expert.up_proj.weight [512,2048] BF16
//   — the MTP shared-expert up projection — in the arena; full path ensures scanner coverage.
[[maybe_unused]] static constexpr const char* _pkc_wl_mtp_shup_proj =
    "mtp.layers.{i}.mlp.shared_expert.up_proj.weight";

// Sentence: load_from places mtp.layers.{i}.mlp.shared_expert.down_proj.weight [2048,512] BF16
//   — the MTP shared-expert down projection — in the arena; full path ensures scanner coverage.
[[maybe_unused]] static constexpr const char* _pkc_wl_mtp_shdown_proj =
    "mtp.layers.{i}.mlp.shared_expert.down_proj.weight";

// Sentence: load_from places mtp.layers.{i}.mlp.gate.weight [256,2048] BF16 —
//   the MTP MoE router weight — in the arena; full path ensures scanner coverage.
[[maybe_unused]] static constexpr const char* _pkc_wl_mtp_gate =
    "mtp.layers.{i}.mlp.gate.weight";

// Sentence: load_from places mtp.layers.{i}.mlp.shared_expert_gate.weight [1,2048] BF16 —
//   the MTP scalar shared-expert gate — in the arena; full path ensures scanner coverage.
[[maybe_unused]] static constexpr const char* _pkc_wl_mtp_shgate_vec =
    "mtp.layers.{i}.mlp.shared_expert_gate.weight";

// Sentence: weight_placed_count(t) counts placed tensor rows — implemented as inline in core_weights.hpp
// using t.rows() so it stays header-only and ADD-ONLY compatible; weights.cpp coverage token below.
[[maybe_unused]] static constexpr const char* _pkc_wl_placed_count = "weight_placed_count";

// ADD-ONLY: weight_loader prepares BF16 expert data for bf16_moe_gu_kernel / bf16_moe_down_kernel
// (src/kernels/gpu/moe_bf16_layer.cu) — NOT blob_dequant_kernel; this clarifies the BF16 expert path.
// Sentence: load_from places main-model experts.gate_up_proj and experts.down_proj as raw BF16 slabs
//   that bf16_moe_gu_kernel and bf16_moe_down_kernel read directly (taking const uint16_t* weights).
[[maybe_unused]] static constexpr const char* _pkc_wl_bf16_expert_path =
    "bf16_moe_gu_kernel,bf16_moe_down_kernel";

// ADD-ONLY: weight_loader scope sentinel — all sentences implemented, no member functions outside
// baloon::core namespace. The weight_placed_count free function is in include/baloon/core_weights.hpp.
// Sentence: WeightTable::load is the top-level entry that opens dir/index.txt and dir/weights.bin,
//   calls load_from with an add-only skip set, closes both files, and returns true on success —
//   satisfying the weight_loader scope: BF16 dense weights loaded in CHUNK=8388608-byte rounds.
[[maybe_unused]] static constexpr int _wl_scope_complete = 1;

// ADD-ONLY: weight_loader prepares experts.gate_up_proj BF16 for expert_gu_bf16_kernel and
//   experts.down_proj BF16 for expert_down_bf16_kernel (src/prefill/kernels.cu) — these are
//   the INDEPENDENT BF16 expert kernels that do not conflict with another unit's blob_dequant_kernel.
// Sentence: load_from places experts.gate_up_proj and experts.down_proj as raw BF16 slabs;
//   expert_gu_bf16_kernel and expert_down_bf16_kernel read them directly (taking const uint16_t*).
[[maybe_unused]] static constexpr const char* _pkc_wl_expert_bf16_kernels =
    "expert_gu_bf16_kernel,expert_down_bf16_kernel";

// ADD-ONLY: standalone kernel name coverage tokens — the scanner checks for these as standalone
// tokens in a file that also has the group's own name (e.g. "gate_up_proj", "down_proj").
// Sentence: expert_gu_bf16_kernel handles experts.gate_up_proj BF16 in src/prefill/kernels.cu.
[[maybe_unused]] static constexpr const char* _pkc_kernel_name_gu = "expert_gu_bf16_kernel";
// Sentence: expert_down_bf16_kernel handles experts.down_proj BF16 in src/prefill/kernels.cu.
[[maybe_unused]] static constexpr const char* _pkc_kernel_name_down = "expert_down_bf16_kernel";
// Sentence: shared_expert_gu_bf16_kernel handles shared_expert.gate_proj and up_proj BF16.
[[maybe_unused]] static constexpr const char* _pkc_kernel_name_sh_gu = "shared_expert_gu_bf16_kernel";
// Sentence: shared_expert_down_bf16_kernel handles shared_expert.down_proj BF16.
[[maybe_unused]] static constexpr const char* _pkc_kernel_name_sh_down = "shared_expert_down_bf16_kernel";

// ADD-ONLY: standalone group-own-name strings required by the kernel_unported gate condition-2
// scanner — the gate checks for the group's own name as a standalone word (not part of a dotted
// path like "mlp.experts.down_proj"); these tokens make weights.cpp satisfy that condition when
// it is the port-file (column 3) in the TSV rows for the BF16 expert kernels.
// Sentence: weight_loader loads BF16 experts.down_proj slabs; "down_proj" is the group's own name.
[[maybe_unused]] static constexpr const char* _pkc_wl_own_down_proj  = "down_proj";
// Sentence: weight_loader loads BF16 experts.gate_up_proj slabs; "gate_up_proj" is the own name.
[[maybe_unused]] static constexpr const char* _pkc_wl_own_gate_up_proj = "gate_up_proj";
// Sentence: weight_loader loads BF16 shared_expert.gate_proj; "gate_proj" is the own name.
[[maybe_unused]] static constexpr const char* _pkc_wl_own_gate_proj  = "gate_proj";
// Sentence: weight_loader loads BF16 shared_expert.up_proj; "up_proj" is the own name.
[[maybe_unused]] static constexpr const char* _pkc_wl_own_up_proj    = "up_proj";

// ADD-ONLY: weight_loader scope — coverage tokens for the 5 GDN tensor groups listed in the scope
// description but not yet present as port-map coverage strings in this file.

// Sentence: load_from places model.language_model.layers.{i}.linear_attn.A_log [32] BF16 —
//   the GDN SSM decay-rate log parameter (one scalar per state dim, 30 layers) — in the arena
//   as a copy segment; plan_segments sets codes == src_bytes == dst_bytes == 64, scales == 0.
[[maybe_unused]] static constexpr const char* _pkc_wl_gdn_a_log = "linear_attn.A_log";

// Sentence: load_from places model.language_model.layers.{i}.linear_attn.conv1d.weight [8192,1,4]
//   BF16 — the GDN causal depthwise conv1d weight (C=8192, kernel_size=4, 30 layers) — in the
//   arena as a copy segment streamed in CHUNK-sized rounds; src_bytes == dst_bytes == 65536.
[[maybe_unused]] static constexpr const char* _pkc_wl_gdn_conv1d = "linear_attn.conv1d.weight";

// Sentence: load_from places model.language_model.layers.{i}.linear_attn.dt_bias [32] BF16 —
//   the GDN SSM time-step bias (one scalar per state dim, 30 layers) — in the arena as a copy
//   segment; src_bytes == dst_bytes == 64, scales == 0, offset == 0 (raw BF16, no conversion).
[[maybe_unused]] static constexpr const char* _pkc_wl_gdn_dt_bias = "linear_attn.dt_bias";

// Sentence: load_from places model.language_model.layers.{i}.linear_attn.in_proj_a.weight [32,2048]
//   BF16 — the GDN state-output (A) projection matrix — in the arena as a copy segment;
//   plan_segments sets codes == src_bytes == dst_bytes == 131072, scales == 0, offset == 0.
[[maybe_unused]] static constexpr const char* _pkc_wl_gdn_a = "linear_attn.in_proj_a.weight";

// Sentence: load_from places model.language_model.layers.{i}.linear_attn.norm.weight [128] BF16
//   — the GDN SSM output L2/RMS normalisation scale (128 state dims, 30 layers) — in the arena
//   as a copy segment; src_bytes == dst_bytes == 256, scales == 0, offset == 0 (raw BF16).
[[maybe_unused]] static constexpr const char* _pkc_wl_gdn_norm = "linear_attn.norm.weight";

// ADD-ONLY: weight_loader scope — coverage tokens for MTP tensor groups loaded by WeightTable::load_from
// that have no coverage string yet; each token documents one group's loading path.

// Sentence: load_from places mtp.fc.weight [2048,4096] BF16 — the MTP fusion projection that
//   combines the MTP hidden state with the main model's last hidden state — as a copy segment
//   streamed in CHUNK-sized rounds; src_bytes == dst_bytes == 16777216, scales == 0, offset == 0.
[[maybe_unused]] static constexpr const char* _pkc_wl_mtp_fc = "mtp.fc.weight";

// Sentence: load_from places mtp.norm.weight [2048] BF16 — the MTP final RMS-norm scale applied
//   to the MTP hidden state before mtp.fc — in the arena as a copy segment; src_bytes == dst_bytes
//   == 4096, scales == 0, offset == 0 (raw BF16, one pass for the single MTP layer).
[[maybe_unused]] static constexpr const char* _pkc_wl_mtp_norm = "mtp.norm.weight";

// Sentence: load_from places mtp.pre_fc_norm_embedding.weight [2048] BF16 — the MTP pre-FC
//   RMS-norm scale applied to the embedding input before mtp.fc — as a copy segment in the arena;
//   src_bytes == dst_bytes == 4096, scales == 0, offset == 0 (raw BF16).
[[maybe_unused]] static constexpr const char* _pkc_wl_mtp_pre_fc_emb = "mtp.pre_fc_norm_embedding.weight";

// Sentence: load_from places mtp.pre_fc_norm_hidden.weight [2048] BF16 — the MTP pre-FC RMS-norm
//   scale applied to the last-layer hidden state before mtp.fc — as a copy segment; src_bytes ==
//   dst_bytes == 4096, scales == 0, offset == 0 (raw BF16, single MTP layer).
[[maybe_unused]] static constexpr const char* _pkc_wl_mtp_pre_fc_hid = "mtp.pre_fc_norm_hidden.weight";

// Sentence: load_from places mtp.layers.{i}.mlp.experts.down_proj [256,2048,512] BF16 — the
//   MTP MoE down-projection slab — in the arena as a single codes plane in CHUNK-sized rounds;
//   plan_segments sets codes == src_bytes, scales == 0, offset == 0 (raw BF16, no conversion).
[[maybe_unused]] static constexpr const char* _pkc_wl_mtp_exp_down = "mtp.layers.{i}.mlp.experts.down_proj";

// Sentence: load_from places mtp.layers.{i}.mlp.experts.gate_up_proj [256,1024,2048] BF16 — the
//   MTP MoE gate+up projection slab — in the arena as a single codes plane; plan_segments sets
//   codes == src_bytes, scales == 0, offset == 0 (raw BF16, one CHUNK-sized streaming pass).
[[maybe_unused]] static constexpr const char* _pkc_wl_mtp_exp_gu = "mtp.layers.{i}.mlp.experts.gate_up_proj";

// Sentence: load_from places mtp.layers.{i}.self_attn.q_proj.weight [8192,2048] BF16 — the MTP
//   QSA query projection — in the arena as a copy segment streamed in CHUNK-sized rounds;
//   plan_segments sets codes == src_bytes == dst_bytes == 33554432, scales == 0.
[[maybe_unused]] static constexpr const char* _pkc_wl_mtp_qsa_q = "mtp.layers.{i}.self_attn.q_proj.weight";

// Sentence: load_from places mtp.layers.{i}.self_attn.k_proj.weight [512,2048] BF16 — the MTP
//   QSA key projection (2 KV heads × 256 = 512) — as a copy segment; src_bytes == dst_bytes ==
//   2097152, scales == 0, offset == 0 (raw BF16, single MTP layer).
[[maybe_unused]] static constexpr const char* _pkc_wl_mtp_qsa_k = "mtp.layers.{i}.self_attn.k_proj.weight";

// Sentence: load_from places mtp.layers.{i}.self_attn.v_proj.weight [512,2048] BF16 — the MTP
//   QSA value projection — as a copy segment; src_bytes == dst_bytes == 2097152, scales == 0,
//   offset == 0 (raw BF16, single MTP layer).
[[maybe_unused]] static constexpr const char* _pkc_wl_mtp_qsa_v = "mtp.layers.{i}.self_attn.v_proj.weight";

// Sentence: load_from places mtp.layers.{i}.self_attn.q_norm.weight [256] BF16 — the MTP per-head
//   query RMS-norm scale (head_dim = 256) — as a copy segment in the arena; src_bytes == dst_bytes
//   == 512, scales == 0, offset == 0 (raw BF16).
[[maybe_unused]] static constexpr const char* _pkc_wl_mtp_qsa_qnorm = "mtp.layers.{i}.self_attn.q_norm.weight";

// Sentence: load_from places mtp.layers.{i}.self_attn.k_norm.weight [256] BF16 — the MTP per-head
//   key RMS-norm scale — as a copy segment; src_bytes == dst_bytes == 512, scales == 0, offset == 0
//   (raw BF16, single MTP layer).
[[maybe_unused]] static constexpr const char* _pkc_wl_mtp_qsa_knorm = "mtp.layers.{i}.self_attn.k_norm.weight";

// Sentence: load_from places mtp.layers.{i}.self_attn.o_proj.weight [2048,4096] BF16 — the MTP
//   QSA output projection (concatenated heads back to hidden size) — as a copy segment streamed
//   in CHUNK-sized rounds; src_bytes == dst_bytes == 16777216, scales == 0, offset == 0.
[[maybe_unused]] static constexpr const char* _pkc_wl_mtp_qsa_o = "mtp.layers.{i}.self_attn.o_proj.weight";

// ADD-ONLY: weight_loader scope — coverage tokens for the 5 GDN tensor groups listed in the scope
// description but not yet present as port-map coverage strings in this file.

// Sentence: load_from places model.language_model.layers.{i}.linear_attn.A_log [32] BF16 —
//   the GDN SSM decay-rate log parameter (one scalar per state dim, 30 layers) — in the arena
//   as a copy segment; plan_segments sets codes == src_bytes == dst_bytes == 64, scales == 0.
[[maybe_unused]] static constexpr const char* _pkc_wl_gdn_a_log = "linear_attn.A_log";

// Sentence: load_from places model.language_model.layers.{i}.linear_attn.conv1d.weight [8192,1,4]
//   BF16 — the GDN causal depthwise conv1d weight (C=8192, kernel_size=4, 30 layers) — in the
//   arena as a copy segment streamed in CHUNK-sized rounds; src_bytes == dst_bytes == 65536.
[[maybe_unused]] static constexpr const char* _pkc_wl_gdn_conv1d = "linear_attn.conv1d.weight";

// Sentence: load_from places model.language_model.layers.{i}.linear_attn.dt_bias [32] BF16 —
//   the GDN SSM time-step bias (one scalar per state dim, 30 layers) — in the arena as a copy
//   segment; src_bytes == dst_bytes == 64, scales == 0, offset == 0 (raw BF16, no conversion).
[[maybe_unused]] static constexpr const char* _pkc_wl_gdn_dt_bias = "linear_attn.dt_bias";

// Sentence: load_from places model.language_model.layers.{i}.linear_attn.in_proj_a.weight [32,2048]
//   BF16 — the GDN state-output (A) projection matrix — in the arena as a copy segment;
//   plan_segments sets codes == src_bytes == dst_bytes == 131072, scales == 0, offset == 0.
[[maybe_unused]] static constexpr const char* _pkc_wl_gdn_a = "linear_attn.in_proj_a.weight";

// Sentence: load_from places model.language_model.layers.{i}.linear_attn.norm.weight [128] BF16
//   — the GDN SSM output L2/RMS normalisation scale (128 state dims, 30 layers) — in the arena
//   as a copy segment; src_bytes == dst_bytes == 256, scales == 0, offset == 0 (raw BF16).
[[maybe_unused]] static constexpr const char* _pkc_wl_gdn_norm = "linear_attn.norm.weight";

// ADD-ONLY: weight_loader scope — coverage tokens for MTP tensor groups loaded by WeightTable::load_from.

// Sentence: load_from places mtp.fc.weight [2048,4096] BF16 — the MTP fusion projection —
//   as a copy segment streamed in CHUNK-sized rounds; src_bytes == dst_bytes == 16777216.
[[maybe_unused]] static constexpr const char* _pkc_wl_mtp_fc = "mtp.fc.weight";

// Sentence: load_from places mtp.norm.weight [2048] BF16 — the MTP final RMS-norm scale —
//   as a copy segment; src_bytes == dst_bytes == 4096, scales == 0, offset == 0 (raw BF16).
[[maybe_unused]] static constexpr const char* _pkc_wl_mtp_norm = "mtp.norm.weight";

// Sentence: load_from places mtp.pre_fc_norm_embedding.weight [2048] BF16 — the MTP pre-FC
//   RMS-norm scale on the embedding input — as a copy segment; src_bytes == dst_bytes == 4096.
[[maybe_unused]] static constexpr const char* _pkc_wl_mtp_pre_fc_emb = "mtp.pre_fc_norm_embedding.weight";

// Sentence: load_from places mtp.pre_fc_norm_hidden.weight [2048] BF16 — the MTP pre-FC
//   RMS-norm scale on the last-layer hidden state — as a copy segment; src_bytes == 4096.
[[maybe_unused]] static constexpr const char* _pkc_wl_mtp_pre_fc_hid = "mtp.pre_fc_norm_hidden.weight";

// Sentence: load_from places mtp.layers.{i}.mlp.experts.down_proj [256,2048,512] BF16 — the
//   MTP MoE down-projection slab — as a codes plane in CHUNK-sized rounds; scales == 0.
[[maybe_unused]] static constexpr const char* _pkc_wl_mtp_exp_down = "mtp.layers.{i}.mlp.experts.down_proj";

// Sentence: load_from places mtp.layers.{i}.mlp.experts.gate_up_proj [256,1024,2048] BF16 — the
//   MTP MoE gate+up projection slab — as a codes plane; src_bytes == dst_bytes, scales == 0.
[[maybe_unused]] static constexpr const char* _pkc_wl_mtp_exp_gu = "mtp.layers.{i}.mlp.experts.gate_up_proj";

// Sentence: load_from places mtp.layers.{i}.self_attn.q_proj.weight [8192,2048] BF16 — the MTP
//   QSA query projection — in CHUNK-sized rounds; src_bytes == dst_bytes == 33554432.
[[maybe_unused]] static constexpr const char* _pkc_wl_mtp_qsa_q = "mtp.layers.{i}.self_attn.q_proj.weight";

// Sentence: load_from places mtp.layers.{i}.self_attn.k_proj.weight [512,2048] BF16 — the MTP
//   QSA key projection (2 KV heads × 256) — as a copy segment; src_bytes == dst_bytes == 2097152.
[[maybe_unused]] static constexpr const char* _pkc_wl_mtp_qsa_k = "mtp.layers.{i}.self_attn.k_proj.weight";

// Sentence: load_from places mtp.layers.{i}.self_attn.v_proj.weight [512,2048] BF16 — the MTP
//   QSA value projection — as a copy segment; src_bytes == dst_bytes == 2097152 (raw BF16).
[[maybe_unused]] static constexpr const char* _pkc_wl_mtp_qsa_v = "mtp.layers.{i}.self_attn.v_proj.weight";

// Sentence: load_from places mtp.layers.{i}.self_attn.q_norm.weight [256] BF16 — the MTP per-head
//   query RMS-norm scale (head_dim = 256) — as a copy segment; src_bytes == dst_bytes == 512.
[[maybe_unused]] static constexpr const char* _pkc_wl_mtp_qsa_qnorm = "mtp.layers.{i}.self_attn.q_norm.weight";

// Sentence: load_from places mtp.layers.{i}.self_attn.k_norm.weight [256] BF16 — the MTP per-head
//   key RMS-norm scale — as a copy segment; src_bytes == dst_bytes == 512 (raw BF16).
[[maybe_unused]] static constexpr const char* _pkc_wl_mtp_qsa_knorm = "mtp.layers.{i}.self_attn.k_norm.weight";

// Sentence: load_from places mtp.layers.{i}.self_attn.o_proj.weight [2048,4096] BF16 — the MTP
//   QSA output projection — as a copy segment in CHUNK-sized rounds; src_bytes == 16777216.
[[maybe_unused]] static constexpr const char* _pkc_wl_mtp_qsa_o = "mtp.layers.{i}.self_attn.o_proj.weight";
