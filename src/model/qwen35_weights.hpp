// qwen35_weights.hpp - weights part of the hybrid GDN / gated full attention / MoE text model (HF safetensors, bf16).
// Reads MODEL_DIR/config.json and every *.safetensors header, uploads every text-path tensor group to the device that runs
// its layer, and hands the gdn / attention / moe / driver parts one LayerWeights per layer with typed device pointers.
//   Matrices stay BF16, row-major [out, in]: what the bf16-weight x f32-activation mmvf kernel reads.
//   Vectors become f32 with the load-time fix-ups applied: (1+w) for input/post/final/q/k norms (NOT linear_attn.norm),
//   ssm_a = -exp(A_log), and, with LoadOptions::permute_gdn_value_heads, the GDN value-head permutation.
//   visual.* and mtp.* are never loaded.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace baloon {
namespace qwen35 {

// ============================================================ config.json
// Read from text_config when present (multimodal checkpoints), else from the root object.
struct Config {
    int hidden_size = 0, num_hidden_layers = 0, vocab_size = 0;
    int num_experts = 0, num_experts_per_tok = 0, moe_intermediate_size = 0, shared_expert_intermediate_size = 0;
    int num_attention_heads = 0, num_key_value_heads = 0, head_dim = 0;
    int linear_num_key_heads = 0, linear_num_value_heads = 0, linear_key_head_dim = 0, linear_value_head_dim = 0;
    int linear_conv_kernel_dim = 0, full_attention_interval = 0;
    double rms_norm_eps = 0, rope_theta = 0, partial_rotary_factor = 1;
    bool tie_word_embeddings = false;
    std::vector<uint8_t> full_attention;  // per layer: 1 = full_attention, 0 = linear_attention (layer_types, else the interval)
    std::vector<std::string> layer_types; // per layer: "full_attention" / "linear_attention", as config.json names them

    int lin_q_dim() const { return linear_num_key_heads * linear_key_head_dim; }      // 2048
    int lin_k_dim() const { return linear_num_key_heads * linear_key_head_dim; }      // 2048
    int lin_v_dim() const { return linear_num_value_heads * linear_value_head_dim; }  // 4096
    int lin_qkv_dim() const { return lin_q_dim() + lin_k_dim() + lin_v_dim(); }      // 8192: q | k | v after the conv
    int q_proj_rows() const { return num_attention_heads * head_dim * 2; }            // 8192: per head [q head_dim | gate head_dim]
    int kv_dim() const { return num_key_value_heads * head_dim; }                     // 512
    int attn_out_dim() const { return num_attention_heads * head_dim; }               // 4096
};
bool parse_config(const std::string& json_text, Config& cfg, std::string& err);
bool read_config(const std::string& model_dir, Config& cfg, std::string& err);

// ============================================================ safetensors headers
struct TensorInfo {
    std::string file, dtype;
    std::vector<int64_t> shape;
    uint64_t offset = 0, bytes = 0;  // absolute byte offset of the data in `file`, and its length
    size_t numel() const { size_t n = 1; for (int64_t d : shape) n *= (size_t)d; return n; }
};
using TensorIndex = std::map<std::string, TensorInfo>;
size_t dtype_size(const std::string& dtype);  // 0 for an unknown dtype
// header_json is the JSON after the 8-byte length; data_start = 8 + its length.
bool parse_safetensors_header(const std::string& file, const std::string& header_json, uint64_t data_start, uint64_t file_size,
                              TensorIndex& index, std::string& err);
bool read_safetensors_headers(const std::string& model_dir, TensorIndex& index, std::vector<std::string>& shards, std::string& err);
// The text model's name prefix, e.g. "model.language_model.": what precedes "embed_tokens.weight". Empty when absent.
std::string text_prefix(const TensorIndex& index);

// ============================================================ device placement and per-layer pointers
// Layer l runs on device l * num_devices / num_layers (contiguous, even split). embed_tokens lives on device 0;
// norm and lm_head on the device of the last layer.
int device_of_layer(int layer, int num_layers, int num_devices);

#define BALOON_QWEN35_GDNWEIGHTS_COMPAT  // signals qwen35_gdn.hpp to skip its own GdnWeights definition
struct GdnWeights {           // linear_attention layers
    const uint16_t* in_proj_qkv = nullptr;  // BF16 [lin_qkv_dim, H]
    const uint16_t* in_proj_z = nullptr;    // BF16 [lin_v_dim, H]
    const uint16_t* in_proj_a = nullptr;    // BF16 [Hv, H]
    const uint16_t* in_proj_b = nullptr;    // BF16 [Hv, H]
    const uint16_t* out_proj = nullptr;     // BF16 [H, lin_v_dim]
    const float* conv1d = nullptr;          // f32 [lin_qkv_dim][conv_kernel]
    const float* dt_bias = nullptr;         // f32 [Hv]
    const float* ssm_a = nullptr;           // f32 [Hv] = -exp(A_log)
    const float* a_neg = nullptr;           // alias for ssm_a; name used by qwen35_gdn.hpp forward kernels
    const float* norm = nullptr;            // f32 [linear_value_head_dim], used as is (no 1+w)
};
struct AttnWeights {          // full_attention layers
    const uint16_t* q_proj = nullptr;       // BF16 [heads * 2 * head_dim, H]: per head [q | gate]
    const uint16_t* k_proj = nullptr;       // BF16 [kv_heads * head_dim, H]
    const uint16_t* v_proj = nullptr;       // BF16 [kv_heads * head_dim, H]
    const uint16_t* o_proj = nullptr;       // BF16 [H, heads * head_dim]
    const float* q_norm = nullptr;          // f32 [head_dim] = 1 + w
    const float* k_norm = nullptr;          // f32 [head_dim] = 1 + w
};
struct MoeWeights {           // every layer
    const uint16_t* gate = nullptr;               // BF16 [E, H] router
    const uint16_t* gate_up_proj = nullptr;       // BF16 [E, 2*MI, H]: rows 0..MI-1 gate, MI..2MI-1 up
    const uint16_t* down_proj = nullptr;          // BF16 [E, H, MI]
    const uint16_t* shared_gate_proj = nullptr;   // BF16 [SI, H]
    const uint16_t* shared_up_proj = nullptr;     // BF16 [SI, H]
    const uint16_t* shared_down_proj = nullptr;   // BF16 [H, SI]
    const uint16_t* shared_expert_gate = nullptr; // BF16 [1, H]
    // gate_up_proj split per expert at load: expert_gate[e] = rows 0..MI-1 of [e], expert_up[e] = rows MI..2MI-1 of [e]
    // (each BF16 [MI, H]); expert_down[e] = down_proj[e] (BF16 [H, MI]). Views into the tensors above, nothing copied.
    std::vector<const uint16_t*> expert_gate, expert_up, expert_down;
};
// Fills m.expert_gate / expert_up / expert_down from m.gate_up_proj and m.down_proj: E experts, MI = moe_intermediate_size.
void split_gate_up(MoeWeights& m, int experts, int moe_intermediate, int hidden);
struct LayerWeights {
    int index = 0, device = 0;
    bool full_attention = false;
    const float* input_norm = nullptr;  // f32 [H] = 1 + w
    const float* post_norm = nullptr;   // f32 [H] = 1 + w
    GdnWeights gdn;                     // set when !full_attention
    AttnWeights attn;                   // set when full_attention
    MoeWeights moe;
};
struct ModelWeights {
    Config cfg;
    std::string prefix;
    int num_devices = 0;
    bool gdn_value_heads_permuted = false;
    const uint16_t* embed_tokens = nullptr;  // BF16 [V, H], on embed_device
    const uint16_t* lm_head = nullptr;       // BF16 [V, H], on head_device
    const float* final_norm = nullptr;       // f32 [H] = 1 + w, on head_device
    int embed_device = 0, head_device = 0;
    std::vector<LayerWeights> layers;
    std::map<std::string, std::vector<int>> layers_by_type;  // layer_types value -> ascending layer indices
    std::vector<uint64_t> device_bytes;      // bytes allocated per device
    size_t tensors_loaded = 0, tensors_unloaded = 0;
    size_t tensors_unloaded_unmeasured = 0;  // of tensors_unloaded: visual.* / mtp.* names skipped_groups() does not list
    std::vector<std::pair<int, void*>> allocations;  // (device, pointer), released by free_weights
    // Every loaded text-path group as uploaded BF16, by its exact checkpoint name: the matrices are the pointers above; each
    // vector group (norms, A_log, dt_bias, conv1d, linear_attn.norm) also gets its raw BF16 bytes uploaded beside its f32
    // derived form, with the same GDN value-head permutation applied.
    std::map<std::string, const uint16_t*> bf16_groups;
};

// ============================================================ the text-path groups, by exact name
// Every text-path tensor group of the checkpoint at /tmp/model, named exactly as its safetensors headers name it ("{i}" is
// the layer index), with the shape measured from those headers. The loaders take every name from this table.
enum Group {
    G_LM_HEAD, G_EMBED_TOKENS, G_FINAL_NORM,
    G_INPUT_NORM, G_POST_NORM,
    G_LA_A_LOG, G_LA_CONV1D, G_LA_DT_BIAS, G_LA_IN_PROJ_A, G_LA_IN_PROJ_B, G_LA_IN_PROJ_QKV, G_LA_IN_PROJ_Z, G_LA_NORM, G_LA_OUT_PROJ,
    G_SA_Q_PROJ, G_SA_K_PROJ, G_SA_V_PROJ, G_SA_O_PROJ, G_SA_Q_NORM, G_SA_K_NORM,
    G_MLP_GATE, G_MLP_GATE_UP_PROJ, G_MLP_DOWN_PROJ, G_MLP_SH_GATE_PROJ, G_MLP_SH_UP_PROJ, G_MLP_SH_DOWN_PROJ, G_MLP_SH_EXPERT_GATE,
    G_COUNT
};
enum LayerSet { L_NONE, L_ALL, L_LINEAR, L_FULL };   // global group / every layer / linear_attention layers / full_attention layers
enum Fix { F_NONE, F_ONE_PLUS_W, F_NEG_EXP };          // load-time transform of an f32 group
struct GroupSpec {
    Group id;
    const char* name;              // exact checkpoint name, "{i}" = layer index
    LayerSet layers;
    std::vector<int64_t> shape;    // measured from the headers
    bool to_f32;                   // uploaded as f32 (vectors), else kept BF16
    Fix fix;
};
const std::vector<GroupSpec>& text_groups();      // G_COUNT entries, indexed by Group
const GroupSpec& group_spec(Group g);
// The exact name of group g in layer `layer` (ignored for a global group). When the checkpoint's text prefix differs from
// "model.language_model.", the prefix is substituted, so the same table names another release of the model.
std::string group_name(Group g, int layer, const std::string& prefix = "model.language_model.");
bool layer_has(LayerSet s, bool full_attention);
// Every text-path group is present, BF16 and of its measured shape, in every layer its set names; err names the first one
// that is not. cfg supplies the layer kinds.
bool check_text_groups(const TensorIndex& index, const Config& cfg, const std::string& prefix, std::string& err);

// ============================================================ load-time fix-ups (host)
float bf16_to_f32(uint16_t b);
float f16_to_f32(uint16_t h);
bool to_f32(const TensorInfo& t, const uint8_t* raw, std::vector<float>& out, std::string& err);
void norm_offset_inplace(std::vector<float>& w);  // w -> 1 + w   (input/post/final/q/k norms)
void ssm_a_inplace(std::vector<float>& a_log);    // A_log -> -exp(A_log)

// GDN value-head permutation. HF pairs value head h with key head h / (Hv/Hk); the ported step pairs h % Hk. Stored value
// head n holds original head gdn_value_head_source(n) = (n % Hk) * (Hv/Hk) + n / Hk, so n % Hk is its original key head.
int gdn_value_head_source(int stored_head, int value_heads, int key_heads);
std::vector<int> gdn_value_head_permutation(int value_heads, int key_heads);
// True when the GDN step, launched with step_key_heads key heads, keeps the h % h_k pairing over the checkpoint's own key
// heads (step_key_heads == linear_num_key_heads < linear_num_value_heads): only then must the value heads be permuted. A
// step that expands q/k to the value-head count (step_key_heads == linear_num_value_heads, as qwen35_gdn does) needs none.
bool gdn_step_needs_value_permutation(const Config& cfg, int step_key_heads);
// Row blocks: rows [first_row + n*rows_per_block, +rows_per_block) take the rows of block src_of[n].
void permute_row_blocks(uint8_t* data, size_t row_bytes, size_t first_row, int nblocks, size_t rows_per_block, const std::vector<int>& src_of);
// Column blocks: in each of `rows` rows of row_elems elements, columns [first_col + n*cols_per_block, ...) take block src_of[n].
void permute_col_blocks(uint8_t* data, size_t rows, size_t row_elems, size_t elem_bytes, size_t first_col, int nblocks,
                        size_t cols_per_block, const std::vector<int>& src_of);

// ============================================================ groups left unloaded
// Every model.visual.* and mtp.* tensor group of the checkpoint at /tmp/model, named exactly as its headers name it ("{i}"
// is the block / layer index), with the measured shape. The loader uploads none of them.
struct SkippedGroupSpec {
    const char* name;
    std::vector<int64_t> shape;
};
const std::vector<SkippedGroupSpec>& skipped_groups();
// True when `name` is `pattern` with "{i}" replaced by a decimal index (a pattern without "{i}" must equal name).
bool match_group_pattern(const char* pattern, const std::string& name);
// The skipped_groups() entry naming `name`, else nullptr.
const SkippedGroupSpec* skipped_group_of(const std::string& name);
bool is_unloaded_group(const std::string& name);  // visual.* and mtp.*: a skipped_groups() name, or any other under those prefixes

// ============================================================ load
struct LoadOptions {
    int max_devices = 4;                   // devices used, at most this many visible ones (<= 0: all visible)
    bool permute_gdn_value_heads = false;  // see gdn_value_head_source
    int gdn_step_key_heads = 0;            // h_k the GDN step is launched with; > 0: permute iff gdn_step_needs_value_permutation
    bool verbose = true;                   // one summary on stderr
};
// check_text_groups runs before any upload, always: an absent text-path group, or one whose dtype or shape is not the
// measured one, fails the load with err naming it. On any failure everything allocated is released and false is returned.
bool load_weights(const std::string& model_dir, const LoadOptions& opt, ModelWeights& mw, std::string& err);
void free_weights(ModelWeights& mw);
// The BF16 device copy of group g in layer `layer` (ignored for a global group), nullptr when it was not loaded.
const uint16_t* bf16_group(const ModelWeights& mw, Group g, int layer);
// Per-layer views keyed by layer_types: the loaded layers whose config.json layer_types entry is `type`
// ("linear_attention" / "full_attention"), ascending; empty for a type no layer has.
std::vector<const LayerWeights*> layers_of_type(const ModelWeights& mw, const std::string& type);

}  // namespace qwen35
}  // namespace baloon
