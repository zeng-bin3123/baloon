// loader_parity.cpp — invariant tests for safetensors_loader.hpp (sf_group_id, sf_parse_header, and the weights
// part's staging rules: value-head permutation, f32 small groups, 1+w norms, expert slices, no mtp/vision).
// No GPU required: all tests run on the host.  Builds as a standalone executable.
#include "baloon/safetensors_loader.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <map>
#include <vector>

static long g_checks = 0, g_fail = 0;
#define LP(x) do { ++g_checks; if (!(x)) { ++g_fail; \
    std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); } } while (0)

static void test_group_id() {
    using namespace baloon::sf;
    // the 8 known groups
    LP(sf_group_id("lm_head.weight") == 0);
    LP(sf_group_id("model.language_model.layers.0.mlp.experts.down_proj") == 1);
    LP(sf_group_id("model.language_model.layers.39.mlp.experts.down_proj") == 1);
    LP(sf_group_id("model.language_model.layers.0.mlp.experts.gate_up_proj") == 2);
    LP(sf_group_id("model.language_model.layers.5.self_attn.q_proj.weight") == 3);
    LP(sf_group_id("model.language_model.norm.weight") == 4);
    LP(sf_group_id("mtp.layers.0.mlp.experts.down_proj") == 5);
    LP(sf_group_id("mtp.layers.0.mlp.experts.gate_up_proj") == 6);
    LP(sf_group_id("mtp.layers.0.self_attn.q_proj.weight") == 7);
    // groups 8-11: layernorm weights
    LP(sf_group_id("model.language_model.layers.0.input_layernorm.weight") == 8);
    LP(sf_group_id("model.language_model.layers.39.input_layernorm.weight") == 8);
    LP(sf_group_id("model.language_model.layers.0.post_attention_layernorm.weight") == 9);
    LP(sf_group_id("mtp.layers.0.input_layernorm.weight") == 10);
    LP(sf_group_id("mtp.layers.0.post_attention_layernorm.weight") == 11);
    // non-members return -1
    LP(sf_group_id("model.language_model.embed_tokens.weight") == -1);
    LP(sf_group_id("model.language_model.layers.0.linear_attn.A_log") == -1);
    LP(sf_group_id("model.visual.patch_embed.proj.weight") == -1);
    LP(sf_group_id(nullptr) == -1);
    LP(sf_group_id("") == -1);
}

static void test_parse_header() {
    using namespace baloon::sf;
    // Build a minimal safetensors JSON for two tensors (one in group, one not)
    const char* json =
        "{\"lm_head.weight\":{\"dtype\":\"BF16\",\"shape\":[248320,2048],"
        "\"data_offsets\":[0,1017978880]},"
        "\"model.language_model.embed_tokens.weight\":{\"dtype\":\"BF16\","
        "\"shape\":[248320,2048],\"data_offsets\":[1017978880,2035957760]}}";
    uint64_t json_len = (uint64_t)strlen(json);
    std::vector<uint8_t> buf(8 + json_len);
    for (int i = 0; i < 8; ++i) buf[i] = (uint8_t)(json_len >> (8 * i));
    std::memcpy(buf.data() + 8, json, json_len);

    std::map<std::string, SfTensorInfo> out;
    uint64_t consumed = sf_parse_header(buf.data(), buf.size(), out);
    LP(consumed == 8 + json_len);
    // only lm_head.weight should appear (group id 0); embed_tokens is -1
    LP(out.size() == 1);
    LP(out.count("lm_head.weight") == 1);
    LP(out.count("model.language_model.embed_tokens.weight") == 0);
    if (out.count("lm_head.weight")) {
        LP(strcmp(out["lm_head.weight"].dtype, "BF16") == 0);
        LP(out["lm_head.weight"].data_offset == 0);
        LP(out["lm_head.weight"].nbytes == 1017978880ULL);
    }

    // too-short buffer
    LP(sf_parse_header(buf.data(), 4, out) == 0);
    // empty json_len
    std::vector<uint8_t> bad(8, 0);
    LP(sf_parse_header(bad.data(), bad.size(), out) == 0);
}

static void test_validate_shape() {
    using namespace baloon::sf;
    SfTensorInfo ti; std::memset(&ti, 0, sizeof(ti));
    std::string err;

    // group 0: lm_head.weight [248320,2048] BF16 → 248320*2048*2 bytes
    std::strncpy(ti.dtype, "BF16", sizeof(ti.dtype));
    ti.nbytes = 248320ULL * 2048 * 2;
    LP(sf_validate_bf16_shape("lm_head.weight", ti, 0, &err));

    // wrong dtype → false
    std::strncpy(ti.dtype, "F32", sizeof(ti.dtype));
    LP(!sf_validate_bf16_shape("lm_head.weight", ti, 0, &err));

    // correct dtype, wrong nbytes → false
    std::strncpy(ti.dtype, "BF16", sizeof(ti.dtype));
    ti.nbytes = 42;
    LP(!sf_validate_bf16_shape("lm_head.weight", ti, 0, &err));

    // group 1: mlp.experts.down_proj [256,2048,512] BF16
    ti.nbytes = 256ULL * 2048 * 512 * 2;
    LP(sf_validate_bf16_shape("model.language_model.layers.0.mlp.experts.down_proj", ti, 1, &err));

    // group 2: mlp.experts.gate_up_proj [256,1024,2048] BF16
    ti.nbytes = 256ULL * 1024 * 2048 * 2;
    LP(sf_validate_bf16_shape("model.language_model.layers.0.mlp.experts.gate_up_proj", ti, 2, &err));

    // group 3: self_attn.q_proj.weight [8192,2048] BF16
    ti.nbytes = 8192ULL * 2048 * 2;
    LP(sf_validate_bf16_shape("model.language_model.layers.5.self_attn.q_proj.weight", ti, 3, &err));

    // group 4: model.language_model.norm.weight [2048] BF16
    ti.nbytes = 2048ULL * 2;
    LP(sf_validate_bf16_shape("model.language_model.norm.weight", ti, 4, &err));

    // group 5: mtp.layers.{i}.mlp.experts.down_proj [256,2048,512] BF16 — mtp mirror of group 1
    ti.nbytes = 256ULL * 2048 * 512 * 2;
    LP(sf_validate_bf16_shape("mtp.layers.0.mlp.experts.down_proj", ti, 5, &err));

    // group 6: mtp.layers.{i}.mlp.experts.gate_up_proj [256,1024,2048] BF16 — mtp mirror of group 2
    ti.nbytes = 256ULL * 1024 * 2048 * 2;
    LP(sf_validate_bf16_shape("mtp.layers.0.mlp.experts.gate_up_proj", ti, 6, &err));

    // group 7: mtp.layers.{i}.self_attn.q_proj.weight [8192,2048] BF16 — mtp mirror of group 3
    ti.nbytes = 8192ULL * 2048 * 2;
    LP(sf_validate_bf16_shape("mtp.layers.0.self_attn.q_proj.weight", ti, 7, &err));

    // group 8: input_layernorm.weight [2048] BF16
    ti.nbytes = 2048ULL * 2;
    LP(sf_validate_bf16_shape("model.language_model.layers.0.input_layernorm.weight", ti, 8, &err));

    // group 9: post_attention_layernorm.weight [2048] BF16
    LP(sf_validate_bf16_shape("model.language_model.layers.0.post_attention_layernorm.weight", ti, 9, &err));

    // group 10: mtp input_layernorm.weight [2048] BF16
    LP(sf_validate_bf16_shape("mtp.layers.0.input_layernorm.weight", ti, 10, &err));

    // group 11: mtp post_attention_layernorm.weight [2048] BF16
    LP(sf_validate_bf16_shape("mtp.layers.0.post_attention_layernorm.weight", ti, 11, &err));

    // out-of-range gid → false
    LP(!sf_validate_bf16_shape("lm_head.weight", ti, -1, &err));
    LP(!sf_validate_bf16_shape("lm_head.weight", ti, 12, &err));
}

// ---- staging rules of the weights part ----------------------------------------------------------------------

static baloon::sf::SfModelCfg real_cfg() {
    baloon::sf::SfModelCfg c;  // /tmp/model config.json text_config
    c.layers = 40; c.attn_iv = 4; c.mtp_layers = 1; c.hidden = 2048; c.vocab = 248320; c.experts = 256;
    c.moe_inter = 512; c.sh_inter = 512; c.q_heads = 16; c.kv_heads = 2; c.head_dim = 256;
    c.lin_v_h = 32; c.lin_v_dim = 128; c.lin_k_h = 16; c.lin_k_dim = 128; c.conv_k = 4;
    for (int i = 0; i < 40; ++i) c.layer_full.push_back(i % 4 == 3);
    return c;
}
static int group_of(const char* tmpl_in) {
    std::string n = tmpl_in;  // written with the long prefix here; looked up in the table's own spelling
    static const char kL[] = "model.language_model.";
    if (n.compare(0, sizeof(kL) - 1, kL) == 0) n = std::string(baloon::sf::kSfLmShort) + n.substr(sizeof(kL) - 1);
    const char* tmpl = n.c_str();
    for (int g = 0; g < baloon::sf::kSfTextGroupCount; ++g) if (!std::strcmp(baloon::sf::kSfTextGroups[g].tmpl, tmpl)) return g;
    return -1;
}
static uint16_t bf16_of(float f) { uint32_t u; std::memcpy(&u, &f, 4); return (uint16_t)(u >> 16); }
// a distinct BF16 value per element index (exact in BF16: small integers)
static uint16_t tag(uint64_t k) { return bf16_of((float)(k % 251) - 125.0f); }

// "ported head p = h/2 + 16*(h%2) holds original value head h"; "pairs value head p with q/k head p % 16, and this
// model pairs value head h with key head h/2, so after the permutation the two agree"
static void test_vhead_map() {
    using namespace baloon::sf;
    std::vector<int> seen(32, 0);
    for (int h = 0; h < 32; ++h) {
        const int p = sf_vhead_dst(h, 32, 16);
        LP(p == h / 2 + 16 * (h % 2));
        LP(sf_vhead_src(p, 32, 16) == h);
        LP(p % 16 == h / 2);
        if (p >= 0 && p < 32) ++seen[(size_t)p];
    }
    for (int p = 0; p < 32; ++p) LP(seen[(size_t)p] == 1);  // a permutation
}

static std::vector<uint16_t> tagged(uint64_t n) { std::vector<uint16_t> v((size_t)n); for (uint64_t k = 0; k < n; ++k) v[(size_t)k] = tag(k); return v; }

// "The permutation applies to in_proj_qkv rows 4096-8191, conv1d channels 4096-8191, in_proj_z rows, in_proj_a rows,
// in_proj_b rows, A_log, dt_bias and out_proj columns ... q/k rows 0-4095 and norm.weight are not permuted."
// Checked on the real shapes with a reduced column count where the column count does not enter the rule.
// "Read src/kernels/gpu/gdn_core.cu gdn_step_kernel. If it pairs value head p with key head p%16, permute ...
//  Otherwise permute nothing." The loader's recorded case must be the one the kernel source states.
static std::string read_text_near(const char* rel) {
    std::string here = __FILE__;  // .../tests/k39_integration/loader_parity.cpp
    const size_t cut = here.rfind("tests/k39_integration/");
    const std::string root = cut == std::string::npos ? std::string() : here.substr(0, cut);
    for (const std::string& c : {root + rel, std::string(rel), "../" + std::string(rel), "../" + root + rel}) {
        std::FILE* f = std::fopen(c.c_str(), "rb");
        if (!f) continue;
        std::string t; char buf[4096]; size_t n;
        while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) t.append(buf, n);
        std::fclose(f);
        return t;
    }
    return std::string();
}
static void test_gdn_pairing_case() {
    using namespace baloon::sf;
    const std::string src = read_text_near("src/kernels/gpu/gdn_core.cu");
    if (src.empty()) { std::printf("gdn pairing: gdn_core.cu not found from here, source cross-check skipped\n"); }
    else {
        const size_t k = src.find("void gdn_step_kernel(");
        LP(k != std::string::npos);
        const size_t end = src.find("\n}\n", k);
        const std::string body = src.substr(k, end == std::string::npos ? std::string::npos : end - k);
        const bool modulo = body.find("h % h_k") != std::string::npos;
        LP(modulo == kSfGdnStepPairsModulo);
    }
    // the case decides whether any linear-attention group is permuted
    const char* qkv = "model.language_model.layers.{i}.linear_attn.in_proj_qkv.weight";
    LP((sf_perm_kind(qkv) != SF_PERM_NONE) == kSfGdnStepPairsModulo);
    LP(sf_perm_kind("model.language_model.layers.{i}.linear_attn.norm.weight") == SF_PERM_NONE);
    // pi(p) = 2*(p%16) + p/16, and with it ported head p meets key head p%16 = pi(p)/2, the model's pairing
    for (int p = 0; p < 32; ++p) {
        LP(sf_vhead_src(p, 32, 16) == 2 * (p % 16) + p / 16);
        LP(sf_vhead_src(p, 32, 16) / 2 == p % 16);
    }
}

static void test_permutation() {
    using namespace baloon::sf;
    std::string err;
    const int nv = 32, nk = 16, vd = 128, kd = 128;
    {   // in_proj_qkv [8192, C]
        const uint64_t C = 8; std::vector<int64_t> sh{8192, (int64_t)C};
        auto src = tagged(8192 * C); std::vector<uint16_t> dst(src.size());
        LP(sf_permute_linear_attn(sf_perm_kind("x.linear_attn.in_proj_qkv.weight"), src.data(), dst.data(), sh, nv, nk, vd, kd, &err));
        bool qk = true, v = true;
        for (uint64_t r = 0; r < 4096; ++r) for (uint64_t c = 0; c < C; ++c) qk &= dst[r * C + c] == src[r * C + c];
        for (int p = 0; p < nv; ++p) for (uint64_t r = 0; r < 128; ++r) for (uint64_t c = 0; c < C; ++c) {
            const int h = (p % 16) * 2 + p / 16;
            v &= dst[(4096 + (uint64_t)p * 128 + r) * C + c] == src[(4096 + (uint64_t)h * 128 + r) * C + c];
        }
        LP(qk); LP(v);
    }
    {   // conv1d [8192,1,4]
        std::vector<int64_t> sh{8192, 1, 4};
        auto src = tagged(8192 * 4); std::vector<uint16_t> dst(src.size());
        LP(sf_permute_linear_attn(sf_perm_kind("x.linear_attn.conv1d.weight"), src.data(), dst.data(), sh, nv, nk, vd, kd, &err));
        bool qk = true, v = true;
        for (uint64_t k = 0; k < 4096 * 4; ++k) qk &= dst[k] == src[k];
        for (int p = 0; p < nv; ++p) for (uint64_t ch = 0; ch < 128; ++ch) for (uint64_t t = 0; t < 4; ++t) {
            const int h = (p % 16) * 2 + p / 16;
            v &= dst[(4096 + (uint64_t)p * 128 + ch) * 4 + t] == src[(4096 + (uint64_t)h * 128 + ch) * 4 + t];
        }
        LP(qk); LP(v);
    }
    {   // in_proj_z [4096, C]
        const uint64_t C = 4; std::vector<int64_t> sh{4096, (int64_t)C};
        auto src = tagged(4096 * C); std::vector<uint16_t> dst(src.size());
        LP(sf_permute_linear_attn(sf_perm_kind("x.linear_attn.in_proj_z.weight"), src.data(), dst.data(), sh, nv, nk, vd, kd, &err));
        bool ok = true;
        for (int p = 0; p < nv; ++p) for (uint64_t r = 0; r < 128; ++r) for (uint64_t c = 0; c < C; ++c)
            ok &= dst[((uint64_t)p * 128 + r) * C + c] == src[((uint64_t)((p % 16) * 2 + p / 16) * 128 + r) * C + c];
        LP(ok);
    }
    for (const char* t : {"x.linear_attn.in_proj_a.weight", "x.linear_attn.in_proj_b.weight"}) {  // [32, 2048]
        std::vector<int64_t> sh{32, 2048};
        auto src = tagged(32 * 2048); std::vector<uint16_t> dst(src.size());
        LP(sf_permute_linear_attn(sf_perm_kind(t), src.data(), dst.data(), sh, nv, nk, vd, kd, &err));
        bool ok = true;
        for (int p = 0; p < nv; ++p) for (uint64_t c = 0; c < 2048; ++c)
            ok &= dst[(uint64_t)p * 2048 + c] == src[(uint64_t)((p % 16) * 2 + p / 16) * 2048 + c];
        LP(ok);
    }
    for (const char* t : {"x.linear_attn.A_log", "x.linear_attn.dt_bias"}) {  // [32]
        std::vector<int64_t> sh{32};
        auto src = tagged(32); std::vector<uint16_t> dst(32);
        LP(sf_permute_linear_attn(sf_perm_kind(t), src.data(), dst.data(), sh, nv, nk, vd, kd, &err));
        bool ok = true;
        for (int p = 0; p < nv; ++p) ok &= dst[(size_t)p] == src[(size_t)((p % 16) * 2 + p / 16)];
        LP(ok);
    }
    {   // out_proj [R, 4096]: columns
        const uint64_t R = 3; std::vector<int64_t> sh{(int64_t)R, 4096};
        auto src = tagged(R * 4096); std::vector<uint16_t> dst(src.size());
        LP(sf_permute_linear_attn(sf_perm_kind("x.linear_attn.out_proj.weight"), src.data(), dst.data(), sh, nv, nk, vd, kd, &err));
        bool ok = true;
        for (uint64_t r = 0; r < R; ++r) for (int p = 0; p < nv; ++p) for (uint64_t c = 0; c < 128; ++c)
            ok &= dst[r * 4096 + (uint64_t)p * 128 + c] == src[r * 4096 + (uint64_t)((p % 16) * 2 + p / 16) * 128 + c];
        LP(ok);
    }
    // norm.weight and every non-linear-attention group: not permuted
    LP(sf_perm_kind("model.language_model.layers.{i}.linear_attn.norm.weight") == SF_PERM_NONE);
    LP(sf_perm_kind("model.language_model.layers.{i}.self_attn.q_proj.weight") == SF_PERM_NONE);
    LP(sf_perm_kind("model.language_model.layers.{i}.mlp.experts.gate_up_proj") == SF_PERM_NONE);
    // a shape that does not fit the value-head layout is refused
    { std::vector<int64_t> sh{31}; std::vector<uint16_t> a(31), b(31);
      LP(!sf_permute_linear_attn(SF_PERM_HEAD_ENTRIES, a.data(), b.data(), sh, nv, nk, vd, kd, &err)); }
}

// "Large matrices stay BF16 on the device: embed_tokens, lm_head, every *_proj, mlp.gate and the experts.
//  Small groups are converted once to f32."
static void test_large_small() {
    using namespace baloon::sf;
    int large = 0, small = 0;
    for (int g = 0; g < kSfTextGroupCount; ++g) {
        if (!sf_group_loaded(g)) continue;
        const char* t = kSfTextGroups[g].tmpl;
        const bool want_large = !std::strcmp(t, "lm_head.weight") || std::strstr(t, "embed_tokens") ||
                                std::strstr(t, "_proj") || std::strstr(t, ".mlp.gate.weight") ||
                                std::strstr(t, ".mlp.shared_expert_gate.weight");  // scalar_gate_kernel takes const uint16_t*
        LP(sf_group_is_large(t) == want_large);
        LP(sf_group_is_small(t) == !want_large);
        (want_large ? large : small)++;
    }
    // large: lm_head, embed, mlp.gate, shared_expert_gate, 2 experts, 3 shared *_proj, in_proj_a/b/qkv/z, out_proj,
    //        q/k/v/o_proj = 18
    // small: norm, 2 layernorms, A_log, dt_bias, conv1d, linear_attn.norm, q_norm, k_norm = 9
    LP(large == 18); LP(small == 9);
    {   // staged through sf_stage_tensor, shared_expert_gate keeps its BF16 bytes unchanged
        int g = -1;
        for (int k = 0; k < kSfTextGroupCount; ++k)
            if (std::strstr(kSfTextGroups[k].tmpl, "model.language_model.layers.{i}.mlp.shared_expert_gate.weight")) g = k;
        LP(g >= 0);
        SfModelCfg cfg; cfg.lin_v_h = 32; cfg.lin_k_h = 16; cfg.lin_v_dim = 128; cfg.lin_k_dim = 128;
        std::vector<uint16_t> raw(2048); for (size_t k = 0; k < raw.size(); ++k) raw[k] = (uint16_t)(0x3c00u + k);
        std::vector<uint8_t> out; bool f32 = true; std::string err;
        LP(g >= 0 && sf_stage_tensor(cfg, g, raw.data(), {1, 2048}, &out, &f32, &err) && !f32 &&
           out.size() == 2048 * 2 && std::memcmp(out.data(), raw.data(), 2048 * 2) == 0);
    }
    LP(large + small == 27);  // every text-path group (vision and mtp excluded)
}

// "The zero-centred RMSNorms ... are stored as 1+w ... linear_attn.norm.weight, A_log, dt_bias and conv1d.weight
//  are stored as-is." End to end through sf_stage_tensor, which is what sf_load_text_weights sends to the device.
static void test_stage() {
    using namespace baloon::sf;
    const SfModelCfg cfg = real_cfg();
    std::string err; std::vector<uint8_t> out; bool f32 = false;
    for (const char* t : {"model.language_model.layers.{i}.input_layernorm.weight", "model.language_model.layers.{i}.post_attention_layernorm.weight",
                          "model.language_model.norm.weight", "model.language_model.layers.{i}.self_attn.q_norm.weight",
                          "model.language_model.layers.{i}.self_attn.k_norm.weight"}) {
        const int g = group_of(t); LP(g >= 0); if (g < 0) continue;
        LP(sf_group_one_plus_w(t));
        const uint64_t n = kSfTextGroups[g].nbytes / 2;
        auto raw = tagged(n);
        LP(sf_stage_tensor(cfg, g, raw.data(), {(int64_t)n}, &out, &f32, &err) && f32 && out.size() == n * 4);
        const float* f = reinterpret_cast<const float*>(out.data()); bool ok = true;
        for (uint64_t k = 0; k < n; ++k) ok &= f[k] == 1.0f + sf_bf16_to_f32(raw[(size_t)k]);
        LP(ok);
    }
    {   // linear_attn.norm.weight: as-is, unpermuted
        const int g = group_of("model.language_model.layers.{i}.linear_attn.norm.weight"); LP(g >= 0);
        LP(!sf_group_one_plus_w(kSfTextGroups[g].tmpl));
        auto raw = tagged(128);
        LP(sf_stage_tensor(cfg, g, raw.data(), {128}, &out, &f32, &err) && f32);
        const float* f = reinterpret_cast<const float*>(out.data()); bool ok = true;
        for (int k = 0; k < 128; ++k) ok &= f[k] == sf_bf16_to_f32(raw[(size_t)k]);
        LP(ok);
    }
    for (const char* t : {"model.language_model.layers.{i}.linear_attn.A_log", "model.language_model.layers.{i}.linear_attn.dt_bias"}) {
        const int g = group_of(t); LP(g >= 0); if (g < 0) continue;  // as-is values, head-permuted
        auto raw = tagged(32);
        LP(sf_stage_tensor(cfg, g, raw.data(), {32}, &out, &f32, &err) && f32 && out.size() == 128);
        const float* f = reinterpret_cast<const float*>(out.data()); bool ok = true;
        for (int p = 0; p < 32; ++p) ok &= f[p] == sf_bf16_to_f32(raw[(size_t)sf_vhead_src(p, 32, 16)]);
        LP(ok);
    }
    {   // conv1d.weight: as-is values, v channels permuted
        const int g = group_of("model.language_model.layers.{i}.linear_attn.conv1d.weight"); LP(g >= 0);
        auto raw = tagged(8192 * 4);
        LP(sf_stage_tensor(cfg, g, raw.data(), {8192, 1, 4}, &out, &f32, &err) && f32 && out.size() == 8192 * 4 * 4);
        const float* f = reinterpret_cast<const float*>(out.data());
        LP(f[0] == sf_bf16_to_f32(raw[0]));
        LP(f[(4096 + 128) * 4] == sf_bf16_to_f32(raw[(4096 + 2 * 128) * 4]));  // p=1 <- h=2
        LP(f[(4096 + 16 * 128) * 4] == sf_bf16_to_f32(raw[(4096 + 1 * 128) * 4]));  // p=16 <- h=1
    }
    {   // shared_expert_gate.weight: a [1,2048] BF16 matrix, kept BF16 for scalar_gate_kernel's const uint16_t* wg
        const int g = group_of("model.language_model.layers.{i}.mlp.shared_expert_gate.weight"); LP(g >= 0);
        auto raw = tagged(2048);
        LP(sf_stage_tensor(cfg, g, raw.data(), {1, 2048}, &out, &f32, &err) && !f32 && out.size() == 2048 * 2);
        LP(reinterpret_cast<const uint16_t*>(out.data())[7] == raw[7]);
    }
    {   // a large linear-attention matrix stays BF16 but is permuted (in_proj_a)
        const int g = group_of("model.language_model.layers.{i}.linear_attn.in_proj_a.weight"); LP(g >= 0);
        auto raw = tagged(32 * 2048);
        LP(sf_stage_tensor(cfg, g, raw.data(), {32, 2048}, &out, &f32, &err) && !f32 && out.size() == 32 * 2048 * 2);
        const uint16_t* b = reinterpret_cast<const uint16_t*>(out.data());
        LP(b[16 * 2048 + 5] == raw[1 * 2048 + 5]);
    }
}

// "expert e is the contiguous slice at e*rows*cols", gate rows 0-511 and up rows 512-1023
static void test_expert_view() {
    using namespace baloon::sf;
    SfExpertView v;
    LP(sf_expert_view(0, &v) && v.gate == 0 && v.up == 512ull * 2048 && v.down == 0 && v.inter == 512 && v.hidden == 2048);
    LP(sf_expert_view(255, &v) && v.gate == 255ull * 1024 * 2048 && v.up == v.gate + 512ull * 2048 && v.down == 255ull * 2048 * 512);
    LP(v.up + 512ull * 2048 == 256ull * 1024 * 2048);  // the last expert's up block ends the tensor
    LP(!sf_expert_view(256, &v) && !sf_expert_view(-1, &v));
}

// "Vision (model.visual.*) and mtp.* groups are not loaded."
static void test_not_loaded() {
    using namespace baloon::sf;
    SfTextPlan plan; plan.cfg = real_cfg();
    int mtp = 0;
    for (int g = 0; g < kSfTextGroupCount; ++g) {
        const bool is_mtp = !std::strncmp(kSfTextGroups[g].tmpl, "mtp.", 4);
        LP(sf_group_loaded(g) == !is_mtp);
        if (is_mtp) { ++mtp; LP(plan.layers_of(g) == 0); }
    }
    LP(mtp == 19);
    LP(sf_name_is_mtp("mtp.fc.weight") && !sf_name_is_mtp("model.language_model.norm.weight"));
    // kSfLmCompact ("model.language_model.") is the checkpoint spelling; sf_canonical_name maps it to kSfLmShort ("model.language_model.")
    LP(sf_canonical_name("model.language_model.layers.3.self_attn.q_proj.weight") == std::string(kSfLmShort) + "layers.3.self_attn.q_proj.weight");
    // names already in table spelling are returned unchanged by sf_canonical_name
    LP(sf_canonical_name("model.language_model.layers.3.self_attn.q_proj.weight") == "model.language_model.layers.3.self_attn.q_proj.weight");
    // the compact-prefix layernorm constants map to the table-spelling constants
    LP(sf_canonical_name(kSfInputLayernormCkpt)         == std::string(kSfInputLayernorm));
    LP(sf_canonical_name(kSfPostAttentionLayernormCkpt) == std::string(kSfPostAttentionLayernorm));
}

// "Make the safetensors loader read every text-path tensor group ... and give each by its full group name, including
//  input_layernorm.weight and post_attention_layernorm.weight": an in-memory plan of this machine's text tensors
//  (names, BF16, measured shapes; mtp.* and model.visual.* present too) resolves both layernorms at all 40 layers.
static void test_layernorms_loaded() {
    using namespace baloon::sf;
    namespace wg = baloon::wldr::wgroups;
    SfTextPlan plan; plan.cfg = real_cfg();
    uint64_t off = 0;
    auto add = [&](const std::string& name, std::vector<int64_t> shape) {
        SfEntry e; e.name = name; e.shard = "mem"; e.shape = shape;
        uint64_t n = 1; for (int64_t d : shape) n *= (uint64_t)d;
        std::strcpy(e.info.dtype, "BF16"); e.info.elem_count = n; e.info.nbytes = n * 2; e.info.data_offset = off; off += n * 2;
        plan.entries[name] = e;
    };
    size_t text = 0;
    for (int g = 0; g < wg::kTextGroupCount; ++g) {
        const wg::Group& G = wg::kTextGroups[g];
        std::vector<int64_t> shape(G.d, G.d + G.nd);
        for (int i = -1; i < 40; ++i)
            if (wg::present(G, i, 40, 4, 1)) { add(wg::concrete_name(G, i), shape); text += G.scope != wg::Scope::Mtp && std::strncmp(G.name, "mtp.", 4); }
    }
    add("model.visual.blocks.0.norm1.weight", {1152});  // vision: in the checkpoint, never planned
    std::string err;
    LP(sf_resolve_text_plan(&plan, &err));
    if (!err.empty()) std::fprintf(stderr, "resolve: %s\n", err.c_str());
    LP(text == 693);
    for (int i = 0; i < 40; ++i) {
        const SfLayerNorms ln = sf_layer_norms(plan, i);
        LP(ln.bound());
        const std::string in  = "model.language_model.layers." + std::to_string(i) + ".input_layernorm.weight";
        const std::string pst = "model.language_model.layers." + std::to_string(i) + ".post_attention_layernorm.weight";
        LP(ln.input_layernorm && ln.input_layernorm->entry && ln.input_layernorm->entry->name == in);
        LP(ln.post_attention_layernorm && ln.post_attention_layernorm->entry && ln.post_attention_layernorm->entry->name == pst);
        LP(sf_text_slot_by_name(plan, in) == ln.input_layernorm && sf_text_slot_by_name(plan, pst) == ln.post_attention_layernorm);
    }
    LP(!sf_layer_norms(plan, 40).bound());
    LP(!sf_text_slot_by_name(plan, "mtp.layers.0.input_layernorm.weight"));
    LP(!sf_text_slot_by_name(plan, "model.visual.blocks.0.norm1.weight"));
    // sf_text_slot_by_name accepts the checkpoint prefix "model.language_model." via sf_canonical_name
    for (int i = 0; i < 40; ++i) {
        const std::string cin  = std::string("model.language_model.layers.") + std::to_string(i) + ".input_layernorm.weight";
        const std::string cpst = std::string("model.language_model.layers.") + std::to_string(i) + ".post_attention_layernorm.weight";
        LP(sf_text_slot_by_name(plan, cin)  == sf_layer_norms(plan, i).input_layernorm);
        LP(sf_text_slot_by_name(plan, cpst) == sf_layer_norms(plan, i).post_attention_layernorm);
    }
    // sf_text_slot_by_name accepts the compact-prefix (checkpoint) spelling via sf_canonical_name
    for (int i = 0; i < 40; ++i) {
        const std::string cin  = std::string("model.language_model.layers.") + std::to_string(i) + ".input_layernorm.weight";
        const std::string cpst = std::string("model.language_model.layers.") + std::to_string(i) + ".post_attention_layernorm.weight";
        LP(sf_text_slot_by_name(plan, cin)  != nullptr);
        LP(sf_text_slot_by_name(plan, cpst) != nullptr);
        LP(sf_text_slot_by_name(plan, cin)  == sf_layer_norms(plan, i).input_layernorm);
        LP(sf_text_slot_by_name(plan, cpst) == sf_layer_norms(plan, i).post_attention_layernorm);
    }
    // sf_text_slot_by_name accepts the compact-prefix (checkpoint) spelling via sf_canonical_name
    for (int i = 0; i < 40; ++i) {
        const std::string cin  = std::string("model.language_model.layers.") + std::to_string(i) + ".input_layernorm.weight";
        const std::string cpst = std::string("model.language_model.layers.") + std::to_string(i) + ".post_attention_layernorm.weight";
        LP(sf_text_slot_by_name(plan, cin)  != nullptr);
        LP(sf_text_slot_by_name(plan, cpst) != nullptr);
        LP(sf_text_slot_by_name(plan, cin)  == sf_layer_norms(plan, i).input_layernorm);
        LP(sf_text_slot_by_name(plan, cpst) == sf_layer_norms(plan, i).post_attention_layernorm);
    }
    // staged as the device receives them: f32 1+w
    const SfModelCfg cfg = real_cfg();
    for (const char* t : {kSfInputLayernorm, kSfPostAttentionLayernorm}) {
        const int g = group_of(t);
        LP(g >= 0 && sf_group_loaded(g) && kSfTextGroups[g].scope == SF_ALL);
        std::vector<uint16_t> raw(2048); for (size_t k = 0; k < raw.size(); ++k) raw[k] = tag(k);
        std::vector<uint8_t> out; bool f32 = false;
        LP(g >= 0 && sf_stage_tensor(cfg, g, raw.data(), {2048}, &out, &f32, &err) && f32 && out.size() == 2048 * 4);
        const float* f = reinterpret_cast<const float*>(out.data()); bool ok = out.size() == 2048 * 4;
        for (size_t k = 0; ok && k < 2048; ++k) ok = f[k] == 1.0f + sf_bf16_to_f32(raw[k]);
        LP(ok);
    }
}

int main() {
    test_group_id();
    test_layernorms_loaded();
    test_parse_header();
    test_validate_shape();
    test_vhead_map();
    test_gdn_pairing_case();
    test_permutation();
    test_large_small();
    test_stage();
    test_expert_view();
    test_not_loaded();
    std::printf("loader_parity: checks=%ld failures=%ld\n", g_checks, g_fail);
    if (g_fail) { std::printf("loader_parity FAILED\n"); return 1; }
    std::printf("loader_parity PASSED\n"); return 0;
}

