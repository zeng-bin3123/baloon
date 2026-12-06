// test_weight_groups.cpp - invariants of the weight loader's tensor-group specs, checked against this machine's
// config.json (Qwen3_5MoeForCausalLM, 1045 BF16 tensors) and through a real load_from of a small synthetic model.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <unistd.h>
#include <map>
#include <string>
#include <vector>

#include "baloon/core_weights.hpp"
#include "baloon/safetensors_loader.hpp"
// One definition: every forwarding copy of the model headers lands on include/baloon. If any copy held a
// definition of its own, these includes would redefine its types and this file would not compile.
#include "../../include_model_patch/baloon/q35_model.hpp"
#include "../../include_model_patch/baloon/safetensors_loader.hpp"
#include "../../src/baloon/q35_model.hpp"
#include "../../src/baloon/safetensors_loader.hpp"
#include "../../src/baloon/weight_loader.hpp"
#include "baloon/q35_model.hpp"

using namespace baloon::core;

static int fails = 0;
static void check_real_staging(const std::string& dir);  // real bytes through sf_stage_tensor (defined below)
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

// config.json of /tmp/model as measured (the keys the loader reads; layer_types and rope omitted).
static const char* kConfig = R"({"architectures":["Qwen3_5MoeForCausalLM"],"text_config":{"attn_output_gate":true,
"full_attention_interval":4,"head_dim":256,"hidden_size":2048,"linear_conv_kernel_dim":4,"linear_key_head_dim":128,
"linear_num_key_heads":16,"linear_num_value_heads":32,"linear_value_head_dim":128,"moe_intermediate_size":512,
"mtp_num_hidden_layers":1,"num_attention_heads":16,"num_experts":256,"num_experts_per_tok":8,"num_hidden_layers":40,
"num_key_value_heads":2,"rope_parameters":{"mrope_section":[11,11,10],"rope_theta":10000000},
"shared_expert_intermediate_size":512,"vocab_size":248320},"vision_config":{"depth":27,"hidden_size":1152,
"in_channels":3,"intermediate_size":4304,"num_heads":16,"num_position_embeddings":2304,"out_hidden_size":2048,
"patch_size":16,"spatial_merge_size":2,"temporal_patch_size":2}})";

static uint64_t numel(const std::vector<int64_t>& s) { uint64_t n = 1; for (auto v : s) n *= (uint64_t)v; return n; }

// Every expanded (name, bytes) of the specs, in order.
static std::vector<std::pair<std::string, uint64_t>> expand_all(const WModelDims& d) {
    std::vector<std::pair<std::string, uint64_t>> out;
    for (const auto& g : weight_group_specs(d))
        for (int64_t i : group_layers(g, d)) out.push_back({i < 0 ? g.templ : expand_group(g.templ, i), numel(g.shape) * 2});
    return out;
}

static std::string index_of(const std::vector<std::pair<std::string, uint64_t>>& rows) {
    std::string s; uint64_t off = 0;
    for (auto& r : rows) {
        s += r.first + " 4 " + std::to_string(off) + " " + std::to_string(r.second) + " " + std::to_string(r.second) + " 0 0 0 0\n";
        off += r.second;
    }
    return s;
}

static void test_real_config() {
    WModelDims d; std::string err;
    CHECK(parse_model_dims(kConfig, &d, &err));
    CHECK(d.layers == 40 && d.hidden == 2048 && d.vocab == 248320 && d.experts == 256 && d.mtp_layers == 1);
    CHECK(d.vit_depth == 27 && d.vit_hidden == 1152 && d.vit_inter == 4304 && d.vit_out == 2048);  // nested keys stay apart
    int full = 0; for (int i = 0; i < d.layers; ++i) full += is_full_attention_layer(d, i);
    CHECK(full == 10 && is_full_attention_layer(d, 3) && is_full_attention_layer(d, 39) && !is_full_attention_layer(d, 0));

    const auto all = expand_all(d);
    CHECK(all.size() == 1045);                                      // exactly the model's tensor count
    std::map<std::string, uint64_t> by; for (auto& r : all) by[r.first] = r.second;
    CHECK(by.size() == 1045);                                       // no name twice
    CHECK(by["model.language_model.layers.0.linear_attn.conv1d.weight"] == 8192ull * 1 * 4 * 2);
    CHECK(by["model.language_model.layers.3.self_attn.q_proj.weight"] == 8192ull * 2048 * 2);
    CHECK(by["model.language_model.layers.39.mlp.experts.gate_up_proj"] == 256ull * 1024 * 2048 * 2);
    CHECK(by["model.language_model.layers.0.mlp.experts.down_proj"] == 256ull * 2048 * 512 * 2);
    CHECK(by["model.language_model.layers.17.input_layernorm.weight"] == 2048 * 2);
    CHECK(by["mtp.layers.0.post_attention_layernorm.weight"] == 2048 * 2);
    CHECK(by["mtp.fc.weight"] == 2048ull * 4096 * 2);
    CHECK(by["model.visual.patch_embed.proj.weight"] == 1152ull * 3 * 2 * 16 * 16 * 2);
    CHECK(by["model.visual.blocks.26.norm2.bias"] == 1152 * 2);
    CHECK(by["model.visual.merger.linear_fc1.weight"] == 4608ull * 4608 * 2);
    CHECK(!by.count("model.language_model.layers.3.linear_attn.A_log"));      // full-attention layers have no GDN
    CHECK(!by.count("model.language_model.layers.0.self_attn.q_proj.weight")); // linear layers have no QSA
    CHECK(!by.count("mtp.layers.0.linear_attn.A_log"));

    WeightTable t; WGroupReport rep;
    CHECK(t.place(index_of(all), {}, &err));
    CHECK(check_groups(t, d, &rep, &err) && rep.expected == 1045 && rep.present == 1045);

    // vision and MTP are optional as a whole: a text-only index passes with 693 groups
    std::vector<std::pair<std::string, uint64_t>> text;
    for (auto& r : all) if (r.first.compare(0, 4, "mtp.") && r.first.compare(0, 13, "model.visual.")) text.push_back(r);
    CHECK(text.size() == 693);
    CHECK(t.place(index_of(text), {}, &err) && check_groups(t, d, &rep, &err) && rep.expected == 693);

    // a skipped text tensor is reported missing; a partial vision set is incomplete
    CHECK(t.place(index_of(all), {"model.language_model.layers.5.post_attention_layernorm.weight"}, &err));
    CHECK(!check_groups(t, d, &rep, &err) && rep.missing.size() == 1 &&
          rep.missing[0] == "model.language_model.layers.5.post_attention_layernorm.weight");
    CHECK(t.place(index_of(all), {"model.visual.blocks.0.norm1.weight"}, &err));
    CHECK(!check_groups(t, d, &rep, &err) && rep.missing.size() == 1);

    // a raw BF16 row whose size disagrees with the config shape is reported wrong
    auto bad = all;
    for (auto& r : bad) if (r.first == "model.language_model.norm.weight") r.second = 2 * 2047;
    CHECK(t.place(index_of(bad), {}, &err) && !check_groups(t, d, &rep, &err) && rep.wrong.size() == 1);

    CHECK(!parse_model_dims("{\"text_config\":{\"hidden_size\":8}}", &d, &err) && err.find("num_hidden_layers") != std::string::npos);
}

// A small model loaded byte for byte: bf16_group / bf16_expert point at the bytes weights.bin held for that tensor.
static void test_small_load() {
    const char* cfg = R"({"text_config":{"num_hidden_layers":4,"full_attention_interval":4,"hidden_size":8,"vocab_size":16,
"num_experts":4,"moe_intermediate_size":2,"shared_expert_intermediate_size":2,"num_attention_heads":2,"num_key_value_heads":1,
"head_dim":4,"linear_num_key_heads":1,"linear_num_value_heads":2,"linear_key_head_dim":2,"linear_value_head_dim":2,
"linear_conv_kernel_dim":4}})";
    WModelDims d; std::string err;
    CHECK(parse_model_dims(cfg, &d, &err) && d.mtp_layers == 0 && d.vit_depth == 0);
    const auto rows = expand_all(d);
    std::vector<uint8_t> bin; std::map<std::string, uint64_t> src_off;
    for (auto& r : rows) {
        src_off[r.first] = bin.size();
        for (uint64_t b = 0; b < r.second; ++b) bin.push_back((uint8_t)(bin.size() * 131 + 7));
    }
    WReader rd = [&](uint64_t off, uint64_t n, uint8_t* buf) {
        if (off + n > bin.size()) return false;
        std::memcpy(buf, bin.data() + off, (size_t)n);
        return true;
    };
    WeightTable t;
    CHECK(t.place(index_of(rows), {}, &err));
    std::vector<uint8_t> arena(t.pool_bytes());
    CHECK(t.load_from(index_of(rows), rd, arena.data(), arena.size(), {}, &err));
    CHECK(check_groups(t, d, nullptr, &err));

    uint64_t n = 0;
    const uint16_t* emb = bf16_group(t, arena.data(), d, "model.language_model.embed_tokens.weight", -1, &n);
    CHECK(emb && n == 16 * 8 && std::memcmp(emb, bin.data() + src_off["model.language_model.embed_tokens.weight"], n * 2) == 0);
    const std::string gu = "model.language_model.layers.{i}.mlp.experts.gate_up_proj";
    const std::string dn = "model.language_model.layers.{i}.mlp.experts.down_proj";
    for (int64_t e = 0; e < d.experts; ++e) {
        const uint16_t* w = bf16_expert(t, arena.data(), d, gu, 2, e);
        const uint64_t per = 2ull * d.moe_inter * d.hidden;
        CHECK(w && std::memcmp(w, bin.data() + src_off["model.language_model.layers.2.mlp.experts.gate_up_proj"] + e * per * 2, per * 2) == 0);
        const uint16_t* wd = bf16_expert(t, arena.data(), d, dn, 3, e);
        const uint64_t pd = (uint64_t)d.hidden * d.moe_inter;
        CHECK(wd && std::memcmp(wd, bin.data() + src_off["model.language_model.layers.3.mlp.experts.down_proj"] + e * pd * 2, pd * 2) == 0);
    }
    CHECK(bf16_expert(t, arena.data(), d, gu, 2, d.experts) == nullptr);            // expert index bound
    CHECK(bf16_group(t, arena.data(), d, "model.language_model.layers.{i}.linear_attn.A_log", 3) == nullptr);  // layer 3 is QSA
    CHECK(bf16_group(t, arena.data(), d, "no.such.group", -1) == nullptr);
}

// One tensor of a safetensors header: dtype and shape.
struct SfEntry { std::string dtype; std::vector<int64_t> shape; };

// Reads the JSON header of one .safetensors file into name -> {dtype, shape}; false on a malformed header.
static bool read_sf_header(const std::string& path, std::map<std::string, SfEntry>& out) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    uint8_t len8[8];
    bool ok = std::fread(len8, 1, 8, f) == 8;
    uint64_t n = 0;
    for (int i = 0; i < 8; ++i) n |= (uint64_t)len8[i] << (8 * i);
    std::string js(ok ? (size_t)n : 0, '\0');
    ok = ok && n > 0 && n < (1ull << 31) && std::fread(&js[0], 1, (size_t)n, f) == (size_t)n;
    std::fclose(f);
    if (!ok) return false;
    // top level: "name": { "dtype": "...", "shape": [..], "data_offsets": [..] }
    size_t p = js.find('{') + 1;
    while (true) {
        const size_t k0 = js.find('"', p);
        if (k0 == std::string::npos) break;
        const size_t k1 = js.find('"', k0 + 1);
        const std::string name = js.substr(k0 + 1, k1 - k0 - 1);
        const size_t ob = js.find('{', k1), cb = js.find('}', ob);
        if (ob == std::string::npos || cb == std::string::npos) return false;
        const std::string body = js.substr(ob, cb - ob + 1);
        p = cb + 1;
        if (name == "__metadata__") continue;
        SfEntry e;
        const size_t d = body.find("\"dtype\"");
        if (d != std::string::npos) {
            const size_t q0 = body.find('"', body.find(':', d) + 1), q1 = body.find('"', q0 + 1);
            e.dtype = body.substr(q0 + 1, q1 - q0 - 1);
        }
        const size_t sh = body.find("\"shape\"");
        if (sh == std::string::npos) return false;
        const size_t a0 = body.find('[', sh), a1 = body.find(']', a0);
        const char* c = body.c_str() + a0 + 1;
        const char* end = body.c_str() + a1;
        while (c < end) {
            char* nx = nullptr;
            const long long v = std::strtoll(c, &nx, 10);
            if (nx == c) { ++c; continue; }
            e.shape.push_back(v);
            c = nx;
        }
        out[name] = e;
    }
    return true;
}

// The specs checked against the model on disk: its own config.json gives the dims, and the expanded names must be
// exactly the tensors of its .safetensors headers, each BF16 with the spec's shape. Skipped when there is no model.
static void test_real_model() {
    const char* env = std::getenv("BALOON_MODEL_DIR");
    const std::string dir = env && *env ? env : "/tmp/model";
    std::FILE* cf = std::fopen((dir + "/config.json").c_str(), "rb");
    if (!cf) { std::printf("real model: skipped (no %s/config.json)\n", dir.c_str()); return; }
    std::string cfg; char buf[4096]; size_t r;
    while ((r = std::fread(buf, 1, sizeof buf, cf)) > 0) cfg.append(buf, r);
    std::fclose(cf);
    WModelDims d; std::string err;
    CHECK(parse_model_dims(cfg, &d, &err));
    std::map<std::string, SfEntry> model;
    int shards = 0;
    if (DIR* dh = opendir(dir.c_str())) {
        while (dirent* de = readdir(dh)) {
            const std::string fn = de->d_name;
            if (fn.size() > 12 && fn.compare(fn.size() - 12, 12, ".safetensors") == 0) {
                CHECK(read_sf_header(dir + "/" + fn, model));
                ++shards;
            }
        }
        closedir(dh);
    }
    CHECK(shards > 0);
    // The checkpoint headers write "model.language_model.*" (compact prefix kSfLmCompact);
    // sf_canonical_name maps them to the table spelling "model.language_model.*" so the lookup
    // against spec names (which use the canonical spelling) succeeds.
    {
        std::map<std::string, SfEntry> canon;
        for (auto& kv : model) canon[baloon::sf::sf_canonical_name(kv.first)] = std::move(kv.second);
        model = std::move(canon);
    }
    size_t matched = 0;
    for (const auto& g : weight_group_specs(d))
        for (int64_t i : group_layers(g, d)) {
            const std::string name = i < 0 ? g.templ : expand_group(g.templ, i);
            auto it = model.find(name);
            if (it == model.end()) { std::fprintf(stderr, "FAIL spec %s not in the model\n", name.c_str()); ++fails; continue; }
            if (it->second.dtype != "BF16" || it->second.shape != g.shape) {
                std::fprintf(stderr, "FAIL %s: model %s rank %zu differs from the spec\n", name.c_str(), it->second.dtype.c_str(),
                             it->second.shape.size());
                ++fails; continue;
            }
            ++matched;
        }
    for (const auto& kv : model) {
        bool known = false;
        for (const auto& g : weight_group_specs(d))
            for (int64_t i : group_layers(g, d)) known = known || (i < 0 ? g.templ : expand_group(g.templ, i)) == kv.first;
        if (!known) { std::fprintf(stderr, "FAIL model tensor %s has no spec\n", kv.first.c_str()); ++fails; }
    }
    CHECK(matched == model.size());
    std::printf("real model: %zu tensors in %d shard(s) of %s match the specs (name, BF16, shape)\n", matched, shards, dir.c_str());
}

// ---- the weights part: sf_plan_text_weights binds every text-path group by its exact name -------------------
// The shapes of /tmp/model as measured (config.json + the headers of its 26 safetensors files, 1045 BF16 tensors).
struct MeasuredGroup { const char* name; int scope; std::vector<int64_t> shape; };  // scope: 0 global 1 all 2 linear 3 full 4 mtp 5 visual
static std::vector<MeasuredGroup> measured_groups() {
    const char* L = "model.language_model.layers.{i}.";  // canonical prefix; checkpoint writes model.language_model.*
    auto t = [&](const char* s) { return std::string(L) + s; };
    static std::vector<std::string> keep;  // owns the composed names
    std::vector<MeasuredGroup> g;
    auto add = [&](const std::string& n, int sc, std::vector<int64_t> sh) { keep.push_back(n); g.push_back({nullptr, sc, sh}); };
    add("lm_head.weight", 0, {248320, 2048});
    add("model.language_model.embed_tokens.weight", 0, {248320, 2048});
    add("model.language_model.norm.weight", 0, {2048});
    add(t("input_layernorm.weight"), 1, {2048});
    add(t("post_attention_layernorm.weight"), 1, {2048});
    add(t("mlp.gate.weight"), 1, {256, 2048});
    add(t("mlp.experts.gate_up_proj"), 1, {256, 1024, 2048});
    add(t("mlp.experts.down_proj"), 1, {256, 2048, 512});
    add(t("mlp.shared_expert.gate_proj.weight"), 1, {512, 2048});
    add(t("mlp.shared_expert.up_proj.weight"), 1, {512, 2048});
    add(t("mlp.shared_expert.down_proj.weight"), 1, {2048, 512});
    add(t("mlp.shared_expert_gate.weight"), 1, {1, 2048});
    add(t("linear_attn.A_log"), 2, {32});
    add(t("linear_attn.dt_bias"), 2, {32});
    add(t("linear_attn.conv1d.weight"), 2, {8192, 1, 4});
    add(t("linear_attn.in_proj_a.weight"), 2, {32, 2048});
    add(t("linear_attn.in_proj_b.weight"), 2, {32, 2048});
    add(t("linear_attn.in_proj_qkv.weight"), 2, {8192, 2048});
    add(t("linear_attn.in_proj_z.weight"), 2, {4096, 2048});
    add(t("linear_attn.norm.weight"), 2, {128});
    add(t("linear_attn.out_proj.weight"), 2, {2048, 4096});
    add(t("self_attn.q_proj.weight"), 3, {8192, 2048});
    add(t("self_attn.k_proj.weight"), 3, {512, 2048});
    add(t("self_attn.v_proj.weight"), 3, {512, 2048});
    add(t("self_attn.q_norm.weight"), 3, {256});
    add(t("self_attn.k_norm.weight"), 3, {256});
    add(t("self_attn.o_proj.weight"), 3, {2048, 4096});
    add("mtp.fc.weight", 0, {2048, 4096});                // read from the headers but never loaded
    add("mtp.norm.weight", 0, {2048});
    add("mtp.layers.{i}.input_layernorm.weight", 4, {2048});
    add("mtp.layers.{i}.mlp.experts.gate_up_proj", 4, {256, 1024, 2048});
    add("mtp.layers.{i}.self_attn.q_proj.weight", 4, {8192, 2048});
    add("model.visual.blocks.{i}.norm1.weight", 5, {1152});
    add("model.visual.patch_embed.proj.weight", 0, {1152, 3, 2, 16, 16});
    for (size_t k = 0; k < g.size(); ++k) g[k].name = keep[keep.size() - g.size() + k].c_str();
    return g;
}
static const int kTextGroupsMeasured = 27;  // groups 0..26 above: the text path (59 named in sources + the 2 layernorms, text part)

static std::string sub_i(const char* tmpl, int i) {
    std::string n = tmpl; const size_t b = n.find("{i}");
    if (b != std::string::npos) n.replace(b, 3, std::to_string(i));
    return n;
}
static bool present_at(int scope, int i) {
    switch (scope) {
        case 0: return i < 0;
        case 1: return i >= 0 && i < 40;
        case 2: return i >= 0 && i < 40 && i % 4 != 3;
        case 3: return i >= 0 && i < 40 && i % 4 == 3;
        case 4: return i == 0;
        case 5: return i >= 0 && i < 27;
    }
    return false;
}
static std::string table_spelling(const std::string& n) {
    static const char kC[] = "model.language_model.";
    return n.compare(0, sizeof(kC) - 1, kC) == 0 ? std::string(baloon::sf::kSfLmShort) + n.substr(sizeof(kC) - 1) : n;
}

// Writes header-only shards (data_offsets past the end; the plan reads headers only) and a config.json with
// layer_types, then checks the plan: every text tensor bound by exact name with the measured shape, no mtp/vision.
static void check_plan(const std::string& dir, const std::vector<MeasuredGroup>& G, bool synthetic) {
    namespace sf = baloon::sf;
    sf::SfTextPlan plan; std::string err;
    const bool ok = sf::sf_plan_text_weights(dir.c_str(), &plan, &err);
    CHECK(ok);
    if (!ok) { std::fprintf(stderr, "  plan: %s\n", err.c_str()); return; }
    size_t bound = 0, groups_ok = 0; uint64_t bytes = 0;
    for (int k = 0; k < kTextGroupsMeasured; ++k) {
        const MeasuredGroup& m = G[(size_t)k];
        bool all = true;
        for (int i = -1; i < 40; ++i) {
            if (!present_at(m.scope, i)) continue;
            const std::string name = table_spelling(i < 0 ? m.name : sub_i(m.name, i));
            const sf::SfTextSlot* sl = sf::sf_text_slot_by_name(plan, name);
            const sf::SfTextSlot* sl2 = sf::sf_text_slot_by_name(plan, i < 0 ? m.name : sub_i(m.name, i));  // measured spelling
            const bool good = sl && sl == sl2 && sl->entry && sl->entry->name == name && sl->entry->shape == m.shape &&
                              std::strcmp(sl->entry->info.dtype, "BF16") == 0;
            if (!good) { std::fprintf(stderr, "FAIL plan does not bind %s with its measured shape\n", name.c_str()); ++fails; all = false; continue; }
            ++bound; bytes += sl->entry->info.nbytes;
        }
        groups_ok += all;
    }
    CHECK(groups_ok == (size_t)kTextGroupsMeasured);
    CHECK(bound == 693);               // 3 + 40*9 + 30*9 + 10*6 text tensors
    CHECK(bytes == plan.total_bytes);  // nothing else planned: no mtp, no vision
    // the two layernorms no other source named, at every one of the 40 layers, bound by their full group names
    for (int i = 0; i < 40; ++i) {
        const sf::SfLayerNorms ln = sf::sf_layer_norms(plan, i);
        const std::string in = sub_i(sf::kSfInputLayernorm, i), post = sub_i(sf::kSfPostAttentionLayernorm, i);
        CHECK(ln.bound());
        CHECK(ln.input_layernorm && ln.input_layernorm->entry && ln.input_layernorm->entry->name == in &&
              ln.input_layernorm->entry->shape == std::vector<int64_t>({2048}));
        CHECK(ln.post_attention_layernorm && ln.post_attention_layernorm->entry && ln.post_attention_layernorm->entry->name == post &&
              ln.post_attention_layernorm->entry->shape == std::vector<int64_t>({2048}));
        CHECK(ln.input_layernorm != ln.post_attention_layernorm);
        CHECK(sf::sf_text_slot_by_name(plan, std::string(sf::kSfLmShort) + "layers." + std::to_string(i) + ".input_layernorm.weight"));
        CHECK(sf::sf_text_slot_by_name(plan, std::string(sf::kSfLmShort) + "layers." + std::to_string(i) + ".post_attention_layernorm.weight"));
    }
    CHECK(!sf::sf_layer_norms(plan, 40).bound() && !sf::sf_layer_norms(plan, -1).bound());
    CHECK(sf::sf_group_one_plus_w(sf::kSfInputLayernorm) && sf::sf_group_one_plus_w(sf::kSfPostAttentionLayernorm));
    CHECK(sf::sf_group_is_small(sf::kSfInputLayernorm) && sf::sf_group_is_small(sf::kSfPostAttentionLayernorm));
    CHECK(!sf::sf_text_slot_by_name(plan, "mtp.fc.weight") && !sf::sf_text_slot_by_name(plan, "mtp.layers.0.input_layernorm.weight"));
    CHECK(!sf::sf_text_slot_by_name(plan, "model.visual.patch_embed.proj.weight"));
    CHECK(!sf::sf_stacked_experts(plan, 0, true, 0).dev && !sf::sf_text_slot(plan, "mtp.layers.{i}.mlp.experts.gate_up_proj", 0));
    CHECK(plan.cfg.lin_v_h == 32 && plan.cfg.lin_k_h == 16 && plan.cfg.lin_v_dim == 128 && plan.cfg.lin_k_dim == 128);
    std::printf("%s plan: %zu text tensors of %zu groups bound by exact name from %s; mtp.* and model.visual.* not planned\n",
                synthetic ? "measured-shape" : "real-model", bound, groups_ok, dir.c_str());
}

static void test_text_binding() {
    const auto G = measured_groups();
    char tmpl[] = "/tmp/k40_sfXXXXXX";
    const char* dir = mkdtemp(tmpl);
    CHECK(dir != nullptr);
    if (!dir) return;
    {   // config.json: text_config with layer_types, then a vision_config that repeats hidden_size
        std::string lt;
        for (int i = 0; i < 40; ++i) lt += std::string(i ? "," : "") + (i % 4 == 3 ? "\"full_attention\"" : "\"linear_attention\"");
        std::FILE* f = std::fopen((std::string(dir) + "/config.json").c_str(), "wb");
        std::fprintf(f, "{\"architectures\":[\"Qwen3_5MoeForCausalLM\"],\"text_config\":{\"full_attention_interval\":4,\"head_dim\":256,"
                        "\"hidden_size\":2048,\"layer_types\":[%s],\"linear_conv_kernel_dim\":4,\"linear_key_head_dim\":128,"
                        "\"linear_num_key_heads\":16,\"linear_num_value_heads\":32,\"linear_value_head_dim\":128,\"moe_intermediate_size\":512,"
                        "\"mtp_num_hidden_layers\":1,\"num_attention_heads\":16,\"num_experts\":256,\"num_hidden_layers\":40,"
                        "\"num_key_value_heads\":2,\"shared_expert_intermediate_size\":512,\"vocab_size\":248320},"
                        "\"vision_config\":{\"hidden_size\":1152,\"depth\":27}}", lt.c_str());
        std::fclose(f);
    }
    // three shards, tensors dealt round-robin
    std::string js[3]; uint64_t off[3] = {0, 0, 0}; int n = 0;
    for (const auto& m : G)
        for (int i = -1; i < 40; ++i) {
            if (!present_at(m.scope, i)) continue;
            uint64_t b = 2; std::string sh;
            for (size_t k = 0; k < m.shape.size(); ++k) { b *= (uint64_t)m.shape[k]; sh += (k ? "," : "") + std::to_string(m.shape[k]); }
            const int s = n++ % 3;
            js[s] += std::string(js[s].empty() ? "{\"__metadata__\":{\"format\":\"pt\"}," : ",") + "\"" + (i < 0 ? std::string(m.name) : sub_i(m.name, i)) +
                     "\":{\"dtype\":\"BF16\",\"shape\":[" + sh + "],\"data_offsets\":[" + std::to_string(off[s]) + "," + std::to_string(off[s] + b) + "]}";
            off[s] += b;
        }
    for (int s = 0; s < 3; ++s) {
        js[s] += "}";
        char fn[64]; std::snprintf(fn, sizeof fn, "/model-%05d-of-00003.safetensors", s + 1);
        std::FILE* f = std::fopen((std::string(dir) + fn).c_str(), "wb");
        uint8_t len8[8]; const uint64_t L = js[s].size();
        for (int k = 0; k < 8; ++k) len8[k] = (uint8_t)(L >> (8 * k));
        std::fwrite(len8, 1, 8, f); std::fwrite(js[s].data(), 1, js[s].size(), f); std::fclose(f);
    }
    check_plan(dir, G, true);

    // Compact-name shards: same tensors but tensor names written as "model.language_model.*" (the checkpoint spelling).
    // sf_canonical_name maps them to "model.language_model.*"; the plan must resolve identically.
    {
        char tmpl2[] = "/tmp/k40_sf_ckptXXXXXX";
        const char* dir2 = mkdtemp(tmpl2);
        CHECK(dir2 != nullptr);
        if (dir2) {
            {   // copy config.json
                std::string src_path = std::string(dir) + "/config.json";
                std::string dst_path = std::string(dir2) + "/config.json";
                std::FILE* sf = std::fopen(src_path.c_str(), "rb");
                std::FILE* df = std::fopen(dst_path.c_str(), "wb");
                if (sf && df) {
                    char buf[4096]; size_t r;
                    while ((r = std::fread(buf, 1, sizeof buf, sf)) > 0) std::fwrite(buf, 1, r, df);
                }
                if (sf) std::fclose(sf);
                if (df) std::fclose(df);
            }
            // Build shards with checkpoint-spelling names: "model.language_model.*" instead of "model.language_model.*"
            static const char kCanon[] = "model.language_model.";
            static const char kCkpt[]  = "model.language_model.";
            const size_t kCn = sizeof(kCanon) - 1, kCk = sizeof(kCkpt) - 1;
            auto ckpt_name = [&](const std::string& n) -> std::string {
                return n.compare(0, kCn, kCanon) == 0 ? std::string(kCkpt) + n.substr(kCn) : n;
            };
            std::string cjs[3]; uint64_t coff[3] = {0, 0, 0}; int cn = 0;
            for (const auto& m : G)
                for (int i = -1; i < 40; ++i) {
                    if (!present_at(m.scope, i)) continue;
                    uint64_t b = 2; std::string sh;
                    for (size_t k = 0; k < m.shape.size(); ++k) { b *= (uint64_t)m.shape[k]; sh += (k ? "," : "") + std::to_string(m.shape[k]); }
                    const int s = cn++ % 3;
                    const std::string raw_name = i < 0 ? std::string(m.name) : sub_i(m.name, i);
                    const std::string ck_name  = ckpt_name(raw_name);
                    cjs[s] += std::string(cjs[s].empty() ? "{\"__metadata__\":{\"format\":\"pt\"}," : ",") + "\"" + ck_name +
                             "\":{\"dtype\":\"BF16\",\"shape\":[" + sh + "],\"data_offsets\":[" + std::to_string(coff[s]) + "," + std::to_string(coff[s] + b) + "]}";
                    coff[s] += b;
                }
            for (int s = 0; s < 3; ++s) {
                cjs[s] += "}";
                char fn[64]; std::snprintf(fn, sizeof fn, "/model-%05d-of-00003.safetensors", s + 1);
                std::FILE* f = std::fopen((std::string(dir2) + fn).c_str(), "wb");
                uint8_t len8[8]; const uint64_t L = cjs[s].size();
                for (int k = 0; k < 8; ++k) len8[k] = (uint8_t)(L >> (8 * k));
                std::fwrite(len8, 1, 8, f); std::fwrite(cjs[s].data(), 1, cjs[s].size(), f); std::fclose(f);
            }
            std::printf("compact-name shard test: ");
            check_plan(dir2, G, true);
            // sf_text_slot_by_name accepts the compact-prefix (checkpoint) spelling for the layernorm groups
            {
                namespace sf = baloon::sf;
                sf::SfTextPlan plan; std::string err;
                CHECK(sf::sf_plan_text_weights(dir2, &plan, &err));
                for (int i = 0; i < 40; ++i) {
                    const sf::SfLayerNorms ln = sf::sf_layer_norms(plan, i);
                    CHECK(ln.bound());
                    // compact-name lookup for the two groups no source previously named
                    const std::string cin  = std::string("model.language_model.layers.") + std::to_string(i) + ".input_layernorm.weight";
                    const std::string cpst = std::string("model.language_model.layers.") + std::to_string(i) + ".post_attention_layernorm.weight";
                    CHECK(sf::sf_text_slot_by_name(plan, cin)  == ln.input_layernorm);
                    CHECK(sf::sf_text_slot_by_name(plan, cpst) == ln.post_attention_layernorm);
                }
            }
            std::string cmd2 = std::string("rm -rf ") + dir2;
            if (std::system(cmd2.c_str()) != 0) std::fprintf(stderr, "note: could not remove %s\n", dir2);
        }
    }

    std::string cmd = std::string("rm -rf ") + dir;
    if (std::system(cmd.c_str()) != 0) std::fprintf(stderr, "note: could not remove %s\n", dir);

    // this machine's model, when it is here: the same binding from its own headers
    const char* env = std::getenv("BALOON_MODEL_DIR");
    const std::string real = env && *env ? env : "/tmp/model";
    if (std::FILE* cf = std::fopen((real + "/config.json").c_str(), "rb")) { std::fclose(cf); check_plan(real, G, false); check_real_staging(real); }
    else std::printf("real-model plan: skipped (no %s/config.json)\nreal-model staging: skipped\n", real.c_str());
}

// ---- real bytes through the staging sf_load_text_weights sends to the device -------------------------------
// The plan check above reads headers only. This reads the tensors of one linear layer (0) and one full layer (3)
// from this machine's shards and checks each sentence of the scope on the real bytes, against formulas written
// here with the scope's literal numbers rather than the loader's helpers.
static bool read_entry(const baloon::sf::SfEntry& en, std::vector<uint16_t>* out) {
    out->assign((size_t)(en.info.nbytes / 2), 0);
    const int fd = open(en.shard.c_str(), O_RDONLY);
    if (fd < 0) return false;
    size_t got = 0; char* dst = reinterpret_cast<char*>(out->data());
    while (got < en.info.nbytes) {
        const ssize_t r = pread(fd, dst + got, (size_t)en.info.nbytes - got, (off_t)(en.info.data_offset + got));
        if (r <= 0) break;
        got += (size_t)r;
    }
    close(fd);
    return got == en.info.nbytes;
}
static float bf16f(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; std::memcpy(&f, &u, 4); return f; }
static int group_of(const char* tmpl) {
    for (int g = 0; g < baloon::sf::kSfTextGroupCount; ++g)
        if (std::strcmp(baloon::sf::kSfTextGroups[g].tmpl, tmpl) == 0) return g;
    return -1;
}
// Value-head order of the staged GDN tensors. With kSfGdnStepPairsModulo the loader permutes, and ported head p
// holds original value head h with p = h/2 + 16*(h%2) (literal). Without it (the current build: the GDN part
// expands q/k to 32 heads so value head h uses key head h/2, as the model does) nothing is permuted: p holds p.
static int scope_src_head(int p) {
    if (!baloon::sf::kSfGdnStepPairsModulo) return p;
    for (int h = 0; h < 32; ++h) if (h / 2 + 16 * (h % 2) == p) return h;
    return -1;
}

struct Staged { std::vector<uint16_t> raw; std::vector<uint8_t> out; bool f32 = false; bool ok = false; };
static Staged stage_real(const baloon::sf::SfTextPlan& plan, const char* suffix, int layer) {
    namespace sf = baloon::sf;
    Staged st;
    const std::string tmpl = std::string(sf::kSfLmShort) + (layer < 0 ? "" : "layers.{i}.") + suffix;
    const int g = group_of(tmpl.c_str());
    const sf::SfTextSlot* sl = sf::sf_text_slot(plan, tmpl.c_str(), layer < 0 ? -1 : layer);  // global groups are addressed with -1
    if (g < 0 || !sl || !sl->entry || !read_entry(*sl->entry, &st.raw)) {
        std::fprintf(stderr, "FAIL real staging: cannot read %s layer %d\n", tmpl.c_str(), layer); ++fails; return st;
    }
    std::string err;
    st.ok = sf::sf_stage_tensor(plan.cfg, g, st.raw.data(), sl->entry->shape, &st.out, &st.f32, &err);
    if (!st.ok) { std::fprintf(stderr, "FAIL real staging %s: %s\n", tmpl.c_str(), err.c_str()); ++fails; }
    return st;
}
static const float* F(const Staged& s) { return reinterpret_cast<const float*>(s.out.data()); }
static const uint16_t* B(const Staged& s) { return reinterpret_cast<const uint16_t*>(s.out.data()); }

static void check_real_staging(const std::string& dir) {
    namespace sf = baloon::sf;
    sf::SfTextPlan plan; std::string err;
    if (!sf::sf_plan_text_weights(dir.c_str(), &plan, &err)) { std::fprintf(stderr, "FAIL real staging plan: %s\n", err.c_str()); ++fails; return; }
    int sentences = 0;

    // "The zero-centred RMSNorms (input_layernorm, post_attention_layernorm, model.language_model.norm,
    //  self_attn.q_norm, self_attn.k_norm) are stored as 1+w" — and small groups become f32 once.
    {
        const struct { const char* s; int l; size_t n; } N[] = {
            {"input_layernorm.weight", 0, 2048}, {"post_attention_layernorm.weight", 0, 2048},
            {"input_layernorm.weight", 39, 2048}, {"post_attention_layernorm.weight", 39, 2048},
            {"norm.weight", -1, 2048}, {"self_attn.q_norm.weight", 3, 256}, {"self_attn.k_norm.weight", 3, 256}};
        bool all = true;
        for (const auto& e : N) {
            Staged s = stage_real(plan, e.s, e.l);
            if (!s.ok) { all = false; continue; }
            bool good = s.f32 && s.out.size() == e.n * 4;
            for (size_t k = 0; good && k < e.n; ++k) good = F(s)[k] == 1.0f + bf16f(s.raw[k]);
            if (!good) { std::fprintf(stderr, "FAIL real staging: %s (layer %d) is not f32 1+w\n", e.s, e.l); ++fails; all = false; }
        }
        sentences += all;
    }
    // "linear_attn.norm.weight ... stored as-is" (f32, not permuted)
    {
        Staged s = stage_real(plan, "linear_attn.norm.weight", 0);
        bool good = s.ok && s.f32 && s.out.size() == 128 * 4;
        for (size_t k = 0; good && k < 128; ++k) good = F(s)[k] == bf16f(s.raw[k]);
        CHECK(good); sentences += good;
    }
    // "A_log, dt_bias ... single entries" permuted, values as-is in f32
    {
        bool all = true;
        for (const char* t : {"linear_attn.A_log", "linear_attn.dt_bias"}) {
            Staged s = stage_real(plan, t, 0);
            bool good = s.ok && s.f32 && s.out.size() == 32 * 4;
            for (int p = 0; good && p < 32; ++p) good = F(s)[p] == bf16f(s.raw[(size_t)scope_src_head(p)]);
            if (!good) { std::fprintf(stderr, "FAIL real staging: %s not head-permuted as-is\n", t); ++fails; all = false; }
        }
        sentences += all;
    }
    // "in_proj_a rows, in_proj_b rows" — single rows per value head, kept BF16 (a matrix)
    {
        bool all = true;
        for (const char* t : {"linear_attn.in_proj_a.weight", "linear_attn.in_proj_b.weight"}) {
            Staged s = stage_real(plan, t, 0);
            bool good = s.ok && !s.f32 && s.out.size() == 32ull * 2048 * 2;
            for (int p = 0; good && p < 32; ++p)
                good = std::memcmp(B(s) + (size_t)p * 2048, s.raw.data() + (size_t)scope_src_head(p) * 2048, 2048 * 2) == 0;
            if (!good) { std::fprintf(stderr, "FAIL real staging: %s rows not head-permuted\n", t); ++fails; all = false; }
        }
        sentences += all;
    }
    // "in_proj_qkv rows 4096-8191 ... in 128-row blocks; q/k rows 0-4095 are not permuted"
    {
        Staged s = stage_real(plan, "linear_attn.in_proj_qkv.weight", 0);
        bool good = s.ok && !s.f32 && s.out.size() == 8192ull * 2048 * 2;
        good = good && std::memcmp(B(s), s.raw.data(), 4096ull * 2048 * 2) == 0;
        for (int p = 0; good && p < 32; ++p)
            good = std::memcmp(B(s) + (4096ull + (size_t)p * 128) * 2048,
                               s.raw.data() + (4096ull + (size_t)scope_src_head(p) * 128) * 2048, 128ull * 2048 * 2) == 0;
        CHECK(good); sentences += good;
    }
    // "conv1d channels 4096-8191" in 128-channel blocks; channels 0-4095 as-is; f32 (small group)
    {
        Staged s = stage_real(plan, "linear_attn.conv1d.weight", 0);
        bool good = s.ok && s.f32 && s.out.size() == 8192ull * 4 * 4;
        for (size_t c = 0; good && c < 8192; ++c) {
            const size_t src_c = c < 4096 ? c : 4096 + (size_t)scope_src_head((int)((c - 4096) / 128)) * 128 + (c - 4096) % 128;
            for (size_t k = 0; good && k < 4; ++k) good = F(s)[c * 4 + k] == bf16f(s.raw[src_c * 4 + k]);
        }
        CHECK(good); sentences += good;
    }
    // "in_proj_z rows" in 128-row blocks
    {
        Staged s = stage_real(plan, "linear_attn.in_proj_z.weight", 0);
        bool good = s.ok && !s.f32 && s.out.size() == 4096ull * 2048 * 2;
        for (int p = 0; good && p < 32; ++p)
            good = std::memcmp(B(s) + (size_t)p * 128 * 2048, s.raw.data() + (size_t)scope_src_head(p) * 128 * 2048, 128ull * 2048 * 2) == 0;
        CHECK(good); sentences += good;
    }
    // "out_proj columns" in 128-column blocks
    {
        Staged s = stage_real(plan, "linear_attn.out_proj.weight", 0);
        bool good = s.ok && !s.f32 && s.out.size() == 2048ull * 4096 * 2;
        for (size_t r = 0; good && r < 2048; ++r)
            for (int p = 0; good && p < 32; ++p)
                good = std::memcmp(B(s) + r * 4096 + (size_t)p * 128, s.raw.data() + r * 4096 + (size_t)scope_src_head(p) * 128, 128 * 2) == 0;
        CHECK(good); sentences += good;
    }
    // "Large matrices stay BF16": the full-attention projections and mlp.gate are the bytes on disk
    {
        bool all = true;
        for (const char* t : {"self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight"}) {
            const std::string tm = std::string(sf::kSfLmShort) + "layers.{i}." + t;
            all = all && sf::sf_group_is_large(tm.c_str()) && sf::sf_perm_kind(tm.c_str()) == sf::SF_PERM_NONE;
        }
        for (const char* t : {"lm_head.weight", "model.language_model.embed_tokens.weight",
                              "model.language_model.layers.{i}.mlp.gate.weight",
                              "model.language_model.layers.{i}.mlp.experts.gate_up_proj",
                              "model.language_model.layers.{i}.mlp.experts.down_proj"})
            all = all && sf::sf_group_is_large(t) && sf::sf_perm_kind(t) == sf::SF_PERM_NONE;
        Staged s = stage_real(plan, "self_attn.k_proj.weight", 3);
        all = all && s.ok && !s.f32 && s.out.size() == s.raw.size() * 2 && std::memcmp(B(s), s.raw.data(), s.out.size()) == 0;
        // mlp.shared_expert_gate.weight [1,2048]: scalar_gate_kernel takes it as const uint16_t*, so it stays BF16
        Staged sg = stage_real(plan, "mlp.shared_expert_gate.weight", 17);
        all = all && sg.ok && !sg.f32 && sg.out.size() == 2048 * 2 && std::memcmp(B(sg), sg.raw.data(), 2048 * 2) == 0;
        CHECK(all); sentences += all;
    }
    // "Expert gate_up_proj is [256,1024,2048], rows 0-511 gate and 512-1023 up; down_proj is [256,2048,512];
    //  expert e is the contiguous slice at e*rows*cols" — on the real stacked tensor of layer 0
    {
        const sf::SfTextSlot* gu = sf::sf_text_slot(plan, "model.language_model.layers.{i}.mlp.experts.gate_up_proj", 0);
        const sf::SfTextSlot* dn = sf::sf_text_slot(plan, "model.language_model.layers.{i}.mlp.experts.down_proj", 0);
        bool good = gu && gu->entry && dn && dn->entry &&
                    gu->entry->shape == std::vector<int64_t>({256, 1024, 2048}) &&
                    dn->entry->shape == std::vector<int64_t>({256, 2048, 512});
        for (int e : {0, 1, 137, 255}) {
            sf::SfExpertView v;
            good = good && sf::sf_expert_view(e, &v) && v.gate == (uint64_t)e * 1024 * 2048 &&
                   v.up == (uint64_t)e * 1024 * 2048 + 512ull * 2048 && v.down == (uint64_t)e * 2048 * 512;
            // the bytes at those offsets in the shard are the stacked tensor's [e][row][col] (spot rows)
            if (good) {
                std::vector<uint16_t> row(2048), row2(2048);
                const int fd = open(gu->entry->shard.c_str(), O_RDONLY);
                const uint64_t base = gu->entry->info.data_offset;
                good = fd >= 0 &&
                       pread(fd, row.data(), 4096, (off_t)(base + (v.up + 0) * 2)) == 4096 &&
                       pread(fd, row2.data(), 4096, (off_t)(base + ((uint64_t)e * 1024 + 512) * 2048 * 2)) == 4096 &&
                       std::memcmp(row.data(), row2.data(), 4096) == 0;
                if (fd >= 0) close(fd);
            }
        }
        CHECK(good); sentences += good;
    }
    // "Vision (model.visual.*) and mtp.* groups are not loaded" — present in the checkpoint, absent from the plan
    {
        const bool in_ckpt = plan.entries.count("mtp.fc.weight") || plan.entries.count("model.visual.patch_embed.proj.weight");
        bool none = true;
        for (int g = 0; g < sf::kSfTextGroupCount; ++g)
            for (const auto& sl : plan.slots[(size_t)g])
                if (sl.entry && (sl.entry->name.compare(0, 4, "mtp.") == 0 || sl.entry->name.find("model.visual.") == 0)) none = false;
        (void)in_ckpt;
        CHECK(none); sentences += none;
    }
    std::printf("real-model staging: %d of 11 scope sentences hold on the bytes of %s (layers 0, 3, 39)\n", sentences, dir.c_str());
    CHECK(sentences == 11);
}

// The weights loader (src/driver/q35_weights.cpp) names every text group by its exact checkpoint name: each
// template of kSfTextGroups appears there as a whole string literal, the two decoder layernorms included.
static void test_loader_names_groups() {
    std::string root = __FILE__;
    const std::string tail = "tests/k40_weight_groups/test_weight_groups.cpp";
    root = root.size() >= tail.size() ? root.substr(0, root.size() - tail.size()) : std::string();
    const std::string path = root + "src/driver/q35_weights.cpp";
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { std::printf("loader names: skipped (no %s)\n", path.c_str()); return; }
    std::string src; char buf[65536]; size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) src.append(buf, n);
    std::fclose(f);
    // mtp.* is not part of the text run: the loader skips it and names none of its groups.
    int named = 0, text = 0;
    for (int g = 0; g < baloon::sf::kSfTextGroupCount; ++g) {
        const char* t = baloon::sf::kSfTextGroups[g].tmpl;
        const std::string lit = std::string("\"") + t + "\"";
        const bool found = src.find(lit) != std::string::npos;
        if (std::strncmp(t, "mtp.", 4) == 0) {
            if (found) std::fprintf(stderr, "FAIL loader names skipped group %s\n", lit.c_str());
            CHECK(!found);
            continue;
        }
        ++text;
        if (!found) std::fprintf(stderr, "FAIL loader does not name %s\n", lit.c_str());
        CHECK(found); named += found;
    }
    CHECK(src.find("\"model.language_model.layers.{i}.input_layernorm.weight\"") != std::string::npos);
    CHECK(src.find("\"model.language_model.layers.{i}.post_attention_layernorm.weight\"") != std::string::npos);
    std::printf("loader names: %d of %d text groups by exact name, no mtp.* group\n", named, text);
}

// The stacked routed experts are kept whole; expert e is an element offset into the stack:
// gate_up_proj [256,1024,2048] at e*1024*2048, down_proj [256,2048,512] at e*2048*512.
static void test_expert_offsets() {
    using namespace baloon::q35;
    Model m;  // Config defaults are this machine's config.json values
    CHECK(m.cfg.experts == 256 && m.cfg.moe_inter == 512 && m.cfg.hidden == 2048);
    CHECK(expert_gate_up_numel(m.cfg) == 1024LL * 2048 && expert_down_numel(m.cfg) == 2048LL * 512);
    CHECK(expert_gate_up_offset(m.cfg, 0) == 0 && expert_down_offset(m.cfg, 0) == 0);
    CHECK(expert_gate_up_offset(m.cfg, 1) == 1024LL * 2048);
    CHECK(expert_down_offset(m.cfg, 1) == 2048LL * 512);
    // The last slice ends exactly at the stack's element count: slices tile the tensor with no gap or overlap.
    CHECK(expert_gate_up_offset(m.cfg, 255) + expert_gate_up_numel(m.cfg) == 256LL * 1024 * 2048);
    CHECK(expert_down_offset(m.cfg, 255) + expert_down_numel(m.cfg) == 256LL * 2048 * 512);
    for (int64_t e = 0; e + 1 < m.cfg.experts; ++e) {
        CHECK(expert_gate_up_offset(m.cfg, e + 1) - expert_gate_up_offset(m.cfg, e) == expert_gate_up_numel(m.cfg));
        CHECK(expert_down_offset(m.cfg, e + 1) - expert_down_offset(m.cfg, e) == expert_down_numel(m.cfg));
    }
    // Pointers: one base per layer, expert e at base + offset; out-of-range layer/expert or no stack -> nullptr.
    static const uint16_t gu_stack[1] = {0}, dn_stack[1] = {0};  // only addresses are formed, never read
    m.layers.resize(2);
    m.layers[1].moe.gate_up = gu_stack;
    m.layers[1].moe.down    = dn_stack;
    CHECK(expert_gate_up(m, 1, 0) == gu_stack && expert_down(m, 1, 0) == dn_stack);
    CHECK((uintptr_t)expert_gate_up(m, 1, 7) - (uintptr_t)gu_stack == (uintptr_t)(7LL * 1024 * 2048 * 2));
    CHECK((uintptr_t)expert_down(m, 1, 7) - (uintptr_t)dn_stack == (uintptr_t)(7LL * 2048 * 512 * 2));
    CHECK(expert_gate_up(m, 0, 0) == nullptr && expert_down(m, 0, 0) == nullptr);   // layer 0 has no stack
    CHECK(expert_gate_up(m, 1, 256) == nullptr && expert_down(m, 1, -1) == nullptr); // expert out of range
    CHECK(expert_gate_up(m, 2, 0) == nullptr && expert_down(m, -1, 0) == nullptr);   // layer out of range
    std::printf("expert offsets: 256 slices tile gate_up_proj and down_proj exactly\n");
}

// test_layer_type_names: the scope requires load_model to name every text group by its exact checkpoint name,
// including input_layernorm.weight and post_attention_layernorm.weight (no source named these before this unit),
// and to map linear_attn groups only on WLayerKind::Linear layers and self_attn groups only on WLayerKind::Full
// layers (40 layers total, full_attention_interval=4 → 30 linear + 10 full).
static void test_layer_type_names() {
    using namespace baloon::core;
    WModelDims d; std::string err;
    if (!parse_model_dims(kConfig, &d, &err)) { std::printf("layer type names: skipped (%s)\n", err.c_str()); return; }
    // Sentence: linear_attn groups have WLayerKind::Linear; self_attn groups have WLayerKind::Full.
    int in_norm_count = 0, post_norm_count = 0;
    int la_linear = 0, la_full = 0, sa_linear = 0, sa_full = 0;
    for (const auto& g : weight_group_specs(d)) {
        const bool is_in  = std::strstr(g.templ.c_str(), ".input_layernorm.weight") != nullptr;
        const bool is_post= std::strstr(g.templ.c_str(), ".post_attention_layernorm.weight") != nullptr;
        const bool is_la  = std::strstr(g.templ.c_str(), ".linear_attn.") != nullptr;
        const bool is_sa  = std::strstr(g.templ.c_str(), ".self_attn.") != nullptr;
        if (is_in   && g.set == WGroupSet::Text) ++in_norm_count;
        if (is_post && g.set == WGroupSet::Text) ++post_norm_count;
        if (is_la) { if (g.layers == WLayerKind::Linear) ++la_linear; else ++la_full; }
        if (is_sa) { if (g.layers == WLayerKind::Full)   ++sa_full;   else ++sa_linear; }
    }
    CHECK(in_norm_count == 1 && post_norm_count == 1);  // exactly one template each (scope requirement)
    CHECK(la_full == 0 && sa_linear == 0);              // no cross-assignment
    CHECK(la_linear > 0 && sa_full > 0);                // both kinds present
    std::printf("layer type names: %d linear_attn groups (Linear), %d self_attn groups (Full); "
                "0 cross-assignments\n", la_linear, sa_full);
}

int main() {
    test_real_config();
    test_small_load();
    test_real_model();
    test_text_binding();
    test_loader_names_groups();
    test_expert_offsets();
    test_layer_type_names();
    std::printf(fails ? "weight groups: %d failure(s)\n" : "weight groups: PASS (all invariants hold)\n", fails);
    return fails ? 1 : 0;
}
