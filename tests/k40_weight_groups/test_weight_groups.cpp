// test_weight_groups.cpp - invariants of the weight loader's tensor-group specs, checked against this machine's
// config.json (Qwen3_5MoeForCausalLM, 1045 BF16 tensors) and through a real load_from of a small synthetic model.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <map>
#include <string>
#include <vector>

#include "baloon/core_weights.hpp"

using namespace baloon::core;

static int fails = 0;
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

int main() {
    test_real_config();
    test_small_load();
    test_real_model();
    std::printf(fails ? "weight groups: %d failure(s)\n" : "weight groups: PASS (all invariants hold)\n", fails);
    return fails ? 1 : 0;
}
