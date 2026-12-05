// q35_weights.cpp - load_model / free_model of include/baloon/q35_model.hpp (weights part of uintegration01529aaa82b9).
// Plans the text path from model.safetensors.index.json and the shard headers (sf_plan_text_weights_indexed), mmaps
// the shards read-only, uploads the dense groups to one device in CHUNK-sized copies, and leaves the routed expert
// stacks in the mmaps, registered with the device when possible.
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "baloon/q35_model.hpp"
#include "baloon/safetensors_loader.hpp"

namespace baloon {
namespace q35 {
namespace {

namespace sf = ::baloon::sf;

std::string lm(const char* rest) { return std::string(sf::kSfLmShort) + rest; }

// text_config of config.json as a string (the whole file when there is no text_config).
std::string read_text_config_json(const std::string& dir) {
    std::string js;
    std::FILE* f = std::fopen((dir + "/config.json").c_str(), "rb");
    if (!f) return js;
    char buf[4096]; size_t r;
    while ((r = std::fread(buf, 1, sizeof(buf), f)) > 0) js.append(buf, r);
    std::fclose(f);
    const size_t k = js.find("\"text_config\"");
    const size_t b = k == std::string::npos ? k : js.find('{', k);
    if (b == std::string::npos) return js;
    int depth = 0; bool in_str = false;
    for (size_t e = b; e < js.size(); ++e) {
        const char c = js[e];
        if (in_str) { if (c == '\\') ++e; else if (c == '"') in_str = false; continue; }
        if (c == '"') in_str = true;
        else if (c == '{') ++depth;
        else if (c == '}' && --depth == 0) return js.substr(b, e - b + 1);
    }
    return js;
}

// First numeric value of "key" in js (nested objects included); def when absent.
double scan_number(const std::string& js, const char* key, double def) {
    const std::string pat = std::string("\"") + key + "\"";
    size_t k = 0;
    while ((k = js.find(pat, k)) != std::string::npos) {
        size_t p = k + pat.size();
        while (p < js.size() && (js[p] == ' ' || js[p] == '\t' || js[p] == '\n' || js[p] == '\r')) ++p;
        if (p < js.size() && js[p] == ':') {
            ++p;
            while (p < js.size() && (js[p] == ' ' || js[p] == '\t' || js[p] == '\n' || js[p] == '\r')) ++p;
            char* end = nullptr;
            const double v = std::strtod(js.c_str() + p, &end);
            if (end != js.c_str() + p) return v;
        }
        k = p;
    }
    return def;
}

bool upload(Model& m, const void* src, size_t nbytes, void** dev, std::string& err, const char* what) {
    void* d = nullptr;
    cudaError_t e = cudaMalloc(&d, nbytes);
    if (e != cudaSuccess) { err = std::string("cudaMalloc ") + std::to_string(nbytes) + " B for " + what + ": " + cudaGetErrorString(e); return false; }
    m.dev_allocs.push_back(d);
    const size_t chunk = (size_t)wldr::kChunk;  // theory weight_loader: CHUNK = 8388608
    for (size_t o = 0; o < nbytes; o += chunk) {
        const size_t n = nbytes - o < chunk ? nbytes - o : chunk;
        e = cudaMemcpy(static_cast<char*>(d) + o, static_cast<const char*>(src) + o, n, cudaMemcpyHostToDevice);
        if (e != cudaSuccess) { err = std::string("cudaMemcpy H2D for ") + what + ": " + cudaGetErrorString(e); return false; }
    }
    m.device_bytes += nbytes;
    *dev = d;
    return true;
}

// Registers the page ranges that cover the given [ptr, ptr+len) pieces of one mapping (merged, so no page is
// registered twice). Returns the registered ranges; an empty result means the device refused them.
std::vector<std::pair<void*, size_t>> register_ranges(std::vector<std::pair<const char*, size_t>> pieces) {
    const uintptr_t pg = (uintptr_t)sysconf(_SC_PAGESIZE);
    std::vector<std::pair<uintptr_t, uintptr_t>> r;
    for (auto& p : pieces) {
        const uintptr_t a = (uintptr_t)p.first & ~(pg - 1);
        const uintptr_t b = ((uintptr_t)p.first + p.second + pg - 1) & ~(pg - 1);
        r.push_back({a, b});
    }
    std::sort(r.begin(), r.end());
    std::vector<std::pair<uintptr_t, uintptr_t>> merged;
    for (auto& x : r) {
        if (!merged.empty() && x.first <= merged.back().second) merged.back().second = std::max(merged.back().second, x.second);
        else merged.push_back(x);
    }
    std::vector<std::pair<void*, size_t>> done;
    for (auto& x : merged) {
        void* a = (void*)x.first; const size_t len = (size_t)(x.second - x.first);
        cudaError_t e = cudaErrorUnknown;
#ifdef cudaHostRegisterReadOnly
        e = cudaHostRegister(a, len, cudaHostRegisterMapped | cudaHostRegisterReadOnly);
        if (e != cudaSuccess) (void)cudaGetLastError();
#endif
        if (e != cudaSuccess) e = cudaHostRegister(a, len, cudaHostRegisterMapped);
        if (e != cudaSuccess) {
            (void)cudaGetLastError();
            for (auto& d : done) cudaHostUnregister(d.first);
            return {};
        }
        done.push_back({a, len});
    }
    return done;
}

}  // namespace

void free_model(Model& m) {
    if (!m.dev_allocs.empty()) cudaSetDevice(m.device);
    for (void* d : m.dev_allocs) cudaFree(d);
    for (auto& mp : m.maps) {
        for (auto& r : mp.registered) cudaHostUnregister(r.first);
        if (mp.addr) munmap(mp.addr, mp.len);
    }
    m = Model();
}

bool load_model(const std::string& dir, Model& m, std::string& err) { return load_model(dir, m, err, LoadOptions()); }

bool load_model(const std::string& dir, Model& m, std::string& err, const LoadOptions& opt) {
    free_model(m);
    err.clear();
    // 1. plan: config.json, model.safetensors.index.json, the listed shard headers; every text-path tensor bound by
    //    name with its dtype (BF16) and shape checked; mtp.* and model.visual.* are skipped.
    sf::SfTextPlan plan;
    if (!sf::sf_plan_text_weights_indexed(dir.c_str(), &plan, &err)) return false;
    const sf::SfModelCfg& sc = plan.cfg;
    const std::string tj = read_text_config_json(dir);
    Config& c = m.cfg;
    c.layers = sc.layers; c.hidden = sc.hidden; c.vocab = sc.vocab; c.experts = sc.experts;
    c.experts_per_tok = (int)scan_number(tj, "num_experts_per_tok", 0);
    c.moe_inter = sc.moe_inter; c.shared_inter = sc.sh_inter; c.q_heads = sc.q_heads; c.kv_heads = sc.kv_heads;
    c.head_dim = sc.head_dim;
    c.rotary_dim = (int)(sc.head_dim * scan_number(tj, "partial_rotary_factor", 1.0) + 0.5);
    c.lin_k_heads = sc.lin_k_h; c.lin_k_dim = sc.lin_k_dim; c.lin_v_heads = sc.lin_v_h; c.lin_v_dim = sc.lin_v_dim;
    c.conv_k = sc.conv_k; c.full_attn_interval = sc.attn_iv;
    c.rms_eps = (float)scan_number(tj, "rms_norm_eps", 1e-6);
    c.rope_theta = scan_number(tj, "rope_theta", 1e7);
    c.eos = (int)scan_number(tj, "eos_token_id", 248044);
    if (c.lin_k_heads <= 0 || c.lin_v_heads % c.lin_k_heads != 0) { err = "config.json: linear_num_value_heads is not a multiple of linear_num_key_heads"; return false; }
    m.device = opt.device;
    m.gdn_vheads_permuted = sf::kSfGdnStepPairsModulo;
    cudaError_t ce = cudaSetDevice(opt.device);
    if (ce != cudaSuccess) { err = "cudaSetDevice " + std::to_string(opt.device) + ": " + cudaGetErrorString(ce); return false; }

    // 2. mmap every shard that holds a planned tensor, whole file, read-only.
    std::map<std::string, size_t> map_of;  // shard path -> index into m.maps
    for (int g = 0; g < sf::kSfTextGroupCount; ++g)
        for (const auto& sl : plan.slots[(size_t)g]) {
            if (!sl.entry || map_of.count(sl.entry->shard)) continue;
            const std::string& path = sl.entry->shard;
            const int fd = open(path.c_str(), O_RDONLY);
            struct stat st;
            if (fd < 0 || fstat(fd, &st) != 0) { if (fd >= 0) close(fd); err = "open " + path; free_model(m); return false; }
            void* a = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
            close(fd);
            if (a == MAP_FAILED) { err = "mmap " + path; free_model(m); return false; }
            Model::Mapping mp; mp.path = path; mp.addr = a; mp.len = (size_t)st.st_size;
            map_of[path] = m.maps.size();
            m.maps.push_back(mp);
        }
    auto raw_of = [&](const sf::SfEntry& en) -> const char* {
        return static_cast<const char*>(m.maps[map_of[en.shard]].addr) + en.info.data_offset;
    };

    // 3. dense groups to the device; routed experts stay in the mmaps.
    std::vector<std::vector<const void*>> host(plan.slots.size());
    for (int g = 0; g < sf::kSfTextGroupCount; ++g) {
        const char* tmpl = sf::kSfTextGroups[g].tmpl;
        host[(size_t)g].assign(plan.slots[(size_t)g].size(), nullptr);
        for (size_t l = 0; l < plan.slots[(size_t)g].size(); ++l) {
            sf::SfTextSlot& sl = plan.slots[(size_t)g][l];
            if (!sl.entry) continue;
            const sf::SfEntry& en = *sl.entry;
            const uint16_t* raw = reinterpret_cast<const uint16_t*>(raw_of(en));
            if (sf::sf_group_host_resident(tmpl)) {
                host[(size_t)g][l] = raw;
                m.host_expert_bytes += en.info.nbytes;
                continue;
            }
            const std::string what = en.name;
            if (sf::sf_group_is_small(tmpl)) {  // A_log, dt_bias, conv1d, norms -> f32
                std::vector<float> f;
                bool one_plus = false;
                if (!sf::sf_stage_small_by_data(sc, g, raw, en.shape, &f, &one_plus, &err)) { free_model(m); return false; }
                if (sf::sf_group_one_plus_w(tmpl)) { if (one_plus) ++m.norms_one_plus; else ++m.norms_plain; }
                if (!upload(m, f.data(), f.size() * sizeof(float), &sl.dev, err, what.c_str())) { free_model(m); return false; }
                sl.f32 = true; sl.nbytes = f.size() * sizeof(float);
            } else {  // BF16 matrix, row-major as stored (value-head blocks reordered for linear attention)
                const int kind = sf::sf_perm_kind(tmpl);
                const void* src = raw;
                std::vector<uint16_t> perm;
                if (kind != sf::SF_PERM_NONE) {
                    perm.resize((size_t)en.info.elem_count);
                    if (!sf::sf_permute_linear_attn(kind, raw, perm.data(), en.shape, sc.lin_v_h, sc.lin_k_h, sc.lin_v_dim, sc.lin_k_dim, &err)) {
                        err = what + ": " + err; free_model(m); return false;
                    }
                    src = perm.data();
                }
                if (!upload(m, src, (size_t)en.info.nbytes, &sl.dev, err, what.c_str())) { free_model(m); return false; }
                sl.f32 = false; sl.nbytes = en.info.nbytes;
            }
            sl.device = opt.device;
        }
    }

    // 4. bind by name.
    auto group_of = [](const std::string& tmpl) -> int {
        for (int g = 0; g < sf::kSfTextGroupCount; ++g) if (tmpl == sf::kSfTextGroups[g].tmpl) return g;
        return -1;
    };
    std::string missing;
    auto dev = [&](const std::string& tmpl, int layer) -> const void* {
        const sf::SfTextSlot* s = sf::sf_text_slot(plan, tmpl.c_str(), layer);
        if (!s || !s->dev) { if (missing.empty()) missing = tmpl + " layer " + std::to_string(layer); return nullptr; }
        return s->dev;
    };
    auto hst = [&](const std::string& tmpl, int layer) -> const uint16_t* {
        const int g = group_of(tmpl);
        const void* p = (g >= 0 && layer >= 0 && layer < (int)host[(size_t)g].size()) ? host[(size_t)g][(size_t)layer] : nullptr;
        if (!p && missing.empty()) missing = tmpl + " layer " + std::to_string(layer);
        return static_cast<const uint16_t*>(p);
    };
    auto bf = [&](const char* rest, int l) { return static_cast<const uint16_t*>(dev(lm(rest), l)); };
    auto f32 = [&](const char* rest, int l) { return static_cast<const float*>(dev(lm(rest), l)); };
    m.embed = bf("embed_tokens.weight", -1);
    m.lm_head = static_cast<const uint16_t*>(dev("lm_head.weight", -1));
    m.final_norm = f32("norm.weight", -1);
    m.layers.resize((size_t)c.layers);
    for (int i = 0; i < c.layers; ++i) {
        Layer& L = m.layers[(size_t)i];
        L.index = i;
        L.full_attn = sf::sf_layer_is_full(sc, i);
        L.input_norm = f32("layers.{i}.input_layernorm.weight", i);
        L.post_attn_norm = f32("layers.{i}.post_attention_layernorm.weight", i);
        if (L.full_attn) {
            L.q_proj = bf("layers.{i}.self_attn.q_proj.weight", i);
            L.k_proj = bf("layers.{i}.self_attn.k_proj.weight", i);
            L.v_proj = bf("layers.{i}.self_attn.v_proj.weight", i);
            L.o_proj = bf("layers.{i}.self_attn.o_proj.weight", i);
            L.q_norm = f32("layers.{i}.self_attn.q_norm.weight", i);
            L.k_norm = f32("layers.{i}.self_attn.k_norm.weight", i);
        } else {
            L.lin_in_qkv = bf("layers.{i}.linear_attn.in_proj_qkv.weight", i);
            L.lin_in_z = bf("layers.{i}.linear_attn.in_proj_z.weight", i);
            L.lin_in_a = bf("layers.{i}.linear_attn.in_proj_a.weight", i);
            L.lin_in_b = bf("layers.{i}.linear_attn.in_proj_b.weight", i);
            L.lin_out = bf("layers.{i}.linear_attn.out_proj.weight", i);
            L.lin_conv = f32("layers.{i}.linear_attn.conv1d.weight", i);
            L.lin_A_log = f32("layers.{i}.linear_attn.A_log", i);
            L.lin_dt_bias = f32("layers.{i}.linear_attn.dt_bias", i);
            L.lin_norm = f32("layers.{i}.linear_attn.norm.weight", i);
        }
        L.router = bf("layers.{i}.mlp.gate.weight", i);
        L.shared_gate_proj = bf("layers.{i}.mlp.shared_expert.gate_proj.weight", i);
        L.shared_up_proj = bf("layers.{i}.mlp.shared_expert.up_proj.weight", i);
        L.shared_down_proj = bf("layers.{i}.mlp.shared_expert.down_proj.weight", i);
        L.shared_expert_gate = bf("layers.{i}.mlp.shared_expert_gate.weight", i);
        L.experts_gate_up = hst(lm("layers.{i}.mlp.experts.gate_up_proj"), i);
        L.experts_down = hst(lm("layers.{i}.mlp.experts.down_proj"), i);
    }
    if (!missing.empty()) { err = "not loaded: " + missing; free_model(m); return false; }

    // 5. pin + map the expert stacks when the device accepts it (not an error when it does not).
    if (opt.register_experts) {
        const uint64_t gu_bytes = (uint64_t)c.experts * 2 * c.moe_inter * c.hidden * 2;
        const uint64_t dn_bytes = (uint64_t)c.experts * c.hidden * c.moe_inter * 2;
        std::map<size_t, std::vector<std::pair<const char*, size_t>>> pieces;
        auto map_index = [&](const void* p) -> long {
            for (size_t k = 0; k < m.maps.size(); ++k) {
                const char* a = static_cast<const char*>(m.maps[k].addr);
                if ((const char*)p >= a && (const char*)p < a + m.maps[k].len) return (long)k;
            }
            return -1;
        };
        for (const Layer& L : m.layers) {
            const long a = map_index(L.experts_gate_up), b = map_index(L.experts_down);
            if (a >= 0) pieces[(size_t)a].push_back({(const char*)L.experts_gate_up, (size_t)gu_bytes});
            if (b >= 0) pieces[(size_t)b].push_back({(const char*)L.experts_down, (size_t)dn_bytes});
        }
        for (auto& kv : pieces) {
            m.maps[kv.first].registered = register_ranges(kv.second);
            for (auto& r : m.maps[kv.first].registered) m.pinned_bytes += r.second;
        }
        auto mapped = [&](const uint16_t* p) -> const uint16_t* {
            const long k = map_index(p);
            if (k < 0 || m.maps[(size_t)k].registered.empty()) return nullptr;
            void* d = nullptr;
            if (cudaHostGetDevicePointer(&d, const_cast<uint16_t*>(p), 0) != cudaSuccess) { (void)cudaGetLastError(); return nullptr; }
            return static_cast<const uint16_t*>(d);
        };
        for (Layer& L : m.layers) {
            L.experts_gate_up_mapped = mapped(L.experts_gate_up);
            L.experts_down_mapped = mapped(L.experts_down);
            L.experts_pinned = L.experts_gate_up_mapped && L.experts_down_mapped;
        }
    }
    return true;
}

}  // namespace q35
}  // namespace baloon

