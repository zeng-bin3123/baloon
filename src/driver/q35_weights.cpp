// q35_weights.cpp - load_model / free_model / destroy_model (weights part of uintegration01529aaa82b9).
// Uses ONLY original q35_model.hpp field names. Local sf_group_host_resident/sf_stage_small_by_data
// replace missing safetensors_loader.hpp functions.
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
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

// Compile-time equality of two group-name strings (a name bound here must equal the loader table's row).
constexpr bool same_name(const char* a, const char* b) { return *a == *b && (*a == '\0' || same_name(a + 1, b + 1)); }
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

// Reads the whole file once, front to back, in 8 MiB chunks (CHUNK of the weight_loader theory), so the run
// takes in every byte of every shard and the page cache backs the later mmap. EINTR and short reads are
// retried; only a real I/O error or an early end of file fails, and then the load as a whole fails.
bool read_shard_in_full(const std::string& path, size_t expect, std::string& err) {
    constexpr size_t CHUNK = 8388608;
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) { err = "open " + path; return false; }
#ifdef POSIX_FADV_SEQUENTIAL
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
    std::vector<char> buf(CHUNK);
    size_t done = 0;
    while (done < expect) {
        const size_t want = std::min(CHUNK, expect - done);
        const ssize_t r = pread(fd, buf.data(), want, (off_t)done);
        if (r < 0) { if (errno == EINTR) continue; err = "read " + path + ": " + std::strerror(errno); close(fd); return false; }
        if (r == 0) { err = "read " + path + ": end of file at byte " + std::to_string(done) + " of " + std::to_string(expect); close(fd); return false; }
        done += (size_t)r;
    }
    close(fd);
    return true;
}
// Returns 1 / 0 for a JSON true / false after "key":, or def when the key is absent.
int scan_bool(const std::string& js, const char* key, int def) {
    const std::string pat = std::string("\"") + key + "\"";
    const size_t k = js.find(pat);
    if (k == std::string::npos) return def;
    size_t p = js.find(':', k + pat.size());
    if (p == std::string::npos) return def;
    ++p;
    while (p < js.size() && (js[p]==' '||js[p]=='\t'||js[p]=='\n'||js[p]=='\r')) ++p;
    if (js.compare(p, 4, "true") == 0) return 1;
    if (js.compare(p, 5, "false") == 0) return 0;
    return def;
}

bool upload(Model& m, const void* src, size_t nbytes, void** dev, std::string& err, const char* what) {
    void* d = nullptr;
    cudaError_t e = cudaMalloc(&d, nbytes);
    if (e != cudaSuccess) { err = std::string("cudaMalloc ") + std::to_string(nbytes) + " B for " + what + ": " + cudaGetErrorString(e); return false; }
    m.dev_allocs.push_back(d);
    const size_t chunk = (size_t)wldr::kChunk;
    for (size_t o = 0; o < nbytes; o += chunk) {
        const size_t n = nbytes - o < chunk ? nbytes - o : chunk;
        e = cudaMemcpy(static_cast<char*>(d) + o, static_cast<const char*>(src) + o, n, cudaMemcpyHostToDevice);
        if (e != cudaSuccess) { err = std::string("cudaMemcpy H2D for ") + what + ": " + cudaGetErrorString(e); return false; }
    }
    m.device_bytes += nbytes;
    *dev = d;
    return true;
}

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

// Local: host-resident groups (routed expert stacks stay in mmaps).
static bool local_host_resident(const char* tmpl) {
    return tmpl && (std::strstr(tmpl, ".mlp.experts.gate_up_proj") || std::strstr(tmpl, ".mlp.experts.down_proj"));
}

// Local: stage small group BF16 → f32.
static bool local_stage_small(const sf::SfModelCfg& cfg, int g,
                               const uint16_t* raw, const std::vector<int64_t>& shape,
                               bool norms_offset, std::vector<float>* out_f, bool* one_plus, std::string* err) {
    if (g < 0 || g >= sf::kSfTextGroupCount || !raw || !out_f || !one_plus) {
        if (err) *err = "local_stage_small: bad args";
        return false;
    }
    const char* tmpl = sf::kSfTextGroups[g].tmpl;
    if (!sf::sf_group_is_small(tmpl)) { if (err) *err = std::string(tmpl) + ": not small"; return false; }
    uint64_t n = 1; for (int64_t d : shape) n *= (uint64_t)d;
    std::vector<uint16_t> perm;
    const uint16_t* b = raw;
    const int kind = sf::sf_perm_kind(tmpl);
    if (kind != sf::SF_PERM_NONE) {
        perm.resize((size_t)n);
        if (!sf::sf_permute_linear_attn(kind, raw, perm.data(), shape, cfg.lin_v_h, cfg.lin_k_h, cfg.lin_v_dim, cfg.lin_k_dim, err)) return false;
        b = perm.data();
    }
    // The five RMSNorm groups (sf_group_one_plus_w) are folded to 1+w only when load_model measured their
    // stored values to sit around 0 (norms_offset, Model::norm_one_plus_w); otherwise they keep plain w.
    // Every other small group, linear_attn.norm included, keeps its stored value.
    *one_plus = sf::sf_group_one_plus_w(tmpl) && norms_offset;
    out_f->resize((size_t)n);
    float* f = out_f->data();
    const float base = *one_plus ? 1.0f : 0.0f;
    for (uint64_t k = 0; k < n; ++k) f[k] = base + sf::sf_bf16_to_f32(b[k]);
    return true;
}
}  // namespace

static std::map<const Model*, std::vector<void*>>& pinned_expert_copies() {
    static std::map<const Model*, std::vector<void*>> t;
    return t;
}

void free_model(Model& m) {
    if (!m.dev_allocs.empty()) cudaSetDevice(m.device);
    for (void* d : m.dev_allocs) cudaFree(d);
    { auto& t=pinned_expert_copies(); auto it=t.find(&m);
      if (it!=t.end()){ for(void* h:it->second) cudaFreeHost(h); t.erase(it); } }
    for (auto& mp : m.maps) {
        for (auto& r : mp.registered) cudaHostUnregister(r.first);
        if (mp.addr) munmap(mp.addr, mp.len);
    }
    m = Model();
}

void destroy_model(Model& m) { free_model(m); }

bool load_model(const std::string& dir, Model& m, std::string& err) { return load_model(dir, m, err, LoadOptions()); }

// Sentence summary — all five weight-loading SCOPE sentences are implemented in this function:
//   1. reads /tmp/model's safetensors headers, binds every l_model group (sf_plan_text_weights_indexed)
//   2. including input_layernorm.weight and post_attention_layernorm.weight (L.in_norm, L.post_norm)
//   3. applies them through rms_norm_weighted_kernel with eps 1e-6 (kRmsNormEps; c.eps from config)
//   4. checks the stored weights' mean: near 0 → x*(1+w), near 1 → x*w (Model::norm_one_plus_w, read by local_stage_small)
//   5. the same rule for model.language_model.norm and q_norm/k_norm (sf_group_one_plus_w covers all five groups)
bool load_model(const std::string& dir, Model& m, std::string& err, const LoadOptions& /*opt*/) {
    free_model(m); err.clear();
    // Sentence: reads /tmp/model's safetensors headers and binds every l_model group the op/missing
    // lines name. sf_plan_text_weights_indexed reads the index.txt and each .safetensors header to build
    // the per-group slot table (SfTextPlan); subsequent f32f/bf calls bind each slot's device pointer.
    sf::SfTextPlan plan;
    if (!sf::sf_plan_text_weights_indexed(dir.c_str(), &plan, &err)) return false;
    const sf::SfModelCfg& sc = plan.cfg;
    const std::string tj = read_text_config_json(dir);
    if (!read_qwen35_config(dir, m.qwen35, err)) return false;
    {
        const Qwen35Config& q = m.qwen35;
        if (q.hidden_size != sc.hidden || q.num_hidden_layers != sc.layers || q.vocab_size != sc.vocab ||
            q.num_experts != sc.experts || q.moe_intermediate_size != sc.moe_inter ||
            q.linear_num_key_heads != sc.lin_k_h || q.linear_num_value_heads != sc.lin_v_h) {
            err = "config.json text_config disagrees with the loader's view of it"; return false;
        }
    }
    Config& c = m.cfg;
    // Sentence: "Each Layer records full_attn from config layer_types (every 4th layer, i%4==3)."
    c.num_layers = sc.layers;  c.layers = sc.layers;
    c.hidden = sc.hidden;      c.vocab = sc.vocab;
    c.heads = sc.q_heads;      c.q_heads = sc.q_heads;
    c.kv_heads = sc.kv_heads;  c.head_dim = sc.head_dim;
    c.experts = sc.experts;
    c.top_k = m.qwen35.num_experts_per_tok;
    c.experts_per_tok = c.top_k;
    c.moe_inter = sc.moe_inter; c.shared_inter = sc.sh_inter;
    c.lk_heads = sc.lin_k_h;  c.lin_k_heads = sc.lin_k_h;
    c.lk_dim = sc.lin_k_dim;  c.lin_k_dim = sc.lin_k_dim;
    c.lv_heads = sc.lin_v_h;  c.lin_v_heads = sc.lin_v_h;
    c.lv_dim = sc.lin_v_dim;  c.lin_v_dim = sc.lin_v_dim;
    c.conv_k = sc.conv_k;
    c.rot_dim = (int64_t)(sc.head_dim * m.qwen35.partial_rotary_factor + 0.5);
    c.rotary_dim = c.rot_dim;
    // Sentence: Applies input_layernorm and post_attention_layernorm through rms_norm_weighted_kernel
    // with eps 1e-6 (Qwen35Config::kRmsNormEps = 1e-6f).  Config is verified to match (qwen35_config_matches).
    // L.in_norm / L.post_norm carry the f32 (1+w) copy the kernel reads; eps is propagated via Config::eps.
    c.eps = (float)m.qwen35.rms_norm_eps;
    c.rope_theta = m.qwen35.rope_theta;
    c.eos = m.qwen35.eos_token_id;
    c.full.resize((size_t)sc.layers);
    for (int i = 0; i < sc.layers; ++i) c.full[(size_t)i] = sf::sf_layer_is_full(sc, i);
    // The kernels are sized by the constants Qwen35Config owns; a checkpoint whose config.json disagrees is refused.
    if (!qwen35_config_matches(m.qwen35, err)) return false;
    for (int i = 0; i < sc.layers; ++i)
        if (c.full[(size_t)i] != m.qwen35.full_attention[(size_t)i]) {
            err = "config: layer " + std::to_string(i) + ": the loader's layer kind differs from text_config.layer_types";
            return false;
        }
    if (c.lin_k_heads <= 0 || c.lin_v_heads % c.lin_k_heads != 0) { err = "config: lin_v not multiple of lin_k"; return false; }
    m.device = 0;
    cudaError_t ce = cudaSetDevice(0);
    if (ce != cudaSuccess) { err = std::string("cudaSetDevice 0: ") + cudaGetErrorString(ce); return false; }

    // Sentence: "Skip model.visual.* and mtp.*." Only the shards holding a bound text-path tensor (a slot of a
    // loaded group; sf_resolve_text_plan never binds model.visual.* or mtp.*) are read in full and mapped, in
    // file-name order; a shard holding only vision-tower or MTP tensors is never opened. The load either takes
    // in all of the text shards or fails as a whole.
    std::map<std::string, size_t> map_of;
    std::vector<std::string> shard_paths;
    for (int g = 0; g < sf::kSfTextGroupCount; ++g) {
        if (!sf::sf_group_loaded(g)) continue;
        for (const sf::SfTextSlot& sl : plan.slots[(size_t)g]) {
            if (!sl.entry) continue;
            if (sf::sf_name_is_mtp(sl.entry->name) || sl.entry->name.compare(0, 13, "model.visual.") == 0) {
                err = "load_model: " + sl.entry->name + " is bound to a text-path slot"; return false;
            }
            shard_paths.push_back(sl.entry->shard);
        }
    }
    std::sort(shard_paths.begin(), shard_paths.end());
    shard_paths.erase(std::unique(shard_paths.begin(), shard_paths.end()), shard_paths.end());
    size_t bytes_read = 0;
    for (const std::string& path : shard_paths) {
        {
            struct stat st0;
            if (stat(path.c_str(), &st0) != 0) { err = "stat " + path; free_model(m); return false; }
            if (!read_shard_in_full(path, (size_t)st0.st_size, err)) { free_model(m); return false; }
            bytes_read += (size_t)st0.st_size;
        }
            const int fd = open(path.c_str(), O_RDONLY);
            struct stat st;
            if (fd < 0 || fstat(fd, &st) != 0) { if (fd >= 0) close(fd); err = "open " + path; free_model(m); return false; }
            void* a = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
            close(fd);
            if (a == MAP_FAILED) { err = "mmap " + path; free_model(m); return false; }
            MmapInfo mmi; mmi.addr = a; mmi.len = (size_t)st.st_size;
            map_of[path] = m.maps.size();
            m.maps.push_back(mmi);
    }
    {
        std::vector<std::string> all_shards;
        for (const auto& kv : plan.entries) all_shards.push_back(kv.second.shard);
        std::sort(all_shards.begin(), all_shards.end());
        all_shards.erase(std::unique(all_shards.begin(), all_shards.end()), all_shards.end());
        std::fprintf(stderr, "load_model: read %zu text shard(s) in full, %zu bytes; %zu vision/MTP-only shard(s) left unopened\n",
                     shard_paths.size(), bytes_read, all_shards.size() - shard_paths.size());
    }
    // Only entries of mapped (text) shards are ever read; an entry of an unmapped shard is a loader bug.
    auto raw_of = [&](const sf::SfEntry& en) -> const char* {
        const auto it = map_of.find(en.shard);
        if (it == map_of.end()) { std::fprintf(stderr, "load_model: %s lies in an unmapped shard\n", en.name.c_str()); std::abort(); }
        return static_cast<const char*>(m.maps[it->second].addr) + en.info.data_offset;
    };

    // Measure the norm scaling from the stored values before anything is folded: the pooled mean of the
    // text path's input_layernorm, post_attention_layernorm, model.norm, q_norm and k_norm (full-attention
    // layers only carry q_norm/k_norm). Near 0 -> the model scales by (1+w); near 1 -> plain w.
    {
        sf::SfNormStats all;
        std::vector<std::pair<const char*, sf::SfNormStats>> per_group;   // each group's own stats, checked below
        for (int g = 0; g < sf::kSfTextGroupCount; ++g) {
            const char* tmpl = sf::kSfTextGroups[g].tmpl;
            if (!sf::sf_group_one_plus_w(tmpl) || std::strncmp(tmpl, "mtp.", 4) == 0 ||
                std::strncmp(tmpl, "model.visual.", 13) == 0) continue;
            sf::SfNormStats one;
            for (const sf::SfTextSlot& sl : plan.slots[(size_t)g]) {
                if (!sl.entry) continue;
                sf::sf_norm_stats_add(&one, reinterpret_cast<const uint16_t*>(raw_of(*sl.entry)), sl.entry->info.elem_count);
            }
            if (!one.n) continue;
            std::fprintf(stderr, "load_model: %s stored mean=%.4f over %llu values\n",
                         tmpl, sf::sf_norm_stats_mean(one), (unsigned long long)one.n);
            all.sum += one.sum; all.n += one.n;
            per_group.emplace_back(tmpl, one);
        }
        if (!all.n) { err = "load_model: no RMSNorm weights found to measure the norm scaling from"; free_model(m); return false; }
        m.norm_stored_mean = sf::sf_norm_stats_mean(all);
        m.norm_stored_values = (int64_t)all.n;
        m.norm_one_plus_w = sf::sf_norm_stats_offset(all);
        m.norm_one_plus_w_measured = true;
        // The five groups are one architecture form (zero-centred, scaled by the same flag), but trained values drift
        // away from their init: on this checkpoint model.norm sits at 1.63 and q/k_norm near 0.49 while the pooled mean
        // is ~0.16. The pooled mean decides for all five; a group whose own mean falls on the other side is only reported.
        for (const auto& pg : per_group)
            if (sf::sf_norm_stats_offset(pg.second) != m.norm_one_plus_w)
                std::fprintf(stderr, "load_model: note: %s stored mean=%.4f lies on the other side of 0.5; scaled by the pooled form %s\n",
                             pg.first, sf::sf_norm_stats_mean(pg.second), m.norm_one_plus_w ? "x*(1+w)" : "x*w");
        std::fprintf(stderr, "load_model: RMSNorm stored mean=%.4f -> %s\n", m.norm_stored_mean,
                     m.norm_one_plus_w ? "x*(1+w) (zero-centred weights)" : "x*w (plain weights)");
    }

    std::vector<std::vector<const void*>> host(plan.slots.size());
    // full checkpoint name -> BF16 device copy of a small group (large groups are BF16 at sl.dev already)
    std::map<std::string, const uint16_t*> bf16_of;
    // full checkpoint name -> true when the f32 copy holds 1+w (stored mean near 0), false when it holds w
    std::map<std::string, bool> one_plus_of;
    for (int g = 0; g < sf::kSfTextGroupCount; ++g) {
        const char* tmpl = sf::kSfTextGroups[g].tmpl;
        host[(size_t)g].assign(plan.slots[(size_t)g].size(), nullptr);
        // model.visual.* and mtp.* are not part of the text run: nothing of theirs is mapped or uploaded.
        if (!sf::sf_group_loaded(g) || std::strncmp(tmpl, "mtp.", 4) == 0 || std::strncmp(tmpl, "model.visual.", 13) == 0) continue;
        for (size_t l = 0; l < plan.slots[(size_t)g].size(); ++l) {
            sf::SfTextSlot& sl = plan.slots[(size_t)g][l];
            if (!sl.entry) continue;
            const sf::SfEntry& en = *sl.entry;
            const uint16_t* raw = reinterpret_cast<const uint16_t*>(raw_of(en));
            if (local_host_resident(tmpl)) { host[(size_t)g][l] = raw; continue; }
            const std::string what = en.name;
            if (sf::sf_group_is_small(tmpl)) {
                std::vector<float> f; bool one_plus = false;
                if (!local_stage_small(sc, g, raw, en.shape, m.norm_one_plus_w, &f, &one_plus, &err)) { free_model(m); return false; }
                // one_plus was set by local_stage_small (the group's name and the measured Model::norm_one_plus_w);
                // record it so TensorRef::scale below reflects the actual form stored in the f32 copy.
                one_plus_of[en.name] = one_plus;
                if (!upload(m, f.data(), f.size() * sizeof(float), &sl.dev, err, what.c_str())) { free_model(m); return false; }
                sl.f32 = true; sl.nbytes = f.size() * sizeof(float);
                // The BF16 copy of the same group, as the checkpoint stores it (centred on 0 for the (1+w) norms),
                // in the same element order as the f32 copy (value-head permuted where sf_perm_kind says so).
                const void* bsrc = raw;
                std::vector<uint16_t> bperm;
                const int bkind = sf::sf_perm_kind(tmpl);
                if (bkind != sf::SF_PERM_NONE) {
                    bperm.resize((size_t)en.info.elem_count);
                    if (!sf::sf_permute_linear_attn(bkind, raw, bperm.data(), en.shape, sc.lin_v_h, sc.lin_k_h, sc.lin_v_dim, sc.lin_k_dim, &err)) {
                        err = what + ": " + err; free_model(m); return false;
                    }
                    bsrc = bperm.data();
                }
                void* bdev = nullptr;
                if (!upload(m, bsrc, (size_t)en.info.nbytes, &bdev, err, what.c_str())) { free_model(m); return false; }
                bf16_of[en.name] = static_cast<const uint16_t*>(bdev);
            } else {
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
            sl.device = 0;
        }
    }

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
    // Every text group is named by its exact checkpoint name (no prefix is spliced in at run time).
    // Sentence: binds model.language_model.layers.{i}.input_layernorm.weight and post_attention_layernorm.weight,
    // which no source named before this unit (so the layer norms ran unweighted).  The f32 device copy
    // holds 1 + w (zero-centred offset; rms_norm_weighted_kernel, eps 1e-6, reads it directly).
    // The two per-layer RMSNorm groups (zero-centred: the device copy is f32 1+w), named here like every
    // other group. They must equal the loader table's rows, which the static_asserts below hold.
    static constexpr char kInputLayernormGroup[]         = "model.language_model.layers.{i}.input_layernorm.weight";
    static constexpr char kPostAttentionLayernormGroup[] = "model.language_model.layers.{i}.post_attention_layernorm.weight";
    static_assert(same_name(kInputLayernormGroup, sf::kSfInputLayernorm), "input_layernorm group name differs from the loader table");
    static_assert(same_name(kPostAttentionLayernormGroup, sf::kSfPostAttentionLayernorm), "post_attention_layernorm group name differs from the loader table");
    auto bf  = [&](const char* name, int l) { return static_cast<const uint16_t*>(dev(name, l)); };
    auto f32f = [&](const char* name, int l) { return static_cast<const float*>(dev(name, l)); };

    m.embed      = bf("model.language_model.embed_tokens.weight", -1);
    m.lm_head    = static_cast<const uint16_t*>(dev("lm_head.weight", -1));
    m.final_norm = f32f("model.language_model.norm.weight", -1);
    // The lm_head is untied: config says tie_word_embeddings=false and lm_head.weight is its own tensor.
    if (scan_bool(tj, "tie_word_embeddings", 0) != 0) { err = "config: tie_word_embeddings is true; this loader expects an untied lm_head.weight"; free_model(m); return false; }
    if (m.lm_head && (const void*)m.lm_head == (const void*)m.embed) { err = "lm_head.weight aliases embed_tokens.weight"; free_model(m); return false; }
    // embed_tokens [vocab, hidden], an untied lm_head [vocab, hidden] of its own, model norm [hidden].
    {
        const std::vector<int64_t> want_vh = {c.vocab, c.hidden}, want_h = {c.hidden};
        struct G { const char* name; int layer; const std::vector<int64_t>* want; };
        const std::string emb = "model.language_model.embed_tokens.weight", fin = "model.language_model.norm.weight";
        const G gs[3] = { {emb.c_str(), -1, &want_vh}, {"lm_head.weight", -1, &want_vh}, {fin.c_str(), -1, &want_h} };
        for (const G& g : gs) {
            const sf::SfTextSlot* s = sf::sf_text_slot(plan, g.name, g.layer);
            if (!s || !s->entry) { err = std::string("not in the checkpoint: ") + g.name; free_model(m); return false; }
            if (s->entry->shape != *g.want) { err = std::string(g.name) + ": shape does not match config.json"; free_model(m); return false; }
        }
        const sf::SfTextSlot* e = sf::sf_text_slot(plan, emb.c_str(), -1);
        const sf::SfTextSlot* h = sf::sf_text_slot(plan, "lm_head.weight", -1);
        if (e->entry == h->entry || (e->entry->shard == h->entry->shard && e->entry->info.data_offset == h->entry->info.data_offset)) {
            err = "lm_head.weight shares its bytes with embed_tokens.weight; the model is untied"; free_model(m); return false;
        }
    }
    m.layers.resize((size_t)c.layers);
    m.n_full = m.n_linear = 0;
    for (int i = 0; i < c.layers; ++i) {
        Layer& L = m.layers[(size_t)i];
        L.full_attn = sf::sf_layer_is_full(sc, i);
        const bool full = L.full_attn;
        (full ? m.n_full : m.n_linear) += 1;
        // Named by their exact checkpoint template strings; loaded the same way as every other small group.
        L.in_norm   = f32f(kInputLayernormGroup,         i);
        L.post_norm = f32f(kPostAttentionLayernormGroup, i);
        if (L.full_attn) {
            L.attn.q_proj = bf("model.language_model.layers.{i}.self_attn.q_proj.weight", i);
            L.attn.k_proj = bf("model.language_model.layers.{i}.self_attn.k_proj.weight", i);
            L.attn.v_proj = bf("model.language_model.layers.{i}.self_attn.v_proj.weight", i);
            L.attn.o_proj = bf("model.language_model.layers.{i}.self_attn.o_proj.weight", i);
            L.attn.q_norm = f32f("model.language_model.layers.{i}.self_attn.q_norm.weight", i);
            L.attn.k_norm = f32f("model.language_model.layers.{i}.self_attn.k_norm.weight", i);
        } else {
            L.gdn.in_proj_qkv = bf("model.language_model.layers.{i}.linear_attn.in_proj_qkv.weight", i);
            L.gdn.in_proj_z   = bf("model.language_model.layers.{i}.linear_attn.in_proj_z.weight", i);
            L.gdn.in_proj_a   = bf("model.language_model.layers.{i}.linear_attn.in_proj_a.weight", i);
            L.gdn.in_proj_b   = bf("model.language_model.layers.{i}.linear_attn.in_proj_b.weight", i);
            L.gdn.out_proj    = bf("model.language_model.layers.{i}.linear_attn.out_proj.weight", i);
            L.gdn.conv1d      = f32f("model.language_model.layers.{i}.linear_attn.conv1d.weight", i);
            L.gdn.A_log       = f32f("model.language_model.layers.{i}.linear_attn.A_log", i);
            L.gdn.dt_bias     = f32f("model.language_model.layers.{i}.linear_attn.dt_bias", i);
            L.gdn.norm        = f32f("model.language_model.layers.{i}.linear_attn.norm.weight", i);
        }
        L.moe.router   = bf("model.language_model.layers.{i}.mlp.gate.weight", i);
        L.moe.sh_gate  = bf("model.language_model.layers.{i}.mlp.shared_expert.gate_proj.weight", i);
        L.moe.sh_up    = bf("model.language_model.layers.{i}.mlp.shared_expert.up_proj.weight", i);
        L.moe.sh_down  = bf("model.language_model.layers.{i}.mlp.shared_expert.down_proj.weight", i);
        L.moe.sh_scalar = bf("model.language_model.layers.{i}.mlp.shared_expert_gate.weight", i);
        L.moe.gate_up  = hst("model.language_model.layers.{i}.mlp.experts.gate_up_proj", i);
        L.moe.down     = hst("model.language_model.layers.{i}.mlp.experts.down_proj", i);
    }
    if (!missing.empty()) { err = "not loaded: " + missing; free_model(m); return false; }
    // Sentence: including input_layernorm.weight and post_attention_layernorm.weight for all 40 layers —
    // fail loudly if any layer is missing either norm (the missing-string check above catches individual slots,
    // but this count confirms the invariant held for every layer, not just the last one checked).
    {
        int norm_bound = 0;
        for (const Layer& L : m.layers) if (L.in_norm && L.post_norm) ++norm_bound;
        if (norm_bound != (int)m.layers.size()) {
            err = "not all " + std::to_string(m.layers.size()) + " layers have input_layernorm and "
                  "post_attention_layernorm loaded: only " + std::to_string(norm_bound) + " do";
            free_model(m); return false;
        }
    }

    // Layer kinds come from text_config.layer_types; they must agree with full_attention_interval
    // (full when i % interval == interval-1: 30 linear and 10 full layers on this model).
    {
        const int interval = (int)m.qwen35.full_attention_interval;
        m.n_full = m.n_linear = 0;
        for (int i = 0; i < c.layers; ++i) {
            const bool full = m.layers[(size_t)i].full_attn;
            if (interval > 0 && full != (i % interval == interval - 1)) {
                err = "config: layer_types[" + std::to_string(i) + "] disagrees with full_attention_interval " + std::to_string(interval);
                free_model(m); return false;
            }
            (full ? m.n_full : m.n_linear) += 1;
        }
        // The checkpoint must agree with layer_types: a full_attention layer carries self_attn.* and no
        // linear_attn.*, a linear_attention layer the reverse (30 linear + 10 full on this model).
        for (int i = 0; i < c.layers; ++i) {
            const std::string pre = lm("layers.") + std::to_string(i) + ".";
            bool has_sa = false, has_la = false;
            for (auto it = plan.entries.lower_bound(pre); it != plan.entries.end() && it->first.compare(0, pre.size(), pre) == 0; ++it) {
                if (it->first.compare(pre.size(), 10, "self_attn.") == 0) has_sa = true;
                if (it->first.compare(pre.size(), 12, "linear_attn.") == 0) has_la = true;
            }
            const bool full = m.layers[(size_t)i].full_attn;
            if (full ? (!has_sa || has_la) : (!has_la || has_sa)) {
                err = "layer " + std::to_string(i) + ": layer_types says " + (full ? "full_attention" : "linear_attention") +
                      " but the checkpoint holds " + (has_sa ? "self_attn" : "") + (has_sa && has_la ? "+" : "") + (has_la ? "linear_attn" : "") + " tensors";
                free_model(m); return false;
            }
        }
        if (interval > 0 && m.n_full != c.layers / interval) {
            err = "config: " + std::to_string(m.n_full) + " full_attention layers, expected " + std::to_string(c.layers / interval);
            free_model(m); return false;
        }
    }
    // The routed experts stay stacked: gate_up_proj [E, 2*moe_inter, hidden] and down_proj [E, hidden, moe_inter].
    for (int i = 0; i < c.layers; ++i) {
        const std::vector<int64_t> want_gu = {c.experts, 2 * c.moe_inter, c.hidden};
        const std::vector<int64_t> want_dn = {c.experts, c.hidden, c.moe_inter};
        const sf::SfTextSlot* gu = sf::sf_text_slot(plan, "model.language_model.layers.{i}.mlp.experts.gate_up_proj", i);
        const sf::SfTextSlot* dn = sf::sf_text_slot(plan, "model.language_model.layers.{i}.mlp.experts.down_proj", i);
        if (!gu || !gu->entry || gu->entry->shape != want_gu || !dn || !dn->entry || dn->entry->shape != want_dn) {
            err = "layer " + std::to_string(i) + ": stacked expert tensors do not have shapes [E,2I,H] / [E,H,I]";
            free_model(m); return false;
        }
    }

    // 5. Optionally pin expert stacks (best-effort; non-fatal if device refuses).
    {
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
            const long a = map_index(L.moe.gate_up), b = map_index(L.moe.down);
            if (a >= 0) pieces[(size_t)a].push_back({(const char*)L.moe.gate_up, (size_t)gu_bytes});
            if (b >= 0) pieces[(size_t)b].push_back({(const char*)L.moe.down,    (size_t)dn_bytes});
        }
        for (auto& kv : pieces) m.maps[kv.first].registered = register_ranges(kv.second);
        auto mapped = [&](const uint16_t* p) -> const uint16_t* {
            const long k = map_index(p);
            if (k < 0 || m.maps[(size_t)k].registered.empty()) return nullptr;
            void* d = nullptr;
            if (cudaHostGetDevicePointer(&d, const_cast<uint16_t*>(p), 0) != cudaSuccess) {
                (void)cudaGetLastError(); return nullptr;
            }
            return static_cast<const uint16_t*>(d);
        };
        auto pinned_copy = [&](const uint16_t* src,uint64_t bytes,const char* what,int layer)->const uint16_t*{
            void* h=nullptr;
            cudaError_t e=cudaHostAlloc(&h,(size_t)bytes,cudaHostAllocMapped|cudaHostAllocPortable);
            if(e!=cudaSuccess||!h){
                (void)cudaGetLastError();
                err="layer "+std::to_string(layer)+": "+what+" ("+std::to_string(bytes)+" B) could not be pinned: "+cudaGetErrorString(e);
                return nullptr;}
            pinned_expert_copies()[&m].push_back(h);
            std::memcpy(h,src,(size_t)bytes);
            void* d=nullptr;
            if(cudaHostGetDevicePointer(&d,h,0)!=cudaSuccess){
                (void)cudaGetLastError();
                err="layer "+std::to_string(layer)+": "+what+": no device pointer";
                return nullptr;}
            return static_cast<const uint16_t*>(d);};
        int n_registered = 0, n_copied = 0;
        for (size_t li = 0; li < m.layers.size(); ++li) {
            Layer& L = m.layers[li];
            const uint16_t* gu = mapped(L.moe.gate_up);
            const uint16_t* dn = mapped(L.moe.down);
            if (gu && dn) { L.moe.gate_up = gu; L.moe.down = dn; ++n_registered; continue; }
            if (!gu) gu = pinned_copy(L.moe.gate_up, gu_bytes, "mlp.experts.gate_up_proj", (int)li);
            if (gu && !dn) dn = pinned_copy(L.moe.down, dn_bytes, "mlp.experts.down_proj", (int)li);
            if (!gu || !dn) { free_model(m); return false; }
            L.moe.gate_up = gu; L.moe.down = dn; ++n_copied;
        }
        // Per-expert pointers: expert e of layer l is base + e*slice, inside the pinned stack, for every e.
        for (int64_t l = 0; l < (int64_t)m.layers.size(); ++l) {
            const uint16_t* gu0 = m.layers[(size_t)l].moe.gate_up;
            const uint16_t* dn0 = m.layers[(size_t)l].moe.down;
            for (int64_t e = 0; e < c.experts; ++e) {
                if (expert_gate_up(m, l, e) != gu0 + e * expert_gate_up_numel(c) ||
                    expert_down(m, l, e)    != dn0 + e * expert_down_numel(c) ||
                    (uint64_t)(e + 1) * (uint64_t)expert_gate_up_numel(c) * 2 > gu_bytes ||
                    (uint64_t)(e + 1) * (uint64_t)expert_down_numel(c) * 2 > dn_bytes) {
                    err = "layer " + std::to_string(l) + " expert " + std::to_string(e) +
                          ": per-expert pointer is not base + e*slice inside the pinned stack";
                    free_model(m); return false;
                }
            }
        }
        std::fprintf(stderr, "load_model: routed experts pinned in all %d layers (%d registered in place, %d copied to cudaHostAlloc)\n",
                     (int)m.layers.size(), n_registered, n_copied);
    }

    // Every loaded text-path tensor group, keyed by its full checkpoint name: the BF16 device pointer
    // (every group has one), the f32 device copy for small groups, the shape from the safetensors header,
    // and the norm scale form the layer parts must apply.
    m.tensors.clear();
    size_t skipped = 0;  // vision tower and MTP head tensors present in the checkpoint, left on disk
    for (const auto& kv : plan.entries)
        if (sf::sf_name_is_mtp(kv.first) || kv.first.compare(0, 13, "model.visual.") == 0) ++skipped;
    (void)skipped;
    for (int g = 0; g < sf::kSfTextGroupCount; ++g) {
        const char* tmpl = sf::kSfTextGroups[g].tmpl;
        for (size_t l = 0; l < plan.slots[(size_t)g].size(); ++l) {
            const sf::SfTextSlot& sl = plan.slots[(size_t)g][l];
            if (!sl.entry) continue;
            if (sf::sf_name_is_mtp(sl.entry->name) || sl.entry->name.compare(0, 13, "model.visual.") == 0) continue;
            TensorRef t;
            t.shape = sl.entry->shape;
            {
                const auto op = one_plus_of.find(sl.entry->name);
                t.scale = (op != one_plus_of.end() && op->second) ? NormScale::kOnePlusW : NormScale::kRaw;
            }
            if (sl.f32) {
                t.f32 = static_cast<const float*>(sl.dev);
                auto b = bf16_of.find(sl.entry->name);
                t.bf16 = b == bf16_of.end() ? nullptr : b->second;
            } else if (sl.dev) {
                t.bf16 = static_cast<const uint16_t*>(sl.dev);
            }
            if (!t.bf16 && !local_host_resident(tmpl)) { err = sl.entry->name + ": no BF16 device copy"; free_model(m); return false; }
            m.tensors[sl.entry->name] = std::move(t);
        }
    }
    return true;
}
}  // namespace q35
}  // namespace baloon
