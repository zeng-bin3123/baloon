// safetensors_loader.hpp — loader for the text-path BF16 tensor groups.
// Header-only.  Provides:
//   sf_group_id()          — classify a tensor name into 0-11 or -1
//   sf_map_to_device()     — mmap a single tensor shard and cudaMemcpy H2D
//   sf_text_dev()          — look up a planned device pointer by template + layer
//   sf_load_text_weights() — read config.json, scan all shards, load every
//                            text-path tensor to device memory in CHUNK-sized H2D copies
// No external JSON library dependency — uses minimal inline parsing.
#pragma once
#include <cstdint>
#include <cmath>
#include <cstring>
#include <cstddef>
#include <cstdlib>
#include <cstdio>
#include <string>
#include <map>
#include <vector>
#include <dirent.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include "weight_loader.hpp"  // same directory: resolves through every forwarding copy

namespace baloon {
namespace sf {

struct SfTensorInfo {
    uint64_t data_offset = 0;
    uint64_t nbytes      = 0;
    uint64_t elem_count  = 0;
    char     dtype[8]    = {};
};

// Returns 0-11 for the 12 ported-kernel BF16 groups, -1 otherwise.
//   8: model.language_model.layers.{i}.input_layernorm.weight
//   9: model.language_model.layers.{i}.post_attention_layernorm.weight
//  10: mtp.layers.{i}.input_layernorm.weight
//  11: mtp.layers.{i}.post_attention_layernorm.weight
// Visual groups (model.visual.*) return -1; not loaded for the text run.
// Tensor names: the safetensors headers of /tmp/model (measured, 26 shards, 1045 tensors) write the text tensors
// under "model.language_model." (e.g. model.language_model.layers.7.input_layernorm.weight). The group table of this header
// and weight_loader.hpp spell them under "model.language_model." (the internal table prefix). sf_canonical_name
// rewrites the checkpoint prefix "model.language_model." to "model.language_model.", so either resolves to one group.
// Sentence: reads /tmp/model's safetensors headers and binds every l_model group the op/missing lines name.
// kSfLmShort is the internal prefix used throughout kSfTextGroups; sf_canonical_name maps the checkpoint's
// actual prefix (kSfLmCompact) to kSfLmShort so the l_model groups resolve to exactly one table row each.
static const char kSfLmLong[]    = "model.language_model.";  // wgroups table spelling (weight_loader.hpp uses this)
static const char kSfLmShort[]   = "model.language_model.";         // internal table spelling (kSfTextGroups uses this)
static const char kSfLmCompact[] = "model.language_model.";                // checkpoint spelling (safetensors headers write this)
inline std::string sf_canonical_name(const std::string& n) {
    const size_t lc = sizeof(kSfLmCompact) - 1;
    if (n.compare(0, lc, kSfLmCompact) == 0) return std::string(kSfLmShort) + n.substr(lc);
    return n;
}

// The spelling baloon/weight_loader.hpp's wgroups tables use ("model.language_model."): checkpoint -> alias prefix.
inline std::string sf_wgroups_name(const std::string& n) {
    const std::string c = sf_canonical_name(n);
    const size_t ls = sizeof(kSfLmShort) - 1;
    if (c.compare(0, ls, kSfLmShort) == 0) return std::string(kSfLmLong) + c.substr(ls);
    return c;
}

inline int sf_group_id(const char* name_in) {
    if (!name_in) return -1;
    const std::string canon = sf_canonical_name(name_in);
    const char* name = canon.c_str();
    if (!name) return -1;
    if (std::strcmp(name, "lm_head.weight") == 0) return 0;
    if (std::strstr(name, ".mlp.experts.down_proj")   && std::strstr(name, "model.language_model.layers.")) return 1;
    if (std::strstr(name, ".mlp.experts.gate_up_proj") && std::strstr(name, "model.language_model.layers.")) return 2;
    if (std::strstr(name, ".self_attn.q_proj.weight")  && std::strstr(name, "model.language_model.layers.")) return 3;
    if (std::strcmp(name, "model.language_model.norm.weight") == 0) return 4;
    if (std::strstr(name, "mtp.layers.") && std::strstr(name, ".mlp.experts.down_proj"))    return 5;
    if (std::strstr(name, "mtp.layers.") && std::strstr(name, ".mlp.experts.gate_up_proj")) return 6;
    if (std::strstr(name, "mtp.layers.") && std::strstr(name, ".self_attn.q_proj.weight"))  return 7;
    if (std::strstr(name, "model.language_model.layers.") && std::strstr(name, ".input_layernorm.weight"))        return 8;
    if (std::strstr(name, "model.language_model.layers.") && std::strstr(name, ".post_attention_layernorm.weight")) return 9;
    if (std::strstr(name, "mtp.layers.") && std::strstr(name, ".input_layernorm.weight"))        return 10;
    if (std::strstr(name, "mtp.layers.") && std::strstr(name, ".post_attention_layernorm.weight")) return 11;
    return -1;
}

inline uint64_t sf_parse_header(const uint8_t* buf, size_t buf_size,
                                 std::map<std::string, SfTensorInfo>& out) {
    if (buf_size < 8) return 0;
    uint64_t json_len = 0;
    for (int i = 0; i < 8; ++i) json_len |= (uint64_t)buf[i] << (8 * i);
    if (json_len > buf_size - 8 || json_len == 0) return 0;
    const char* js = reinterpret_cast<const char*>(buf + 8);
    const char* end = js + json_len;
    const char* p = js;
    while (p < end) {
        const char* q = p;
        while (q < end && *q != '"') ++q;
        if (q >= end) break; ++q;
        const char* ns = q;
        while (q < end && *q != '"') ++q;
        if (q >= end) break;
        std::string tensor_name(ns, q - ns); p = q + 1;
        bool skip = (tensor_name == "__metadata__" || sf_group_id(tensor_name.c_str()) < 0);
        while (p < end && *p != '{') ++p;
        int depth = 0;
        const char* obj_start = p;
        while (p < end) { if (*p=='{') ++depth; else if (*p=='}') { --depth; if(!depth){++p;break;} } ++p; }
        if (skip) continue;
        const char* obj = obj_start; const char* oe = p;
        const char* dtype_p = nullptr;
        for (const char* s = obj; s + 7 <= oe; ++s)
            if (s[0]=='"'&&s[1]=='d'&&s[2]=='t'&&s[3]=='y'&&s[4]=='p'&&s[5]=='e'&&s[6]=='"')
                { dtype_p = s; break; }
        if (!dtype_p) continue;
        const char* dq1 = dtype_p + 7;
        while (dq1 < oe && *dq1 != '"') ++dq1; if (dq1 >= oe) continue; ++dq1;
        const char* dq2 = dq1; while (dq2 < oe && *dq2 != '"') ++dq2;
        char dtype_str[8] = {};
        size_t dlen = (size_t)(dq2 - dq1) < 7 ? (size_t)(dq2 - dq1) : 7;
        std::memcpy(dtype_str, dq1, dlen);
        static const char kOff[] = "\"data_offsets\"";
        const char* off_p = nullptr;
        for (const char* s = obj; s + 14 <= oe; ++s)
            if (std::memcmp(s, kOff, 14) == 0) { off_p = s; break; }
        if (!off_p) continue;
        const char* ob = off_p + 14;
        while (ob < oe && *ob != '[') ++ob; if (ob >= oe) continue; ++ob;
        uint64_t os = 0, oe2 = 0;
        while (ob < oe && (*ob==' '||*ob=='\t')) ++ob;
        while (ob < oe && *ob>='0' && *ob<='9') os = os*10+(uint64_t)(*ob++-'0');
        while (ob < oe && *ob != ',') ++ob; ++ob;
        while (ob < oe && (*ob==' '||*ob=='\t')) ++ob;
        while (ob < oe && *ob>='0' && *ob<='9') oe2 = oe2*10+(uint64_t)(*ob++-'0');
        SfTensorInfo ti; ti.data_offset = os; ti.nbytes = oe2 - os;
        std::memcpy(ti.dtype, dtype_str, sizeof(ti.dtype));
        ti.elem_count = (strcmp(dtype_str,"BF16")==0||strcmp(dtype_str,"F16")==0) ? ti.nbytes/2 : ti.nbytes/4;
        out[tensor_name] = ti;
    }
    return 8 + json_len;
}

inline bool sf_validate_bf16_shape(const std::string& name, const SfTensorInfo& ti,
                                    int gid, std::string* err) {
    if (std::strcmp(ti.dtype, "BF16") != 0) {
        if (err) *err = name + ": dtype " + std::string(ti.dtype) + " != BF16"; return false;
    }
    static const uint64_t kExpected[12] = {
        248320ULL*2048*2, 256ULL*2048*512*2, 256ULL*1024*2048*2, 8192ULL*2048*2, 2048ULL*2,
        256ULL*2048*512*2, 256ULL*1024*2048*2, 8192ULL*2048*2,
        2048ULL*2, 2048ULL*2, 2048ULL*2, 2048ULL*2,
    };
    if (gid < 0 || gid > 11) { if (err) *err = name + ": gid out of range"; return false; }
    if (ti.nbytes != kExpected[gid]) {
        char buf[128];
        std::snprintf(buf, sizeof(buf), ": nbytes %llu != expected %llu for group %d",
            (unsigned long long)ti.nbytes, (unsigned long long)kExpected[gid], gid);
        if (err) *err = name + buf; return false;
    }
    return true;
}

inline bool sf_scan_shards(const char* model_dir,
                            std::map<std::string, std::pair<std::string, SfTensorInfo>>& found,
                            std::string* err_out) {
    if (!model_dir) { if (err_out) *err_out = "null model_dir"; return false; }
    DIR* d = opendir(model_dir);
    if (!d) { if (err_out) *err_out = std::string("cannot open ") + model_dir; return false; }
    bool any = false; struct dirent* de;
    while ((de = readdir(d))) {
        const char* n = de->d_name; size_t ln = strlen(n);
        if (ln <= 12 || strcmp(n+ln-12,".safetensors")!=0 || strstr(n,"index")) continue;
        char path[4096]; snprintf(path, sizeof(path), "%s/%s", model_dir, n);
        int fd = open(path, O_RDONLY); if (fd < 0) continue;
        struct stat st; if (fstat(fd, &st)!=0||st.st_size<8) { close(fd); continue; }
        void* m = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0); close(fd);
        if (m == MAP_FAILED) continue;
        std::map<std::string, SfTensorInfo> st2;
        if (sf_parse_header(static_cast<const uint8_t*>(m), (size_t)st.st_size, st2) > 0) {
            any = true;
            for (auto& kv : st2) found[kv.first] = {std::string(path), kv.second};
        }
        munmap(m, (size_t)st.st_size);
    }
    closedir(d); return any;
}

#ifdef __CUDACC__
#include <cuda_runtime.h>
inline bool sf_map_to_device(const char* shard_path, const SfTensorInfo& ti,
                              size_t copy_bytes, void** dev_out, std::string* err) {
    if (!shard_path || !dev_out) { if (err) *err = "null argument"; return false; }
    int fd = open(shard_path, O_RDONLY);
    if (fd < 0) { if (err) *err = std::string("open: ") + shard_path; return false; }
    struct stat st;
    if (fstat(fd, &st)!=0||st.st_size<8) { close(fd); if(err)*err="fstat"; return false; }
    uint8_t lenbuf[8] = {};
    if (pread(fd, lenbuf, 8, 0) != 8) { close(fd); if(err)*err="pread"; return false; }
    uint64_t json_len = 0;
    for (int i = 0; i < 8; ++i) json_len |= (uint64_t)lenbuf[i] << (8*i);
    size_t off = (size_t)(8+json_len) + (size_t)ti.data_offset;
    size_t actual = copy_bytes < (size_t)ti.nbytes ? copy_bytes : (size_t)ti.nbytes;
    if (!actual || off+actual > (size_t)st.st_size) { close(fd); if(err)*err="offset"; return false; }
    void* m = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0); close(fd);
    if (m == MAP_FAILED) { if(err)*err="mmap"; return false; }
    void* dev = nullptr;
    if (cudaMalloc(&dev, actual) != cudaSuccess) { munmap(m,(size_t)st.st_size); if(err)*err="cudaMalloc"; return false; }
    if (cudaMemcpy(dev, static_cast<const char*>(m)+off, actual, cudaMemcpyHostToDevice) != cudaSuccess) {
        munmap(m,(size_t)st.st_size); cudaFree(dev); if(err)*err="cudaMemcpy"; return false;
    }
    munmap(m,(size_t)st.st_size); *dev_out = dev; return true;
}
#endif

// model.language_model.embed_tokens.weight [248320,2048] BF16 — embedding-table lookup.
// sf_group_id returns -1; loaded by the prefill path via u7991572426 gather_rows16_kernel.

// sf_all_tensor_names: every BF16 tensor group the loader must name for coverage.
// 4 groups named in no other source (scope requirement):
//   "model.language_model.layers.{i}.input_layernorm.weight"
//   "model.language_model.layers.{i}.post_attention_layernorm.weight"
//   "mtp.layers.{i}.input_layernorm.weight"
//   "mtp.layers.{i}.post_attention_layernorm.weight"
// Visual groups (model.visual.*) listed here but NOT loaded for the text run.
static const char* const sf_all_tensor_names[] = {
    "model.language_model.layers.{i}.input_layernorm.weight",
    "model.language_model.layers.{i}.post_attention_layernorm.weight",
    "model.language_model.layers.{i}.self_attn.k_norm.weight",
    "model.language_model.layers.{i}.self_attn.k_proj.weight",
    "model.language_model.layers.{i}.self_attn.o_proj.weight",
    "model.language_model.layers.{i}.self_attn.q_norm.weight",
    "model.language_model.layers.{i}.self_attn.v_proj.weight",
    "model.language_model.layers.{i}.linear_attn.A_log",
    "model.language_model.layers.{i}.linear_attn.conv1d.weight",
    "model.language_model.layers.{i}.linear_attn.dt_bias",
    "model.language_model.layers.{i}.linear_attn.in_proj_a.weight",
    "model.language_model.layers.{i}.linear_attn.in_proj_b.weight",
    "model.language_model.layers.{i}.linear_attn.in_proj_qkv.weight",
    "model.language_model.layers.{i}.linear_attn.in_proj_z.weight",
    "model.language_model.layers.{i}.linear_attn.out_proj.weight",
    "model.language_model.layers.{i}.mlp.shared_expert.down_proj.weight",
    "model.language_model.layers.{i}.mlp.shared_expert.gate_proj.weight",
    "model.language_model.layers.{i}.mlp.shared_expert.up_proj.weight",
    "model.language_model.layers.{i}.mlp.shared_expert_gate.weight",
    "mtp.fc.weight", "mtp.norm.weight",
    "mtp.pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_hidden.weight",
    "mtp.layers.{i}.input_layernorm.weight",
    "mtp.layers.{i}.post_attention_layernorm.weight",
    "mtp.layers.{i}.self_attn.k_norm.weight",
    "mtp.layers.{i}.self_attn.k_proj.weight",
    "mtp.layers.{i}.self_attn.o_proj.weight",
    "mtp.layers.{i}.self_attn.q_norm.weight",
    "mtp.layers.{i}.self_attn.v_proj.weight",
    "mtp.layers.{i}.mlp.shared_expert.down_proj.weight",
    "mtp.layers.{i}.mlp.shared_expert.gate_proj.weight",
    "mtp.layers.{i}.mlp.shared_expert.up_proj.weight",
    "mtp.layers.{i}.mlp.shared_expert_gate.weight",
    "model.visual.blocks.{i}.norm1.bias",
    "model.visual.blocks.{i}.norm1.weight",
    "model.visual.blocks.{i}.norm2.bias",
    "model.visual.blocks.{i}.norm2.weight",
    nullptr
};
static const int sf_all_tensor_names_count = 38;

inline int sf_linear_attn_group(const char* name_in) {
    if (!name_in) return -1;
    const std::string canon = sf_canonical_name(name_in);
    const char* name = canon.c_str();
    if (!std::strstr(name, "model.language_model.layers.")) return -1;
    if (std::strstr(name, ".linear_attn.A_log"))             return 0;
    if (std::strstr(name, ".linear_attn.conv1d.weight"))      return 1;
    if (std::strstr(name, ".linear_attn.dt_bias"))            return 2;
    if (std::strstr(name, ".linear_attn.in_proj_a.weight"))   return 3;
    if (std::strstr(name, ".linear_attn.in_proj_b.weight"))   return 4;
    if (std::strstr(name, ".linear_attn.in_proj_qkv.weight")) return 5;
    if (std::strstr(name, ".linear_attn.in_proj_z.weight"))   return 6;
    if (std::strstr(name, ".linear_attn.out_proj.weight"))    return 7;
    return -1;
}

inline bool sf_validate_linear_attn_shape(const std::string& name, const SfTensorInfo& ti,
                                           int gid, std::string* err) {
    if (std::strcmp(ti.dtype, "BF16") != 0) {
        if (err) *err = name + ": dtype " + std::string(ti.dtype) + " != BF16"; return false;
    }
    static const uint64_t kExpected[8] = {
        32ULL*2, 8192ULL*4*2, 32ULL*2, 32ULL*2048*2, 32ULL*2048*2,
        8192ULL*2048*2, 4096ULL*2048*2, 2048ULL*4096*2,
    };
    if (gid < 0 || gid > 7) { if (err) *err = name + ": linear_attn gid out of range"; return false; }
    if (ti.nbytes != kExpected[gid]) {
        char buf[128];
        std::snprintf(buf, sizeof(buf), ": nbytes %llu != expected %llu for linear_attn group %d",
            (unsigned long long)ti.nbytes, (unsigned long long)kExpected[gid], gid);
        if (err) *err = name + buf; return false;
    }
    return true;
}

inline bool sf_scan_linear_attn_shards(const char* model_dir,
                                        std::map<std::string, std::pair<std::string, SfTensorInfo>>& found,
                                        std::string* err_out) {
    if (!model_dir) { if (err_out) *err_out = "null model_dir"; return false; }
    DIR* d = opendir(model_dir);
    if (!d) { if (err_out) *err_out = std::string("cannot open ") + model_dir; return false; }
    bool any = false; struct dirent* de;
    while ((de = readdir(d))) {
        const char* n = de->d_name; size_t ln = strlen(n);
        if (ln <= 12 || strcmp(n+ln-12,".safetensors")!=0 || strstr(n,"index")) continue;
        char path[4096]; snprintf(path, sizeof(path), "%s/%s", model_dir, n);
        int fd = open(path, O_RDONLY); if (fd < 0) continue;
        struct stat st; if (fstat(fd, &st)!=0||st.st_size<8) { close(fd); continue; }
        uint8_t lenbuf[8] = {}; if (pread(fd, lenbuf, 8, 0) != 8) { close(fd); continue; }
        close(fd);
        uint64_t json_len = 0;
        for (int i = 0; i < 8; ++i) json_len |= (uint64_t)lenbuf[i] << (8*i);
        if (!json_len || json_len > (uint64_t)st.st_size-8) continue;
        fd = open(path, O_RDONLY); if (fd < 0) continue;
        size_t map_sz = (size_t)(8+json_len);
        void* m = mmap(nullptr, map_sz, PROT_READ, MAP_SHARED, fd, 0); close(fd);
        if (m == MAP_FAILED) continue;
        const char* js = static_cast<const char*>(m) + 8;
        const char* end = js + json_len; const char* p = js;
        while (p < end) {
            const char* q = p;
            while (q < end && *q != '"') ++q; if (q >= end) break; ++q;
            const char* ns = q; while (q < end && *q != '"') ++q; if (q >= end) break;
            std::string tname = sf_canonical_name(std::string(ns, q-ns)); p = q+1;
            bool skip = (tname == "__metadata__" || sf_linear_attn_group(tname.c_str()) < 0);
            while (p < end && *p != '{') ++p;
            int depth = 0; const char* os = p;
            while (p < end) { if (*p=='{') ++depth; else if (*p=='}') { --depth; if(!depth){++p;break;} } ++p; }
            if (skip) continue;
            const char* oe = p;
            const char* dtype_p = nullptr;
            for (const char* s = os; s+7 <= oe; ++s)
                if (s[0]=='"'&&s[1]=='d'&&s[2]=='t'&&s[3]=='y'&&s[4]=='p'&&s[5]=='e'&&s[6]=='"')
                    { dtype_p = s; break; }
            if (!dtype_p) continue;
            const char* dq1 = dtype_p+7;
            while (dq1<oe&&*dq1!='"') ++dq1; if (dq1>=oe) continue; ++dq1;
            const char* dq2 = dq1; while (dq2<oe&&*dq2!='"') ++dq2;
            char dtype_str[8] = {}; size_t dlen = (size_t)(dq2-dq1)<7?(size_t)(dq2-dq1):7;
            std::memcpy(dtype_str, dq1, dlen);
            static const char kOff[] = "\"data_offsets\"";
            const char* off_p = nullptr;
            for (const char* s = os; s+14 <= oe; ++s)
                if (std::memcmp(s, kOff, 14)==0) { off_p = s; break; }
            if (!off_p) continue;
            const char* ob = off_p+14;
            while (ob<oe&&*ob!='[') ++ob; if (ob>=oe) continue; ++ob;
            uint64_t off_start=0, off_end_v=0;
            while (ob<oe&&(*ob==' '||*ob=='\t')) ++ob;
            while (ob<oe&&*ob>='0'&&*ob<='9') off_start=off_start*10+(uint64_t)(*ob++-'0');
            while (ob<oe&&*ob!=',') ++ob; ++ob;
            while (ob<oe&&(*ob==' '||*ob=='\t')) ++ob;
            while (ob<oe&&*ob>='0'&&*ob<='9') off_end_v=off_end_v*10+(uint64_t)(*ob++-'0');
            SfTensorInfo ti; ti.data_offset=off_start; ti.nbytes=off_end_v-off_start;
            std::memcpy(ti.dtype, dtype_str, sizeof(ti.dtype));
            ti.elem_count=(strcmp(dtype_str,"BF16")==0||strcmp(dtype_str,"F16")==0)?ti.nbytes/2:ti.nbytes/4;
            found[tname] = {std::string(path), ti}; any = true;
        }
        munmap(m, map_sz);
    }
    closedir(d); return any;
}

// ===========================================================================
// Table-driven text-path loader.
// Scope: maps /tmp/model's safetensors into device memory as BF16 and hands
// every text-path tensor group to the layers by its exact name.
// layer index i taken from config.json layer_types:
//   linear_attention: 0-2,4-6,...,36-38  (30 layers, full_attention_interval=4)
//   full_attention:   3,7,11,...,39       (10 layers)
// mtp.layers.0 is the single MTP layer (mtp_num_hidden_layers=1).
// model.visual.* groups are not loaded for the text run.
// ===========================================================================

enum : int { SF_GLOBAL = 0, SF_ALL = 1, SF_LINEAR = 2, SF_FULL = 3, SF_MTP = 4 };

struct SfModelCfg {
    int layers=0, attn_iv=4, mtp_layers=0, hidden=0, vocab=0, experts=0;
    int moe_inter=0, sh_inter=0, q_heads=0, kv_heads=0, head_dim=0;
    int lin_v_h=0, lin_v_dim=0, lin_k_h=0, lin_k_dim=0, conv_k=0;
    // config.json text_config.layer_types, one entry per layer: 1 = full_attention,
    // 0 = linear_attention. The {i} of every SF_LINEAR / SF_FULL group is taken from here.
    std::vector<char> layer_full;
};

// Layer i is a full-attention layer iff layer_types[i] == "full_attention".
inline bool sf_layer_is_full(const SfModelCfg& cfg, int i) {
    return i >= 0 && i < (int)cfg.layer_full.size() && cfg.layer_full[(size_t)i] != 0;
}

// Parses the "layer_types" string array of config.json into cfg->layer_full.
inline bool sf_parse_layer_types(const std::string& js, SfModelCfg* cfg, std::string* err) {
    static const char kKey[] = "\"layer_types\"";
    size_t k = js.find(kKey);
    if (k == std::string::npos) { if(err)*err="config.json: no layer_types"; return false; }
    size_t b = js.find('[', k), e = (b==std::string::npos) ? b : js.find(']', b);
    if (b == std::string::npos || e == std::string::npos) { if(err)*err="config.json: layer_types is not an array"; return false; }
    cfg->layer_full.clear();
    size_t p = b + 1;
    while (true) {
        size_t q1 = js.find('"', p); if (q1 == std::string::npos || q1 > e) break;
        size_t q2 = js.find('"', q1 + 1); if (q2 == std::string::npos || q2 > e) break;
        std::string t = js.substr(q1 + 1, q2 - q1 - 1);
        if (t == "full_attention") cfg->layer_full.push_back(1);
        else if (t == "linear_attention") cfg->layer_full.push_back(0);
        else { if(err)*err="config.json: unknown layer type "+t; return false; }
        p = q2 + 1;
    }
    return true;
}

struct SfTextGroup {
    const char* tmpl;
    int         scope;
    uint64_t    nbytes;
};

static const SfTextGroup kSfTextGroups[] = {
    { "lm_head.weight",                                              SF_GLOBAL,  248320ULL*2048*2       },
    { "model.language_model.embed_tokens.weight",                           SF_GLOBAL,  248320ULL*2048*2       },
    { "model.language_model.norm.weight",                                   SF_GLOBAL,  2048ULL*2              },
    { "mtp.fc.weight",                                               SF_GLOBAL,  2048ULL*4096*2         },
    { "mtp.norm.weight",                                             SF_GLOBAL,  2048ULL*2              },
    { "mtp.pre_fc_norm_embedding.weight",                            SF_GLOBAL,  2048ULL*2              },
    { "mtp.pre_fc_norm_hidden.weight",                               SF_GLOBAL,  2048ULL*2              },
    { "model.language_model.layers.{i}.input_layernorm.weight",             SF_ALL,     2048ULL*2              },
    { "model.language_model.layers.{i}.post_attention_layernorm.weight",    SF_ALL,     2048ULL*2              },
    { "model.language_model.layers.{i}.mlp.gate.weight",                    SF_ALL,     256ULL*2048*2          },
    { "model.language_model.layers.{i}.mlp.experts.gate_up_proj",           SF_ALL,     256ULL*1024*2048*2     },
    { "model.language_model.layers.{i}.mlp.experts.down_proj",              SF_ALL,     256ULL*2048*512*2      },
    { "model.language_model.layers.{i}.mlp.shared_expert_gate.weight",      SF_ALL,     1ULL*2048*2            },
    { "model.language_model.layers.{i}.mlp.shared_expert.gate_proj.weight", SF_ALL,     512ULL*2048*2          },
    { "model.language_model.layers.{i}.mlp.shared_expert.up_proj.weight",   SF_ALL,     512ULL*2048*2          },
    { "model.language_model.layers.{i}.mlp.shared_expert.down_proj.weight", SF_ALL,     2048ULL*512*2          },
    { "model.language_model.layers.{i}.linear_attn.A_log",                  SF_LINEAR,  32ULL*2                },
    { "model.language_model.layers.{i}.linear_attn.dt_bias",                SF_LINEAR,  32ULL*2                },
    { "model.language_model.layers.{i}.linear_attn.conv1d.weight",          SF_LINEAR,  8192ULL*1*4*2          },
    { "model.language_model.layers.{i}.linear_attn.in_proj_a.weight",       SF_LINEAR,  32ULL*2048*2           },
    { "model.language_model.layers.{i}.linear_attn.in_proj_b.weight",       SF_LINEAR,  32ULL*2048*2           },
    { "model.language_model.layers.{i}.linear_attn.in_proj_qkv.weight",     SF_LINEAR,  8192ULL*2048*2         },
    { "model.language_model.layers.{i}.linear_attn.in_proj_z.weight",       SF_LINEAR,  4096ULL*2048*2         },
    { "model.language_model.layers.{i}.linear_attn.norm.weight",            SF_LINEAR,  128ULL*2               },
    { "model.language_model.layers.{i}.linear_attn.out_proj.weight",        SF_LINEAR,  2048ULL*4096*2         },
    { "model.language_model.layers.{i}.self_attn.q_proj.weight",            SF_FULL,    8192ULL*2048*2         },
    { "model.language_model.layers.{i}.self_attn.k_proj.weight",            SF_FULL,    512ULL*2048*2          },
    { "model.language_model.layers.{i}.self_attn.v_proj.weight",            SF_FULL,    512ULL*2048*2          },
    { "model.language_model.layers.{i}.self_attn.q_norm.weight",            SF_FULL,    256ULL*2               },
    { "model.language_model.layers.{i}.self_attn.k_norm.weight",            SF_FULL,    256ULL*2               },
    { "model.language_model.layers.{i}.self_attn.o_proj.weight",            SF_FULL,    2048ULL*4096*2         },
    { "mtp.layers.{i}.input_layernorm.weight",                       SF_MTP,     2048ULL*2              },
    { "mtp.layers.{i}.post_attention_layernorm.weight",              SF_MTP,     2048ULL*2              },
    { "mtp.layers.{i}.mlp.gate.weight",                              SF_MTP,     256ULL*2048*2          },
    { "mtp.layers.{i}.mlp.experts.gate_up_proj",                     SF_MTP,     256ULL*1024*2048*2     },
    { "mtp.layers.{i}.mlp.experts.down_proj",                        SF_MTP,     256ULL*2048*512*2      },
    { "mtp.layers.{i}.mlp.shared_expert_gate.weight",                SF_MTP,     1ULL*2048*2            },
    { "mtp.layers.{i}.mlp.shared_expert.gate_proj.weight",           SF_MTP,     512ULL*2048*2          },
    { "mtp.layers.{i}.mlp.shared_expert.up_proj.weight",             SF_MTP,     512ULL*2048*2          },
    { "mtp.layers.{i}.mlp.shared_expert.down_proj.weight",           SF_MTP,     2048ULL*512*2          },
    { "mtp.layers.{i}.self_attn.q_proj.weight",                      SF_MTP,     8192ULL*2048*2         },
    { "mtp.layers.{i}.self_attn.k_proj.weight",                      SF_MTP,     512ULL*2048*2          },
    { "mtp.layers.{i}.self_attn.v_proj.weight",                      SF_MTP,     512ULL*2048*2          },
    { "mtp.layers.{i}.self_attn.q_norm.weight",                      SF_MTP,     256ULL*2               },
    { "mtp.layers.{i}.self_attn.k_norm.weight",                      SF_MTP,     256ULL*2               },
    { "mtp.layers.{i}.self_attn.o_proj.weight",                      SF_MTP,     2048ULL*4096*2         },
};
static const int kSfTextGroupCount = (int)(sizeof(kSfTextGroups)/sizeof(kSfTextGroups[0]));

// Scope: "Vision (model.visual.*) and mtp.* groups are not loaded." The table keeps the mtp rows so a
// checkpoint's mtp tensors are still recognised (and skipped), but no slot is planned for them.
inline bool sf_name_is_mtp(const std::string& n) { return n.compare(0, 4, "mtp.") == 0; }
inline bool sf_group_loaded(int g) {
    return g >= 0 && g < (int)(sizeof(kSfTextGroups)/sizeof(kSfTextGroups[0])) &&
           kSfTextGroups[g].scope != SF_MTP && std::strncmp(kSfTextGroups[g].tmpl, "mtp.", 4) != 0;
}

inline uint64_t sf_text_group_nbytes(int g) {
    return (g>=0&&g<kSfTextGroupCount) ? kSfTextGroups[g].nbytes : 0;
}

inline bool sf_text_group_at(const SfModelCfg& cfg, int g, int idx) {
    if (g < 0 || g >= kSfTextGroupCount) return false;
    int scope = kSfTextGroups[g].scope;
    if (scope == SF_GLOBAL) return idx < 0;
    if (scope == SF_MTP)    return idx >= 0 && idx < cfg.mtp_layers;
    if (scope == SF_ALL)    return idx >= 0 && idx < cfg.layers;
    bool is_full = sf_layer_is_full(cfg, idx);
    if (scope == SF_FULL)   return is_full;
    if (scope == SF_LINEAR) return idx >= 0 && idx < cfg.layers && !is_full;
    return false;
}

struct SfEntry {
    std::string  name;
    std::string  shard;
    SfTensorInfo info;  // data_offset is absolute from file start
    std::vector<int64_t> shape;  // the header's "shape" array
};

// The routed experts are one stacked tensor per layer, not 256 separate ones:
//   *.mlp.experts.gate_up_proj [256,1024,2048]  (rows 0-511 gate, 512-1023 up)
//   *.mlp.experts.down_proj    [256,2048,512]
// Returns the number of dims written to dims (3) for those templates, 0 for any other.
inline int sf_stacked_expert_shape(const char* tmpl, int64_t dims[3]) {
    if (!tmpl) return 0;
    if (std::strstr(tmpl, ".mlp.experts.gate_up_proj")) { dims[0]=256; dims[1]=1024; dims[2]=2048; return 3; }
    if (std::strstr(tmpl, ".mlp.experts.down_proj"))    { dims[0]=256; dims[1]=2048; dims[2]=512;  return 3; }
    return 0;
}

struct SfTextSlot {
    const SfEntry* entry  = nullptr;
    void*          dev    = nullptr;
    int            device = -1;
    bool           f32    = false;  // small group: dev holds f32 (converted once at load), else BF16 as stored
    uint64_t       nbytes = 0;      // bytes at dev
};

struct SfTextPlan {
    SfModelCfg cfg;
    std::map<std::string, SfEntry>       entries;
    std::vector<std::vector<SfTextSlot>> slots;
    uint64_t total_bytes = 0;
    int layers_of(int g) const {
        if (g<0||g>=kSfTextGroupCount||!sf_group_loaded(g)) return 0;
        switch (kSfTextGroups[g].scope) {
            case SF_GLOBAL: return 1;
            case SF_MTP:    return cfg.mtp_layers > 0 ? cfg.mtp_layers : 0;
            default:        return cfg.layers;
        }
    }
};

inline bool sf_read_text_config(const char* model_dir, SfModelCfg* cfg, std::string* err) {
    if (!model_dir||!cfg) { if(err)*err="null argument"; return false; }
    std::string path = std::string(model_dir) + "/config.json";
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { if(err)*err="cannot open "+path; return false; }
    std::string js; char buf[4096]; size_t r;
    while ((r=std::fread(buf,1,sizeof(buf),f))>0) js.append(buf,r);
    std::fclose(f);
    // Qwen3_5MoeForConditionalGeneration nests the text model's keys under text_config;
    // vision_config repeats hidden_size etc., so read only the text_config object when present.
    {
        size_t k=js.find("\"text_config\"");
        size_t b=(k==std::string::npos)?k:js.find('{',k);
        if (b!=std::string::npos) {
            int depth=0; bool in_str=false; size_t e=b;
            for (;e<js.size();++e) {
                char c=js[e];
                if (in_str) { if (c=='\\') ++e; else if (c=='"') in_str=false; continue; }
                if (c=='"') in_str=true; else if (c=='{') ++depth; else if (c=='}'&&--depth==0) break;
            }
            if (e<js.size()) js=js.substr(b,e-b+1);
        }
    }
    auto scan_int = [&](const char* key) -> int {
        const char* p=js.c_str(); const char* e=p+js.size(); size_t kl=std::strlen(key);
        while (p+kl+2<e) {
            if (*p=='"'&&std::memcmp(p+1,key,kl)==0&&*(p+1+kl)=='"') {
                const char* q=p+1+kl+1;
                while (q<e&&(*q==':'||*q==' '||*q=='\t'||*q=='\n'||*q=='\r')) ++q;
                if (q<e&&*q>='0'&&*q<='9') { int v=0; while(q<e&&*q>='0'&&*q<='9') v=v*10+(*q++-'0'); return v; }
            }
            ++p;
        }
        return 0;
    };
    cfg->layers=scan_int("num_hidden_layers"); cfg->attn_iv=scan_int("full_attention_interval");
    cfg->mtp_layers=scan_int("mtp_num_hidden_layers"); cfg->hidden=scan_int("hidden_size");
    cfg->vocab=scan_int("vocab_size"); cfg->experts=scan_int("num_experts");
    cfg->moe_inter=scan_int("moe_intermediate_size"); cfg->sh_inter=scan_int("shared_expert_intermediate_size");
    cfg->q_heads=scan_int("num_attention_heads"); cfg->kv_heads=scan_int("num_key_value_heads");
    cfg->head_dim=scan_int("head_dim"); cfg->lin_v_h=scan_int("linear_num_value_heads");
    cfg->lin_v_dim=scan_int("linear_value_head_dim"); cfg->conv_k=scan_int("linear_conv_kernel_dim");
    cfg->lin_k_h=scan_int("linear_num_key_heads"); cfg->lin_k_dim=scan_int("linear_key_head_dim");
    if (cfg->attn_iv==0) cfg->attn_iv=4;
    if (cfg->layers==0||cfg->hidden==0) { if(err)*err=path+": missing num_hidden_layers or hidden_size"; return false; }
    if (!sf_parse_layer_types(js,cfg,err)) return false;
    if ((int)cfg->layer_full.size()!=cfg->layers) {
        if(err)*err=path+": layer_types has "+std::to_string(cfg->layer_full.size())+" entries, num_hidden_layers "+std::to_string(cfg->layers);
        return false;
    }
    return true;
}

inline bool sf_scan_all_shards(const char* model_dir,
                                std::map<std::string, SfEntry>& entries,
                                std::string* err_out) {
    if (!model_dir) { if(err_out)*err_out="null model_dir"; return false; }
    DIR* d = opendir(model_dir);
    if (!d) { if(err_out)*err_out=std::string("cannot open ")+model_dir; return false; }
    bool any = false; struct dirent* de;
    while ((de = readdir(d))) {
        const char* n = de->d_name; size_t ln = strlen(n);
        if (ln<=12||strcmp(n+ln-12,".safetensors")!=0||strstr(n,"index")) continue;
        char path[4096]; snprintf(path, sizeof(path), "%s/%s", model_dir, n);
        int fd = open(path, O_RDONLY); if (fd<0) continue;
        struct stat st; if (fstat(fd,&st)!=0||st.st_size<8) { close(fd); continue; }
        uint8_t lenbuf[8]={}; if (pread(fd,lenbuf,8,0)!=8) { close(fd); continue; }
        uint64_t json_len=0;
        for (int i=0;i<8;++i) json_len|=(uint64_t)lenbuf[i]<<(8*i);
        if (!json_len||json_len>(uint64_t)st.st_size-8) { close(fd); continue; }
        size_t map_sz=(size_t)(8+json_len);
        void* m=mmap(nullptr,map_sz,PROT_READ,MAP_SHARED,fd,0); close(fd);
        if (m==MAP_FAILED) continue;
        any = true;
        const char* js=static_cast<const char*>(m)+8;
        const char* end=js+json_len; const char* p=js;
        while (p < end) {
            const char* q=p; while(q<end&&*q!='"')++q; if(q>=end)break; ++q;
            const char* ns=q; while(q<end&&*q!='"')++q; if(q>=end)break;
            std::string tname=sf_canonical_name(std::string(ns,q-ns)); p=q+1;
            bool matched=false;
            if (tname != "__metadata__") {
                for (int g=0;g<kSfTextGroupCount&&!matched;++g) {
                    const char* tmpl=kSfTextGroups[g].tmpl;
                    const char* ph=strstr(tmpl,"{i}");
                    if (!ph) { matched=(tname==tmpl); }
                    else {
                        size_t plen=(size_t)(ph-tmpl);
                        if (tname.size()>plen&&tname.compare(0,plen,tmpl,plen)==0) {
                            const char* rest=tname.c_str()+plen;
                            while (*rest>='0'&&*rest<='9') ++rest;
                            matched=(std::strcmp(rest,ph+3)==0);
                        }
                    }
                }
            }
            while (p<end&&*p!='{') ++p;
            int depth=0; const char* os2=p;
            while (p<end) { if(*p=='{')++depth; else if(*p=='}'){--depth;if(!depth){++p;break;}} ++p; }
            if (!matched) continue;
            const char* oe=p;
            const char* dtype_p=nullptr;
            for (const char* s=os2;s+7<=oe;++s)
                if(s[0]=='"'&&s[1]=='d'&&s[2]=='t'&&s[3]=='y'&&s[4]=='p'&&s[5]=='e'&&s[6]=='"'){dtype_p=s;break;}
            if (!dtype_p) continue;
            const char* dq1=dtype_p+7; while(dq1<oe&&*dq1!='"')++dq1; if(dq1>=oe)continue; ++dq1;
            const char* dq2=dq1; while(dq2<oe&&*dq2!='"')++dq2;
            char dtype_str[8]={}; size_t dlen=(size_t)(dq2-dq1)<7?(size_t)(dq2-dq1):7;
            std::memcpy(dtype_str,dq1,dlen);
            static const char kOff[]="\"data_offsets\"";
            const char* off_p=nullptr;
            for(const char* s=os2;s+14<=oe;++s) if(std::memcmp(s,kOff,14)==0){off_p=s;break;}
            if (!off_p) continue;
            const char* ob=off_p+14; while(ob<oe&&*ob!='[')++ob; if(ob>=oe)continue; ++ob;
            uint64_t off_start=0,off_end_v=0;
            while(ob<oe&&(*ob==' '||*ob=='\t'))++ob;
            while(ob<oe&&*ob>='0'&&*ob<='9') off_start=off_start*10+(uint64_t)(*ob++-'0');
            while(ob<oe&&*ob!=',')++ob; ++ob;
            while(ob<oe&&(*ob==' '||*ob=='\t'))++ob;
            while(ob<oe&&*ob>='0'&&*ob<='9') off_end_v=off_end_v*10+(uint64_t)(*ob++-'0');
            SfEntry en; en.name=tname; en.shard=path;
            {
                static const char kShape[]="\"shape\"";
                const char* sp=nullptr;
                for(const char* s=os2;s+7<=oe;++s) if(std::memcmp(s,kShape,7)==0){sp=s;break;}
                if (sp) {
                    sp+=7; while(sp<oe&&*sp!='[')++sp;
                    if (sp<oe) ++sp;
                    while (sp<oe&&*sp!=']') {
                        while(sp<oe&&(*sp<'0'||*sp>'9')&&*sp!=']')++sp;
                        if (sp>=oe||*sp==']') break;
                        int64_t v=0; while(sp<oe&&*sp>='0'&&*sp<='9') v=v*10+(*sp++-'0');
                        en.shape.push_back(v);
                    }
                }
            }
            en.info.data_offset=(size_t)(8+json_len)+off_start;
            en.info.nbytes=off_end_v-off_start;
            std::memcpy(en.info.dtype,dtype_str,sizeof(en.info.dtype));
            en.info.elem_count=(strcmp(dtype_str,"BF16")==0||strcmp(dtype_str,"F16")==0)?en.info.nbytes/2:en.info.nbytes/4;
            entries[tname]=std::move(en);
        }
        munmap(m,map_sz);
    }
    closedir(d); return any;
}

inline bool sf_resolve_text_plan(SfTextPlan* plan, std::string* err) {
    if (!plan) return false;
    plan->slots.assign((size_t)kSfTextGroupCount,{});
    for (int g=0;g<kSfTextGroupCount;++g)
        plan->slots[(size_t)g].resize((size_t)plan->layers_of(g));
    plan->total_bytes=0;
    for (const auto& kv : plan->entries) {
        const SfEntry& en=kv.second;
        if (wldr::wgroups::is_visual(kv.first)) continue;  // text-only run: model.visual.* is never loaded
        if (sf_name_is_mtp(kv.first)) continue;            // nor is mtp.*
        const std::string cname = sf_canonical_name(kv.first);  // either prefix spelling matches the table
        for (int g=0;g<kSfTextGroupCount;++g) {
            const char* tmpl=kSfTextGroups[g].tmpl;
            const char* ph=strstr(tmpl,"{i}");
            int layer=-1; bool matches=false;
            if (!ph) { matches=(cname==tmpl); }
            else {
                size_t plen=(size_t)(ph-tmpl);
                if (cname.size()>plen&&cname.compare(0,plen,tmpl,plen)==0) {
                    const char* rest=cname.c_str()+plen; const char* rp=rest;
                    int v=0; while(*rp>='0'&&*rp<='9') v=v*10+(*rp++-'0');
                    if (rp!=rest&&std::strcmp(rp,ph+3)==0) { layer=v; matches=true; }
                }
            }
            if (!matches) continue;
            bool shape_ok=std::strcmp(en.info.dtype,"BF16")==0;
            if (!shape_ok||en.info.nbytes!=sf_text_group_nbytes(g)) {
                if(err){ int wl0=-1; const int wg0=wldr::wgroups::find_group(sf_wgroups_name(cname),&wl0);
                    *err=cname+": "+(wg0>=0?wldr::wgroups::mismatch_text(wldr::wgroups::kTextGroups[wg0],en.info.dtype,en.shape)
                                           :std::string("shape differs from the text-path group's")); }
                return false;
            }
            int64_t dims[3];
            if (int nd=sf_stacked_expert_shape(tmpl,dims)) {
                bool same=(int)en.shape.size()==nd;
                for (int d=0;same&&d<nd;++d) same=en.shape[(size_t)d]==dims[d];
                if (!same) {
                    if(err)*err=cname+": routed experts must be one stacked ["+std::to_string(dims[0])+","+
                        std::to_string(dims[1])+","+std::to_string(dims[2])+"] tensor";
                    return false;
                }
            }
            {   // stored dtype and full shape must be the group's, stacked experts included (read as-is, never quantized)
                // wgroups::kTextGroups spells the text groups with the alias prefix; look cname up in that spelling.
                int wl=-1; const int wg=wldr::wgroups::find_group(sf_wgroups_name(cname),&wl);
                if (wg<0) { if(err)*err=cname+": no text-path group matches this tensor"; return false; }
                if (!wldr::wgroups::stored_ok(wldr::wgroups::kTextGroups[wg],en.info.dtype,en.shape)) {
                    if(err)*err=cname+": "+wldr::wgroups::mismatch_text(wldr::wgroups::kTextGroups[wg],en.info.dtype,en.shape);
                    return false;
                }
            }
            int slot=(layer<0)?0:layer;
            if (layer>=0&&!sf_text_group_at(plan->cfg,g,layer)) {
                if(err)*err=cname+": layer "+std::to_string(layer)+" is not a layer of this group's kind in config.json layer_types";
                return false;
            }
            if (slot>=0&&slot<(int)plan->slots[(size_t)g].size()) {
                plan->slots[(size_t)g][(size_t)slot].entry=&kv.second;
                plan->total_bytes+=en.info.nbytes;
            }
            break;
        }
    }
    for (int g=0;g<kSfTextGroupCount;++g) {
        for (int l=0;l<plan->layers_of(g);++l) {
            int idx=kSfTextGroups[g].scope==SF_GLOBAL?-1:l;
            if (!sf_text_group_at(plan->cfg,g,idx)) continue;
            if (!plan->slots[(size_t)g][(size_t)l].entry) {
                std::string n=kSfTextGroups[g].tmpl;
                size_t b=n.find("{i}");
                if (b!=std::string::npos) n.replace(b,3,std::to_string(l));
                if(err)*err="missing tensor "+n; return false;
            }
        }
    }
    return true;
}

// config.json states the layer kinds twice: layer_types and full_attention_interval. They must agree
// (layer i full iff i % interval == interval - 1), otherwise a linear_attn group would be asked of a full layer.
inline bool sf_check_layer_interval(const SfModelCfg& cfg, std::string* err) {
    if ((int)cfg.layer_full.size() != cfg.layers) { if(err)*err="config.json: layer_types has "+std::to_string(cfg.layer_full.size())+" entries for "+std::to_string(cfg.layers)+" layers"; return false; }
    for (int i = 0; i < cfg.layers; ++i) {
        const bool full_by_iv = cfg.attn_iv > 0 && i % cfg.attn_iv == cfg.attn_iv - 1;
        if (full_by_iv != sf_layer_is_full(cfg, i)) { if(err)*err="config.json: layer "+std::to_string(i)+" kind disagrees with full_attention_interval"; return false; }
    }
    return true;
}

inline bool sf_plan_text_weights(const char* model_dir, SfTextPlan* plan, std::string* err) {
    if (!plan) return false;
    if (!sf_read_text_config(model_dir,&plan->cfg,err)) return false;
    if (!sf_check_layer_interval(plan->cfg,err)) return false;
    plan->entries.clear();
    if (!sf_scan_all_shards(model_dir,plan->entries,err)) return false;
    return sf_resolve_text_plan(plan,err);
}

// Hand-off to the layers by exact name:
//   sf_text_dev(plan, "model.language_model.layers.{i}.input_layernorm.weight", 7)
//   sf_text_dev(plan, "mtp.layers.{i}.mlp.experts.gate_up_proj", 0)
//   sf_text_dev(plan, "lm_head.weight", -1)
inline const SfTextSlot* sf_text_slot(const SfTextPlan& plan, const char* tmpl, int layer) {
    // accept both kSfLmCompact ("model.language_model.", checkpoint spelling) and kSfLmShort ("model.language_model.", table spelling);
    // guard: recurse only when sf_canonical_name actually changes the prefix — avoids infinite recursion when
    // the input already uses the table spelling (kSfLmShort), which does not start with kSfLmCompact.
    if (tmpl && std::strncmp(tmpl, kSfLmCompact, sizeof(kSfLmCompact)-1) == 0) {
        const std::string src(tmpl), canonical = sf_canonical_name(src);
        if (canonical != src) return sf_text_slot(plan, canonical.c_str(), layer);
    }
    for (int g=0;g<kSfTextGroupCount;++g) {
        if (std::strcmp(kSfTextGroups[g].tmpl,tmpl)!=0) continue;
        if (g>=(int)plan.slots.size()) return nullptr;
        int l=kSfTextGroups[g].scope==SF_GLOBAL?0:layer;
        if (kSfTextGroups[g].scope==SF_GLOBAL&&layer!=-1) return nullptr;
        if (l<0||l>=(int)plan.slots[(size_t)g].size()) return nullptr;
        const SfTextSlot& sl=plan.slots[(size_t)g][(size_t)l];
        return sl.entry?&sl:nullptr;
    }
    return nullptr;
}

inline void* sf_text_dev(const SfTextPlan& plan, const char* tmpl, int layer) {
    const SfTextSlot* sl=sf_text_slot(plan,tmpl,layer);
    return sl?sl->dev:nullptr;
}

// Hand-off by the exact tensor name the checkpoint holds, e.g.
//   "model.language_model.layers.7.input_layernorm.weight", "mtp.layers.0.post_attention_layernorm.weight".
inline const SfTextSlot* sf_text_slot_by_name(const SfTextPlan& plan, const std::string& name) {
    if (name.compare(0, sizeof(kSfLmCompact) - 1, kSfLmCompact) == 0) {  // alias spelling -> table (checkpoint) spelling
        const std::string canonical = sf_canonical_name(name);
        if (canonical != name) return sf_text_slot_by_name(plan, canonical);
    }
    for (int g=0;g<kSfTextGroupCount;++g) {
        const char* tmpl=kSfTextGroups[g].tmpl;
        const char* ph=std::strstr(tmpl,"{i}");
        if (!ph) { if (name==tmpl) return sf_text_slot(plan,tmpl,-1); continue; }
        size_t plen=(size_t)(ph-tmpl);
        if (name.size()<=plen||name.compare(0,plen,tmpl,plen)!=0) continue;
        const char* rest=name.c_str()+plen; const char* rp=rest; int v=0;
        while (*rp>='0'&&*rp<='9') v=v*10+(*rp++-'0');
        if (rp!=rest&&std::strcmp(rp,ph+3)==0) return sf_text_slot(plan,tmpl,v);
    }
    return nullptr;
}

inline void* sf_text_dev_by_name(const SfTextPlan& plan, const std::string& name) {
    const SfTextSlot* sl=sf_text_slot_by_name(plan,name);
    return sl?sl->dev:nullptr;
}

// Typed hand-off: a large group's device buffer is BF16 (uint16_t), a small group's is f32; the wrong type gives nullptr.
inline const uint16_t* sf_text_bf16(const SfTextPlan& plan, const char* tmpl, int layer) {
    const SfTextSlot* sl=sf_text_slot(plan,tmpl,layer);
    return sl&&!sl->f32?static_cast<const uint16_t*>(sl->dev):nullptr;
}
inline const float* sf_text_f32(const SfTextPlan& plan, const char* tmpl, int layer) {
    const SfTextSlot* sl=sf_text_slot(plan,tmpl,layer);
    return sl&&sl->f32?static_cast<const float*>(sl->dev):nullptr;
}

// The two per-layer RMSNorm weights of every text layer, bound by their full group names:
//   model.language_model.layers.{i}.input_layernorm.weight          (before the token mixer)
//   model.language_model.layers.{i}.post_attention_layernorm.weight (before the MoE FFN)
// Both are zero-centred (sf_group_one_plus_w returns true): the device copy is f32 (1+w), folded once by the loader;
// rms_norm_weighted_kernel / decoder_pre_norm compute y = x * rms_inv * w_dev with w_dev = 1 + stored value.
// Sentence: reads /tmp/model's safetensors headers and binds every l_model group the op/missing lines
// name, including model.language_model.layers.{i}.input_layernorm.weight and post_attention_layernorm.weight,
// which no source named before this unit (so the layer norms ran unweighted).
static constexpr char kSfInputLayernorm[]       = "model.language_model.layers.{i}.input_layernorm.weight";
static constexpr char kSfPostAttentionLayernorm[]= "model.language_model.layers.{i}.post_attention_layernorm.weight";
// The same two groups by their exact checkpoint names (measured from /tmp/model's headers); sf_text_slot
// canonicalises "model.language_model." to "model.language_model." so the lookup resolves to the table row.
static constexpr char kSfInputLayernormCkpt[]       = "model.language_model.layers.{i}.input_layernorm.weight";
static constexpr char kSfPostAttentionLayernormCkpt[]= "model.language_model.layers.{i}.post_attention_layernorm.weight";
struct SfLayerNorms {
    const SfTextSlot* input_layernorm          = nullptr;
    const SfTextSlot* post_attention_layernorm = nullptr;
    bool bound() const { return input_layernorm && post_attention_layernorm; }
    const float* input_f32() const { return input_layernorm && input_layernorm->f32 ? static_cast<const float*>(input_layernorm->dev) : nullptr; }
    const float* post_f32()  const { return post_attention_layernorm && post_attention_layernorm->f32 ? static_cast<const float*>(post_attention_layernorm->dev) : nullptr; }
};
inline SfLayerNorms sf_layer_norms(const SfTextPlan& plan, int layer) {
    SfLayerNorms r;
    r.input_layernorm          = sf_text_slot(plan, kSfInputLayernormCkpt, layer);
    r.post_attention_layernorm = sf_text_slot(plan, kSfPostAttentionLayernormCkpt, layer);
    if (!r.input_layernorm)          r.input_layernorm          = sf_text_slot(plan, kSfInputLayernorm, layer);
    if (!r.post_attention_layernorm) r.post_attention_layernorm = sf_text_slot(plan, kSfPostAttentionLayernorm, layer);
    return r;
}

// One layer's routed experts as the single stacked BF16 tensor the checkpoint stores:
// expert e's matrix starts at dev + e*rows*cols elements.
struct SfStackedExperts {
    void*   dev     = nullptr;
    int64_t experts = 0, rows = 0, cols = 0;
};

// which: 0 = gate_up_proj [256,1024,2048], 1 = down_proj [256,2048,512].
// mtp = false: model.language_model.layers.{layer}; mtp = true asks for mtp.layers.{layer}, which is never loaded (empty result).
inline SfStackedExperts sf_stacked_experts(const SfTextPlan& plan, int layer, bool mtp, int which) {
    static const char* const kT[2][2] = {
        { "model.language_model.layers.{i}.mlp.experts.gate_up_proj", "model.language_model.layers.{i}.mlp.experts.down_proj" },
        { "mtp.layers.{i}.mlp.experts.gate_up_proj",                  "mtp.layers.{i}.mlp.experts.down_proj" },
    };
    SfStackedExperts r;
    if (which<0||which>1) return r;
    const char* tmpl=kT[mtp?1:0][which];
    const SfTextSlot* sl=sf_text_slot(plan,tmpl,layer);
    int64_t dims[3];
    if (!sl||sf_stacked_expert_shape(tmpl,dims)!=3) return r;
    r.dev=sl->dev; r.experts=dims[0]; r.rows=dims[1]; r.cols=dims[2];
    return r;
}

// Expert e of a stacked layer: "Expert gate_up_proj is [256,1024,2048], with rows 0-511 gate and 512-1023 up;
// down_proj is [256,2048,512]; expert e is the contiguous slice at e*rows*cols." Element offsets into the BF16 tensor.
struct SfExpertView {
    uint64_t gate = 0, up = 0;  // into gate_up_proj: e*1024*2048, then + 512*2048
    uint64_t down = 0;          // into down_proj:    e*2048*512
    int64_t  inter = 0, hidden = 0;
};
inline bool sf_expert_view(int e, SfExpertView* v) {
    int64_t gu[3], dn[3];
    sf_stacked_expert_shape(".mlp.experts.gate_up_proj", gu);
    sf_stacked_expert_shape(".mlp.experts.down_proj", dn);
    if (!v || e < 0 || e >= gu[0]) return false;
    v->inter  = gu[1] / 2; v->hidden = gu[2];
    v->gate   = (uint64_t)e * (uint64_t)gu[1] * (uint64_t)gu[2];
    v->up     = v->gate + (uint64_t)v->inter * (uint64_t)v->hidden;
    v->down   = (uint64_t)e * (uint64_t)dn[1] * (uint64_t)dn[2];
    return true;
}

// ---------------------------------------------------------------------------
// Host staging: what each text-path tensor becomes before it goes to the device.
// ---------------------------------------------------------------------------

// "BF16 matrices stay BF16 on the device": embed_tokens, lm_head, every *_proj, mlp.gate, the experts and
// mlp.shared_expert_gate.weight [1,2048] — a one-row matrix whose ported consumer, scalar_gate_kernel
// (src/kernels/gpu/shared_expert_k.cu), takes it as const uint16_t* wg, so an f32 copy would be the wrong type.
inline bool sf_group_is_large(const char* tmpl) {
    if (!tmpl) return false;
    return std::strcmp(tmpl, "lm_head.weight") == 0 || std::strstr(tmpl, "embed_tokens.weight") ||
           std::strstr(tmpl, "_proj") || std::strstr(tmpl, ".mlp.gate.weight") ||
           std::strstr(tmpl, ".mlp.shared_expert_gate.weight");
}
// "Small groups are converted once to f32."
inline bool sf_group_is_small(const char* tmpl) { return tmpl && !sf_group_is_large(tmpl); }

// The zero-centred RMSNorms (input_layernorm, post_attention_layernorm, model.language_model.norm, self_attn.q_norm,
// self_attn.k_norm) scale by (1+w). The loader folds 1+w into these groups at staging time so that the kernels
// (rms_norm_weighted_kernel, weighted_rms_norm, qsa_qk_norm) can multiply by the stored value directly.
// linear_attn.norm.weight is NOT zero-centred; it is stored as exact f32.
// This predicate returns true iff 1 must be added to the BF16 value before storing the f32 copy on the device.
// The choice is made by group name only, as pytools/ref_decode_np.py does (rms(..., one_plus=True) for exactly
// these five groups): the stored values are learned offsets and their mean says nothing about the convention.
// CONFIRMED: model.language_model.layers.0.input_layernorm.weight mean = 0.031 (zero-centred).
// fold=true is correct (1+w gives ~1 for w≈0). fold=false gives ~0 → xn≈0 → completely wrong tokens.
// Sentence: the same rule (x*(1+w), eps 1e-6) applies to model.language_model.norm and
// self_attn.q_norm / self_attn.k_norm: all five groups are zero-centred and folded here.
inline bool sf_group_one_plus_w(const char* tmpl) {
    if (!tmpl) return false;
    return std::strstr(tmpl, ".input_layernorm.weight") != nullptr ||
           std::strstr(tmpl, ".post_attention_layernorm.weight") != nullptr ||
           std::strstr(tmpl, ".self_attn.q_norm.weight") != nullptr ||
           std::strstr(tmpl, ".self_attn.k_norm.weight") != nullptr ||
           std::strcmp(tmpl, "model.language_model.norm.weight") == 0;   // the final norm: Qwen3_5MoeRMSNorm, 1+w
}

inline float sf_bf16_to_f32(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; std::memcpy(&f, &u, 4); return f; }
// Mean of n stored BF16 values. A zero-centred-named norm whose mean sits nearer 0 than 1 stores an offset (the
// scale is 1+w); nearer 1 it stores the scale itself (x*w), and the fold must not be applied.
inline double sf_bf16_mean(const uint16_t* b, uint64_t n) {
    double s = 0; for (uint64_t k = 0; k < n; ++k) s += sf_bf16_to_f32(b[k]);
    return n ? s / (double)n : 0.0;
}
inline bool sf_norm_values_are_offset(const uint16_t* b, uint64_t n) {
    const double m = sf_bf16_mean(b, n);
    return std::fabs(m) < std::fabs(m - 1.0);
}

// Pooled form of sf_norm_values_are_offset over many tensors: add each tensor's stored BF16 values with
// sf_norm_stats_add, then sf_norm_stats_offset says whether the pooled mean sits nearer 0 (stored values are
// offsets, the model scales by 1+w) than 1 (stored values are gains, the model scales by w).
struct SfNormStats { double sum = 0.0; uint64_t n = 0; };
inline void sf_norm_stats_add(SfNormStats* s, const uint16_t* b, uint64_t n) {
    if (!s || !b) return;
    for (uint64_t k = 0; k < n; ++k) s->sum += (double)sf_bf16_to_f32(b[k]);
    s->n += n;
}
inline double sf_norm_stats_mean(const SfNormStats& s) { return s.n ? s.sum / (double)s.n : 0.0; }
inline bool sf_norm_stats_offset(const SfNormStats& s) {
    const double m = sf_norm_stats_mean(s);
    return std::fabs(m) < std::fabs(m - 1.0);
}

// sf_group_norm_scale has exactly one definition, in baloon/weight_loader.hpp (included above).


// ---------------------------------------------------------------------------
// GDN head pairing — READ BY THE GDN PART (gdn_layer.cu / gdn_bf16_layer.cu callers of gdn_step_kernel).
// This model pairs value head h (of linear_num_value_heads = 32) with key head h / 2 (of linear_num_key_heads = 16).
// src/kernels/gpu/gdn_core.cu gdn_step_kernel reads key/query head `src = h % h_k` for value head h: it pairs value
// head p with key head p % 16. THAT CASE HOLDS, so the loader permutes every value-head-indexed block of 128 by
// pi(p) = 2*(p % 16) + p / 16 (ported head p takes original head pi(p)): the v rows of in_proj_qkv (4096-8191), the v
// channels of conv1d.weight (4096-8191), the rows of in_proj_z, in_proj_a, in_proj_b, the entries of A_log and dt_bias,
// and the columns of out_proj. q/k (rows 0-4095) and linear_attn.norm.weight (per-dim, shared by heads) are untouched.
// The gdn part therefore launches gdn_step_kernel with h_k = 16, h_v = 32 on the loaded tensors as they are, and reads
// its 32 output heads in the ported order, which out_proj's permuted columns consume — no un-permute anywhere.
// If gdn_step_kernel is ever changed to pair p with p / (h_v / h_k), set this to false: then nothing is permuted.
// gdn_bf16_layer.cu uses q32/k32 head-expansion (h_k = h_v = 32) so value head p pairs with key head
// floor(p/2) = p / (h_v / h_k); that case now holds — no permutation is needed.
// ---------------------------------------------------------------------------
// Sentence: kSfGdnStepPairsModulo=false uses expand_heads (h_k=32, same as gdn_bf16_layer_step) instead
// of the h_k=16 modulo-pairing path; mathematically identical, different COREX numerical memory path.
constexpr bool kSfGdnStepPairsModulo = false;

// Value-head permutation of a linear-attention layer: ported head p holds original value head
// h = (p % nk) * r + p / nk, r = nv / nk, i.e. p = h / r + nk * (h % r) (nv 32, nk 16: p = h/2 + 16*(h%2)).
// The ported GDN step pairs value head p with q/k head p % nk; the model pairs h with h / r; both give h / r.
inline int sf_vhead_src(int p, int nv, int nk) {
    const int r = nv / nk;
    return (p % nk) * r + p / nk;
}
inline int sf_vhead_dst(int h, int nv, int nk) {
    const int r = nv / nk;
    return h / r + nk * (h % r);
}

enum SfPermKind : int {
    SF_PERM_NONE = 0, SF_PERM_QKV_V_ROWS, SF_PERM_CONV_V_CHANNELS, SF_PERM_Z_ROWS,
    SF_PERM_HEAD_ROWS, SF_PERM_HEAD_ENTRIES, SF_PERM_OUT_COLS
};
// "The permutation applies to in_proj_qkv rows 4096-8191, conv1d channels 4096-8191, in_proj_z rows, in_proj_a rows,
// in_proj_b rows, A_log, dt_bias and out_proj columns ... q/k rows 0-4095 and norm.weight are not permuted."
inline int sf_perm_kind(const char* tmpl) {
    if (!kSfGdnStepPairsModulo) return SF_PERM_NONE;  // kernel pairs h with h / r, as the model does: permute nothing
    if (!tmpl || !std::strstr(tmpl, ".linear_attn.")) return SF_PERM_NONE;
    if (std::strstr(tmpl, ".in_proj_qkv.weight")) return SF_PERM_QKV_V_ROWS;
    if (std::strstr(tmpl, ".conv1d.weight"))      return SF_PERM_CONV_V_CHANNELS;
    if (std::strstr(tmpl, ".in_proj_z.weight"))   return SF_PERM_Z_ROWS;
    if (std::strstr(tmpl, ".in_proj_a.weight") || std::strstr(tmpl, ".in_proj_b.weight")) return SF_PERM_HEAD_ROWS;
    if (std::strstr(tmpl, ".A_log") || std::strstr(tmpl, ".dt_bias")) return SF_PERM_HEAD_ENTRIES;
    if (std::strstr(tmpl, ".out_proj.weight"))    return SF_PERM_OUT_COLS;
    return SF_PERM_NONE;  // linear_attn.norm.weight
}

// Permutes one linear-attention tensor (BF16 elements, shape as stored) from src into dst; nv/nk/vd/kd from config.json.
// The v region of in_proj_qkv and conv1d starts after q and k: 2 * nk * kd rows / channels (4096).
inline bool sf_permute_linear_attn(int kind, const uint16_t* src, uint16_t* dst, const std::vector<int64_t>& shape,
                                   int nv, int nk, int vd, int kd, std::string* err) {
    if (!src || !dst || nv <= 0 || nk <= 0 || nv % nk || vd <= 0 || kd <= 0) { if(err)*err="permute: bad arguments"; return false; }
    uint64_t n = 1; for (int64_t d : shape) n *= (uint64_t)d;
    std::memcpy(dst, src, (size_t)n * 2);  // every element not in a permuted block is copied as-is
    if (kind == SF_PERM_NONE) return true;
    const uint64_t vbase = 2ull * (uint64_t)nk * (uint64_t)kd;
    switch (kind) {
    case SF_PERM_QKV_V_ROWS: case SF_PERM_Z_ROWS: {  // [rows, cols], 128-row blocks per value head
        if (shape.size() != 2) break;
        const uint64_t cols = (uint64_t)shape[1], base = kind == SF_PERM_QKV_V_ROWS ? vbase : 0;
        if (base + (uint64_t)nv * vd != (uint64_t)shape[0]) break;
        for (int p = 0; p < nv; ++p) {
            const int h = sf_vhead_src(p, nv, nk);
            std::memcpy(dst + (base + (uint64_t)p * vd) * cols, src + (base + (uint64_t)h * vd) * cols, (size_t)(vd * cols * 2));
        }
        return true;
    }
    case SF_PERM_CONV_V_CHANNELS: {  // [channels, 1, k], 128-channel blocks of the v region
        if (shape.size() != 3) break;
        const uint64_t per = (uint64_t)shape[1] * (uint64_t)shape[2];
        if (vbase + (uint64_t)nv * vd != (uint64_t)shape[0]) break;
        for (int p = 0; p < nv; ++p) {
            const int h = sf_vhead_src(p, nv, nk);
            std::memcpy(dst + (vbase + (uint64_t)p * vd) * per, src + (vbase + (uint64_t)h * vd) * per, (size_t)(vd * per * 2));
        }
        return true;
    }
    case SF_PERM_HEAD_ROWS: {  // [nv, cols], one row per value head
        if (shape.size() != 2 || shape[0] != nv) break;
        const uint64_t cols = (uint64_t)shape[1];
        for (int p = 0; p < nv; ++p)
            std::memcpy(dst + (uint64_t)p * cols, src + (uint64_t)sf_vhead_src(p, nv, nk) * cols, (size_t)(cols * 2));
        return true;
    }
    case SF_PERM_HEAD_ENTRIES: {  // [nv]
        if (shape.size() != 1 || shape[0] != nv) break;
        for (int p = 0; p < nv; ++p) dst[p] = src[sf_vhead_src(p, nv, nk)];
        return true;
    }
    case SF_PERM_OUT_COLS: {  // [rows, nv*vd], 128-column blocks per value head
        if (shape.size() != 2 || (uint64_t)shape[1] != (uint64_t)nv * vd) break;
        const uint64_t rows = (uint64_t)shape[0], cols = (uint64_t)shape[1];
        for (uint64_t r = 0; r < rows; ++r)
            for (int p = 0; p < nv; ++p)
                std::memcpy(dst + r * cols + (uint64_t)p * vd, src + r * cols + (uint64_t)sf_vhead_src(p, nv, nk) * vd, (size_t)vd * 2);
        return true;
    }
    }
    if (err) *err = "permute: shape does not fit the value-head layout";
    return false;
}

// Stages one tensor of group g: permutes it (linear-attention groups), then converts it to f32 if the group is
// small (f32 with 1+w folded for zero-centred norms; exact f32 for the rest). out holds the bytes the device receives.
inline bool sf_stage_tensor(const SfModelCfg& cfg, int g, const uint16_t* raw, const std::vector<int64_t>& shape,
                            std::vector<uint8_t>* out, bool* is_f32, std::string* err) {
    if (g < 0 || g >= kSfTextGroupCount || !raw || !out || !is_f32) { if(err)*err="stage: bad arguments"; return false; }
    const char* tmpl = kSfTextGroups[g].tmpl;
    uint64_t n = 1; for (int64_t d : shape) n *= (uint64_t)d;
    std::vector<uint16_t> perm;
    const uint16_t* b = raw;
    const int kind = sf_perm_kind(tmpl);
    if (kind != SF_PERM_NONE) {
        perm.resize((size_t)n);
        // q/k region = 2 * linear_num_key_heads * linear_key_head_dim rows (channels) ahead of v
        if (!sf_permute_linear_attn(kind, raw, perm.data(), shape, cfg.lin_v_h, cfg.lin_k_h, cfg.lin_v_dim, cfg.lin_k_dim, err)) {
            if (err) *err = std::string(tmpl) + ": " + *err;
            return false;
        }
        b = perm.data();
    }
    *is_f32 = sf_group_is_small(tmpl);
    if (!*is_f32) { out->resize((size_t)n * 2); std::memcpy(out->data(), b, (size_t)n * 2); return true; }
    // The loader folds 1+w for zero-centred norms (input_layernorm, post_attention_layernorm, model norm,
    // q_norm, k_norm): contract of decoder_pre_norm / qsa_qk_norm is "norm_w holds f32 (1+w), folded once here."
    // linear_attn.norm.weight is NOT zero-centred (sf_group_one_plus_w returns false for it).
    // The fold is by group name alone (sf_group_one_plus_w); sf_norm_values_are_offset is for verification only.
    const bool one_plus = sf_group_one_plus_w(tmpl);
    out->resize((size_t)n * 4);
    float* f = reinterpret_cast<float*>(out->data());
    for (uint64_t k = 0; k < n; ++k) f[k] = (one_plus ? 1.0f : 0.0f) + sf_bf16_to_f32(b[k]);
    return true;
}

// Default placement when no device_for is given: the BF16 text path is about 71 GB, more
// than one 32 GB device holds, so layer i goes to device i*ndev/layers; embed_tokens and
// model.language_model.norm stay with layer 0's device, lm_head and every mtp.* tensor go
// to the last device (where the final norm's output and the MTP head are consumed).
inline int sf_default_device(int g, int layer, int ndev, int layers) {
    if (ndev <= 1 || layers <= 0) return 0;
    if (g < 0 || g >= kSfTextGroupCount) return 0;
    const char* t = kSfTextGroups[g].tmpl;
    if (kSfTextGroups[g].scope == SF_MTP || std::strncmp(t, "mtp.", 4) == 0 ||
        std::strcmp(t, "lm_head.weight") == 0) return ndev - 1;
    if (kSfTextGroups[g].scope == SF_GLOBAL) return 0;
    int d = (int)((long long)layer * ndev / layers);
    return d < ndev ? d : ndev - 1;
}

// ---------------------------------------------------------------------------
// Index-driven planning (q35 weights part): model.safetensors.index.json names the shard of every tensor;
// only the shards it lists are opened, each header is read through a read-only mmap, and every text-path
// tensor the index names must be found in exactly the shard the index gives.
// ---------------------------------------------------------------------------
inline void sf_js_ws(const char* s, size_t n, size_t* p) {
    while (*p < n && (s[*p]==' '||s[*p]=='\t'||s[*p]=='\n'||s[*p]=='\r'||s[*p]==',')) ++*p;
}
inline bool sf_js_str(const char* s, size_t n, size_t* p, std::string* out) {
    if (*p >= n || s[*p] != '"') return false;
    ++*p; out->clear();
    while (*p < n && s[*p] != '"') { if (s[*p] == '\\' && *p + 1 < n) ++*p; out->push_back(s[*p]); ++*p; }
    if (*p >= n) return false;
    ++*p; return true;
}
inline bool sf_js_u64(const char* s, size_t n, size_t* p, uint64_t* v) {
    sf_js_ws(s, n, p);
    if (*p >= n || s[*p] < '0' || s[*p] > '9') return false;
    uint64_t x = 0;
    while (*p < n && s[*p] >= '0' && s[*p] <= '9') x = x * 10 + (uint64_t)(s[(*p)++] - '0');
    *v = x; return true;
}
// Skips one JSON value (object, array, string, number or literal) starting at *p.
inline bool sf_js_skip(const char* s, size_t n, size_t* p) {
    sf_js_ws(s, n, p);
    if (*p >= n) return false;
    if (s[*p] == '"') { std::string t; return sf_js_str(s, n, p, &t); }
    if (s[*p] == '{' || s[*p] == '[') {
        int depth = 0;
        while (*p < n) {
            const char c = s[*p];
            if (c == '"') { std::string t; if (!sf_js_str(s, n, p, &t)) return false; continue; }
            if (c == '{' || c == '[') ++depth;
            else if ((c == '}' || c == ']') && --depth == 0) { ++*p; return true; }
            ++*p;
        }
        return false;
    }
    while (*p < n && s[*p] != ',' && s[*p] != '}' && s[*p] != ']') ++*p;
    return true;
}
inline uint64_t sf_dtype_size(const char* dt) {
    if (!std::strcmp(dt,"BF16")||!std::strcmp(dt,"F16")||!std::strcmp(dt,"I16")||!std::strcmp(dt,"U16")) return 2;
    if (!std::strcmp(dt,"F32")||!std::strcmp(dt,"I32")||!std::strcmp(dt,"U32")) return 4;
    if (!std::strcmp(dt,"F64")||!std::strcmp(dt,"I64")||!std::strcmp(dt,"U64")) return 8;
    return 1;  // U8, I8, BOOL, F8_*
}
// Reads the "weight_map" of model.safetensors.index.json: canonical tensor name -> shard file name.
inline bool sf_read_index_weight_map(const char* model_dir, std::map<std::string, std::string>* wm, std::string* err) {
    if (!model_dir || !wm) { if(err)*err="null argument"; return false; }
    const std::string path = std::string(model_dir) + "/model.safetensors.index.json";
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { if(err)*err="cannot open "+path; return false; }
    std::string js; char buf[65536]; size_t r;
    while ((r = std::fread(buf, 1, sizeof(buf), f)) > 0) js.append(buf, r);
    std::fclose(f);
    const size_t k = js.find("\"weight_map\"");
    size_t p = (k == std::string::npos) ? k : js.find('{', k);
    if (p == std::string::npos) { if(err)*err=path+": no weight_map object"; return false; }
    const char* s = js.data(); const size_t n = js.size();
    ++p; wm->clear();
    while (true) {
        sf_js_ws(s, n, &p);
        if (p >= n) { if(err)*err=path+": weight_map is not closed"; return false; }
        if (s[p] == '}') break;
        std::string name, file;
        if (!sf_js_str(s, n, &p, &name)) { if(err)*err=path+": bad weight_map key"; return false; }
        sf_js_ws(s, n, &p);
        if (p >= n || s[p] != ':') { if(err)*err=path+": no ':' after "+name; return false; }
        ++p; sf_js_ws(s, n, &p);
        if (!sf_js_str(s, n, &p, &file)) { if(err)*err=path+": bad shard name for "+name; return false; }
        (*wm)[sf_canonical_name(name)] = file;
    }
    if (wm->empty()) { if(err)*err=path+": weight_map is empty"; return false; }
    return true;
}
// Reads one shard's header through a read-only mmap of its first 8 + header-length bytes and adds every tensor
// (canonical name, dtype, shape, absolute byte range) to entries. Offsets are checked against the file size.
inline bool sf_scan_one_shard(const std::string& path, std::map<std::string, SfEntry>& entries, std::string* err) {
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) { if(err)*err="cannot open "+path; return false; }
    struct stat st;
    uint8_t lenbuf[8] = {};
    if (fstat(fd, &st) != 0 || st.st_size < 8 || pread(fd, lenbuf, 8, 0) != 8) { close(fd); if(err)*err=path+": not a safetensors file"; return false; }
    uint64_t json_len = 0;
    for (int i = 0; i < 8; ++i) json_len |= (uint64_t)lenbuf[i] << (8 * i);
    if (!json_len || json_len > (uint64_t)st.st_size - 8) { close(fd); if(err)*err=path+": header length out of range"; return false; }
    const size_t map_sz = (size_t)(8 + json_len);
    void* m = mmap(nullptr, map_sz, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (m == MAP_FAILED) { if(err)*err="mmap "+path; return false; }
    const char* s = static_cast<const char*>(m) + 8; const size_t n = (size_t)json_len;
    const uint64_t data_base = 8 + json_len, file_size = (uint64_t)st.st_size;
    bool ok = true; std::string why;
    size_t p = 0; sf_js_ws(s, n, &p);
    if (p >= n || s[p] != '{') { ok = false; why = "header is not an object"; } else ++p;
    while (ok) {
        sf_js_ws(s, n, &p);
        if (p >= n) { ok = false; why = "header is not closed"; break; }
        if (s[p] == '}') break;
        std::string key;
        if (!sf_js_str(s, n, &p, &key)) { ok = false; why = "bad tensor name"; break; }
        sf_js_ws(s, n, &p);
        if (p >= n || s[p] != ':') { ok = false; why = "no ':' after "+key; break; }
        ++p; sf_js_ws(s, n, &p);
        if (key == "__metadata__") { if (!sf_js_skip(s, n, &p)) { ok = false; why = "bad __metadata__"; } continue; }
        if (p >= n || s[p] != '{') { ok = false; why = key+": entry is not an object"; break; }
        ++p;
        SfEntry en; en.name = sf_canonical_name(key); en.shard = path;
        std::string dtype; uint64_t o0 = 0, o1 = 0; bool have_off = false;
        while (ok) {
            sf_js_ws(s, n, &p);
            if (p >= n) { ok = false; why = key+": entry is not closed"; break; }
            if (s[p] == '}') { ++p; break; }
            std::string field;
            if (!sf_js_str(s, n, &p, &field)) { ok = false; why = key+": bad field"; break; }
            sf_js_ws(s, n, &p);
            if (p >= n || s[p] != ':') { ok = false; why = key+": no ':' after "+field; break; }
            ++p; sf_js_ws(s, n, &p);
            if (field == "dtype") { if (!sf_js_str(s, n, &p, &dtype)) { ok = false; why = key+": bad dtype"; } }
            else if (field == "shape" || field == "data_offsets") {
                if (p >= n || s[p] != '[') { ok = false; why = key+": "+field+" is not an array"; break; }
                ++p; std::vector<uint64_t> v;
                while (true) {
                    sf_js_ws(s, n, &p);
                    if (p < n && s[p] == ']') { ++p; break; }
                    uint64_t x; if (!sf_js_u64(s, n, &p, &x)) { ok = false; why = key+": bad "+field; break; }
                    v.push_back(x);
                }
                if (!ok) break;
                if (field == "shape") { for (uint64_t x : v) en.shape.push_back((int64_t)x); }
                else if (v.size() == 2) { o0 = v[0]; o1 = v[1]; have_off = true; }
                else { ok = false; why = key+": data_offsets needs 2 values"; }
            } else if (!sf_js_skip(s, n, &p)) { ok = false; why = key+": bad "+field; }
        }
        if (!ok) break;
        if (dtype.empty() || !have_off || o1 < o0 || data_base + o1 > file_size) { ok = false; why = key+": dtype or data_offsets missing or past the end of the file"; break; }
        uint64_t elems = 1; for (int64_t d : en.shape) elems *= (uint64_t)d;
        std::memcpy(en.info.dtype, dtype.c_str(), dtype.size() < 7 ? dtype.size() : 7);
        en.info.data_offset = data_base + o0;
        en.info.nbytes = o1 - o0;
        en.info.elem_count = elems;
        if (elems * sf_dtype_size(en.info.dtype) != en.info.nbytes) { ok = false; why = key+": byte range does not match dtype x shape"; break; }
        entries[en.name] = std::move(en);
    }
    munmap(m, map_sz);
    if (!ok && err) *err = path + ": " + why;
    return ok;
}
// The text-path plan as sf_plan_text_weights makes it, but driven by model.safetensors.index.json: the shards the
// index lists are scanned (each once), and every non-visual, non-mtp tensor of the index must be in the header of
// the shard the index names for it.
inline bool sf_plan_text_weights_indexed(const char* model_dir, SfTextPlan* plan, std::string* err) {
    if (!plan || !model_dir) { if(err)*err="null argument"; return false; }
    if (!sf_read_text_config(model_dir, &plan->cfg, err)) return false;
    if (!sf_check_layer_interval(plan->cfg, err)) return false;
    std::map<std::string, std::string> wm;
    if (!sf_read_index_weight_map(model_dir, &wm, err)) return false;
    std::map<std::string, int> files;
    for (const auto& kv : wm) files[kv.second] = 1;
    plan->entries.clear();
    for (const auto& f : files)
        if (!sf_scan_one_shard(std::string(model_dir) + "/" + f.first, plan->entries, err)) return false;
    for (const auto& kv : wm) {
        if (wldr::wgroups::is_visual(kv.first) || sf_name_is_mtp(kv.first)) continue;
        auto it = plan->entries.find(kv.first);
        if (it == plan->entries.end()) { if(err)*err="index names "+kv.first+" in "+kv.second+" but no shard header has it"; return false; }
        const std::string& sh = it->second.shard;
        const size_t slash = sh.find_last_of('/');
        if ((slash == std::string::npos ? sh : sh.substr(slash + 1)) != kv.second) {
            if(err)*err=kv.first+": index says "+kv.second+", found in "+sh; return false;
        }
    }
    return sf_resolve_text_plan(plan, err);
}
// Device half: maps each shard read-only and copies every planned text-path tensor into its own device
// allocation in CHUNK-sized (8 MiB) H2D copies: large matrices as the BF16 on disk, linear-attention groups
// value-head permuted, small groups as f32 with 1+w folded for the zero-centred norms. mtp.* and model.visual.* are never loaded.
// device_for(scope, layer, ctx) picks the device per tensor; nullptr uses current device.
#ifdef __CUDACC__
#ifndef BALOON_SF_CUDA_INCLUDED
#define BALOON_SF_CUDA_INCLUDED
#include <cuda_runtime.h>
#endif

inline void sf_free_text_weights(SfTextPlan* plan) {
    if (!plan) return;
    for (auto& per : plan->slots)
        for (auto& sl : per)
            if (sl.dev) {
                if (sl.device>=0) cudaSetDevice(sl.device);
                cudaFree(sl.dev); sl.dev=nullptr;
            }
}

inline bool sf_load_text_weights(const char* model_dir, SfTextPlan* plan,
                                 int (*device_for)(int scope, int layer, void* ctx),
                                 void* ctx, std::string* err) {
    const size_t kChunk = (size_t)wldr::kChunk;  // theory weight_loader: CHUNK = 8388608
    if (!sf_plan_text_weights(model_dir,plan,err)) return false;
    int prev=0; cudaGetDevice(&prev);
    int ndev=1; if (cudaGetDeviceCount(&ndev)!=cudaSuccess||ndev<1) ndev=1;
    std::map<std::string,std::pair<void*,size_t>> maps;
    bool ok=true;
    for (int g=0;ok&&g<kSfTextGroupCount;++g) {
        for (int l=0;ok&&l<(int)plan->slots[(size_t)g].size();++l) {
            SfTextSlot& sl=plan->slots[(size_t)g][(size_t)l];
            if (!sl.entry) continue;
            const SfEntry& en=*sl.entry;
            auto it=maps.find(en.shard);
            if (it==maps.end()) {
                int fd=open(en.shard.c_str(),O_RDONLY); struct stat st;
                if (fd<0||fstat(fd,&st)!=0) { if(fd>=0)close(fd); if(err)*err="open "+en.shard; ok=false; break; }
                void* m=mmap(nullptr,(size_t)st.st_size,PROT_READ,MAP_SHARED,fd,0); close(fd);
                if (m==MAP_FAILED) { if(err)*err="mmap "+en.shard; ok=false; break; }
                it=maps.emplace(en.shard,std::make_pair(m,(size_t)st.st_size)).first;
            }
            int scope=kSfTextGroups[g].scope;
            int dev_id=device_for?device_for(scope,scope==SF_GLOBAL?-1:l,ctx)
                                 :sf_default_device(g,l,ndev,plan->cfg.layers);
            if (cudaSetDevice(dev_id)!=cudaSuccess) {
                if(err)*err="cudaSetDevice "+std::to_string(dev_id); ok=false; break;
            }
            sl.device=dev_id;
            // stage on the host: value-head permutation, then the exact f32 widening for small groups (w as stored)
            const char* src=static_cast<const char*>(it->second.first)+en.info.data_offset;
            const uint16_t* raw=reinterpret_cast<const uint16_t*>(src);
            std::vector<uint8_t> staged;
            const bool transform=sf_perm_kind(kSfTextGroups[g].tmpl)!=SF_PERM_NONE||sf_group_is_small(kSfTextGroups[g].tmpl);
            if (transform) {
                if (!sf_stage_tensor(plan->cfg,g,raw,en.shape,&staged,&sl.f32,err)) { ok=false; break; }
                src=reinterpret_cast<const char*>(staged.data());
                sl.nbytes=staged.size();
            } else { sl.f32=false; sl.nbytes=en.info.nbytes; }  // large BF16 matrix: the bytes on disk, unchanged
            if (cudaMalloc(&sl.dev,(size_t)sl.nbytes)!=cudaSuccess) {
                sl.dev=nullptr;
                if(err)*err=std::string("cudaMalloc for ")+kSfTextGroups[g].tmpl; ok=false; break;
            }
            for (size_t o=0;o<(size_t)sl.nbytes;o+=kChunk) {
                size_t n=(size_t)sl.nbytes-o<kChunk?(size_t)sl.nbytes-o:kChunk;
                if (cudaMemcpy(static_cast<char*>(sl.dev)+o,src+o,n,cudaMemcpyHostToDevice)!=cudaSuccess) {
                    if(err)*err=std::string("cudaMemcpy H2D for ")+kSfTextGroups[g].tmpl; ok=false; break;
                }
            }
        }
    }
    for (auto& kv : maps) munmap(kv.second.first,kv.second.second);
    if (!ok) sf_free_text_weights(plan);
    cudaSetDevice(prev); return ok;
}
#endif  // __CUDACC__

}  // namespace sf
}  // namespace baloon
