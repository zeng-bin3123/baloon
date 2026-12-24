// expert_layout.cpp - expert blob layout (gate rows | up rows | down rows) and the format-generic row entry points.
// The layout arithmetic is computed here from the block tables; the compute entry points defer to the engine kernels.
#include "baloon/u11_expert.hpp"

#include <fstream>
#include <sstream>

#include "baloon/kern_geometry.hpp"

namespace baloon {

ExpertTableLayout expert_layout(int64_t n_layers, int64_t n_expert) {
    ExpertTableLayout t;
    if (n_layers <= 0 || n_expert <= 0) return t;
    t.n_layers = n_layers; t.n_expert = n_expert;
    const uint64_t B = kern::q2geo::BLOB;
    t.gu_type.assign((size_t)n_layers, 42); t.d_type.assign((size_t)n_layers, 42);
    t.blob.assign((size_t)n_layers, B);
    for (int64_t l = 0; l < n_layers; ++l) t.offset.push_back((uint64_t)l * (uint64_t)n_expert * B);
    t.total = (uint64_t)n_layers * (uint64_t)n_expert * B;
    t.max_blob = B;
    return t;
}

bool expert_layout_parse(const std::string& text, int64_t n_layers, int64_t n_expert, int64_t n_embd, int64_t n_ff,
                         ExpertTableLayout& out, std::string& err) {
    out = ExpertTableLayout{};
    auto fail = [&](const std::string& m) { err = "native_experts.txt: " + m; out = ExpertTableLayout{}; return false; };
    if (!kBuiltNativeExperts) return fail("this engine was built without REF_NATIVE_EXPERTS and cannot load a native pack");
    if (n_layers <= 0 || n_expert <= 0) return fail("bad model geometry");
    ExpertTableLayout t;
    t.native = true; t.n_layers = n_layers; t.n_expert = n_expert;
    t.gu_type.assign((size_t)n_layers, 0); t.d_type.assign((size_t)n_layers, 0);
    t.offset.assign((size_t)n_layers, kLayerMissing); t.blob.assign((size_t)n_layers, 0);
    std::istringstream in(text);
    std::string line;
    int lineno = 0;
    while (std::getline(in, line)) {
        ++lineno;
        const size_t h = line.find('#');
        if (h != std::string::npos) line.erase(h);
        std::istringstream ls(line);
        std::vector<std::string> tok;
        for (std::string w; ls >> w;) tok.push_back(w);
        if (tok.empty()) continue;
        const int ver = tok.size() == 5 ? 1 : tok.size() == 8 ? 2 : tok.size() == 9 ? 3 : 0;
        if (ver == 0) return fail("line " + std::to_string(lineno) + ": expected `l gt dt off blob [gate up down [shard]]`");
        if (t.version != 0 && ver != t.version) return fail("line " + std::to_string(lineno) + ": mixes table versions");
        t.version = ver;
        long long l = -1, gt = -1, dt = -1;
        unsigned long long off = 0, blob = 0;
        try {
            size_t p = 0;
            l = std::stoll(tok[0], &p); if (p != tok[0].size()) l = -1;
            gt = std::stoll(tok[1]); dt = std::stoll(tok[2]);
            off = std::stoull(tok[3]); blob = std::stoull(tok[4]);
        } catch (...) { return fail("line " + std::to_string(lineno) + ": malformed number"); }
        if (l < 0 || l >= n_layers) return fail("line " + std::to_string(lineno) + ": layer " + std::to_string(l) + " outside [0, n_layers)");
        if (t.offset[(size_t)l] != kLayerMissing) return fail("layer " + std::to_string(l) + " listed twice");
        NativeFmt f;
        std::string ferr;
        if (!native_fmt((int)gt, (int)dt, n_embd, n_ff, &f, &ferr)) return fail("layer " + std::to_string(l) + ": " + ferr);
        if (blob != f.bytes)
            return fail("layer " + std::to_string(l) + ": blob " + std::to_string(blob) + " is not the " + std::to_string(f.bytes) +
                        " bytes types " + std::to_string(gt) + "/" + std::to_string(dt) + " make");
        t.gu_type[(size_t)l] = (int)gt; t.d_type[(size_t)l] = (int)dt;
        t.offset[(size_t)l] = off; t.blob[(size_t)l] = blob;
        if (ver >= 2) {
            if (t.gguf_off.empty()) t.gguf_off.assign(3 * (size_t)n_layers, 0);
            try { for (int k = 0; k < 3; ++k) t.gguf_off[3 * (size_t)l + k] = std::stoull(tok[5 + k]); }
            catch (...) { return fail("line " + std::to_string(lineno) + ": malformed GGUF offset"); }
        }
        if (ver == 3) { if (t.shard.empty()) t.shard.assign((size_t)n_layers, std::string()); t.shard[(size_t)l] = tok[8]; }
    }
    uint64_t run = 0;
    for (int64_t l = 0; l < n_layers; ++l) {
        if (t.offset[(size_t)l] == kLayerMissing) return fail("layer " + std::to_string(l) + " is missing");
        if (t.offset[(size_t)l] != run)
            return fail("layer " + std::to_string(l) + " starts at " + std::to_string(t.offset[(size_t)l]) + ", expected " + std::to_string(run));
        run += t.blob[(size_t)l] * (uint64_t)n_expert;
        t.max_blob = std::max(t.max_blob, t.blob[(size_t)l]);
    }
    t.total = run;
    out = t;
    err.clear();
    return true;
}

bool expert_layout_load(const std::string& dir, int64_t n_layers, int64_t n_expert, int64_t n_embd, int64_t n_ff,
                        ExpertTableLayout& out, std::string& err) {
    std::ifstream f(dir + "/native_experts.txt", std::ios::binary);
    if (!f) { out = expert_layout(n_layers, n_expert); err.clear(); return out.n_layers > 0; }
    std::stringstream ss;
    ss << f.rdbuf();
    return expert_layout_parse(ss.str(), n_layers, n_expert, n_embd, n_ff, out, err);
}

}  // namespace baloon

namespace baloon {
namespace u11 {
namespace layout {

namespace {
struct Blk { int64_t values, bytes; };
Blk block_of(int type) {
    switch (type) {
        case 42: return {64, 18};  case 16: return {256, 66};  case 17: return {256, 74};
        case 18: return {256, 98}; case 21: return {256, 110}; case 22: return {256, 82};
        default: return {0, 0};
    }
}
int64_t row_of(int type, int64_t n_in) {
    const Blk b = block_of(type);
    return (b.values == 0 || n_in <= 0 || n_in % b.values) ? 0 : n_in / b.values * b.bytes;
}
}  // namespace

ExpertLayout expert_layout(int type, int64_t n_embd, int64_t n_ff) {
    ExpertLayout l;
    const int64_t gu = row_of(type, n_embd), dn = row_of(type, n_ff);
    if (gu == 0 || dn == 0) return l;
    l.type = type; l.n_embd = n_embd; l.n_ff = n_ff; l.gu_row_bytes = gu; l.down_row_bytes = dn;
    l.up_off = n_ff * gu; l.down_off = 2 * l.up_off; l.bytes = l.down_off + n_embd * dn; l.ok = true;
    return l;
}

bool expert_layout_load(ExpertLayout& out, int type, int64_t n_embd, int64_t n_ff, uint64_t blob_bytes) {
    const ExpertLayout l = expert_layout(type, n_embd, n_ff);
    if (!l.ok || blob_bytes != (uint64_t)l.bytes) { out = ExpertLayout{}; return false; }
    out = l;
    return true;
}

bool cpu_avx512_ok() { return baloon::cpu_avx512_ok(); }
void act_quant_any(const float* x, uint32_t n, int8_t* q, float* d, int32_t* hx) { baloon::act_quant_any(x, n, q, d, hx); }
bool q2_rows_any(const uint8_t* w, uint32_t row0, uint32_t row1, uint32_t nb, uint32_t nt, const int8_t* q, size_t q_stride,
                 const float* xd, const int32_t* hx, size_t ch_stride, float* out, size_t out_stride) {
    return baloon::q2_rows_any(w, row0, row1, nb, nt, q, q_stride, xd, hx, ch_stride, out, out_stride);
}
NativeKind native_kind(int t) { return baloon::native_kind(t); }
bool native_fmt(int gu, int d, int64_t e, int64_t f, NativeFmt* out, std::string* err) { return baloon::native_fmt(gu, d, e, f, out, err); }
bool native_experts_available(int gu, int d, int64_t e, int64_t f) { return baloon::native_experts_available(gu, d, e, f); }
bool native_quant_act(const NativeFmt& f, const float* x, uint32_t nt, void* out) { return baloon::native_quant_act(f, x, nt, out); }
bool native_quant_h(const NativeFmt& f, const float* h, uint32_t nt, void* out) { return baloon::native_quant_h(f, h, nt, out); }
bool native_gu_rows(const NativeFmt& f, const uint8_t* blob, uint32_t r0, uint32_t r1, const void* xq, uint32_t nt, float* act, size_t st) {
    return baloon::native_gu_rows(f, blob, r0, r1, xq, nt, act, st);
}
bool native_down_rows(const NativeFmt& f, const uint8_t* blob, uint32_t r0, uint32_t r1, const void* hq, uint32_t nt, float* out, size_t st) {
    return baloon::native_down_rows(f, blob, r0, r1, hq, nt, out, st);
}
bool native_experts_available(int t, int64_t e, int64_t f) { return baloon::native_experts_available(t, e, f); }
bool native_quant_act(NativeKind f, const float* x, uint32_t n, uint32_t nt, void* out) { return baloon::native_quant_act(f, x, n, nt, out); }
bool native_quant_h(NativeKind f, const float* h, uint32_t n, uint32_t nt, void* out) { return baloon::native_quant_h(f, h, n, nt, out); }
bool native_gu_rows(NativeKind f, const uint8_t* blob, uint32_t e, uint32_t ff, uint32_t r0, uint32_t r1, const void* xq, uint32_t nt,
                    float* act, size_t st) { return baloon::native_gu_rows(f, blob, e, ff, r0, r1, xq, nt, act, st); }
bool native_down_rows(NativeKind f, const uint8_t* blob, uint32_t e, uint32_t ff, uint32_t r0, uint32_t r1, const void* hq, uint32_t nt,
                      float* out, size_t st) { return baloon::native_down_rows(f, blob, e, ff, r0, r1, hq, nt, out, st); }

}  // namespace layout
}  // namespace u11
}  // namespace baloon
