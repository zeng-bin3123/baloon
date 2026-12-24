// core_layout.hpp - model geometry and per-layer views (host model). The 48-layer pattern puts QSA at l % 4 == 3, so
// 36 GDN + 12 QSA; each layer owns one dense index within its own kind (gdn_point_at / qsa_point_at).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "baloon/core_graph.hpp"
#include "baloon/core_session.hpp"

namespace baloon {
namespace core {

// The geometry every kernel contract depends on (ModelLayoutGeometry theory).
struct ModelGeometry {
    uint64_t n_embd = 2560;
    int n_layers = 48, qsa_interval = 4;
    // GDN: S 128, 16 key heads, 48 value heads, d_conv 4
    uint64_t gdn_s = 128, gdn_k_heads = 16, gdn_v_heads = 48, d_conv = 4;
    // QSA: 24 heads, 2 kv heads, head_dim 256; the indexer has 4 query heads of key dim 128 and ONE shared key head
    uint64_t n_head = 24, n_head_kv = 2, head_dim = 256, indexer_heads = 4, indexer_key_dim = 128;
    // gated residual: hc 4 streams, low rank 320; MoE: 512 experts, n_ff 640
    uint64_t hc = 4, hc_lr = 320, n_expert = 512, n_ff = 640;
    uint64_t conv_channels() const { return 2 * gdn_s * gdn_k_heads + gdn_s * gdn_v_heads; }   // 10240
    uint64_t value_dim() const { return gdn_s * gdn_v_heads; }                                  // 6144
    uint64_t hc_dim() const { return hc * n_embd; }
    // The indexer caches one shared key head; sizing it from the 4 query heads would overstate it 4x.
    uint64_t indexer_cache_floats_per_token() const { return indexer_key_dim; }
    int n_qsa_layers() const { return qsa_interval > 0 ? n_layers / qsa_interval : 0; }
    int n_gdn_layers() const { return n_layers - n_qsa_layers(); }
    // l is a QSA layer iff l % qsa_interval == qsa_interval - 1: layers 3, 7, ..., 47.
    bool is_qsa_layer(int l) const { return qsa_interval > 0 && l >= 0 && l % qsa_interval == qsa_interval - 1; }
    int n_qsa() const { return n_qsa_layers(); }
    int n_gdn() const { return n_gdn_layers(); }
};
inline bool is_qsa_layer(const ModelGeometry& g, int l) { return g.is_qsa_layer(l); }
static_assert(2 * 128 * 16 + 128 * 48 == 10240 && 128 * 48 == 6144, "GDN conv channels / value dim");

struct LayerView {
    int layer = 0;
    LayerType type = LayerType::Gdn;
    int point = -1;                 // index among layers of the same kind
    uint64_t state_floats = 0;      // recurrent state floats (GDN only)
};

inline LayerView layer_view(const ModelGeometry&, int l) {
    LayerView v; v.layer = l; v.type = layer_type_of(l);
    v.point = v.type == LayerType::Qsa ? qsa_point_at(l) : gdn_point_at(l);
    v.state_floats = v.type == LayerType::Gdn ? gdn_state_floats() : 0;
    return v;
}

// One layer is consistent when it lies in range, its point index is valid and of its own kind, and the attention shapes
// of a QSA layer are valid. `why` receives a reason on failure.
inline bool check_layer(const ModelGeometry& g, int l, std::string* why = nullptr) {
    auto fail = [&](const char* m) { if (why) *why = m; return false; };
    if (l < 0 || l >= g.n_layers) return fail("layer out of range");
    const LayerView v = layer_view(g, l);
    if (v.point < 0) return fail("no point index");
    if (v.type == LayerType::Qsa) {
        if (gdn_point_at(l) != -1) return fail("QSA layer has a GDN index");
        if (!qsa_shapes(g.n_head, g.head_dim, g.n_head_kv).ok) return fail("bad attention shapes");
    } else if (qsa_point_at(l) != -1) return fail("GDN layer has a QSA index");
    return true;
}

// Whole model: every layer valid, point indices dense and unique per kind, kind counts add up.
inline bool check_all(const ModelGeometry& g, std::string* why = nullptr) {
    if (g.n_layers <= 0) { if (why) *why = "no layers"; return false; }
    std::vector<int> seen_g, seen_q;
    for (int l = 0; l < g.n_layers; ++l) {
        if (!check_layer(g, l, why)) return false;
        const LayerView v = layer_view(g, l);
        auto& s = v.type == LayerType::Qsa ? seen_q : seen_g;
        if (v.point != (int)s.size()) { if (why) *why = "points not dense"; return false; }
        s.push_back(v.point);
    }
    if ((int)seen_g.size() != g.n_gdn() || (int)seen_q.size() != g.n_qsa()) { if (why) *why = "kind counts"; return false; }
    if (seen_q.size() != 12) { if (why) *why = "expected exactly 12 QSA layers"; return false; }
    return true;
}

}  // namespace core
}  // namespace baloon
