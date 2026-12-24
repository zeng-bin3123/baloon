// test_layout.cpp - unit u24612d87cf, ModelLayoutGeometry theory on the host: the default geometry and what follows from
// it, the QSA/GDN split from qsa_interval, blk.<layer>.<suffix> names and LayerView::get, the foreign-tensor rules, the
// first mismatch reported by name / found shape / required shape, and check_all's exactly-12-QSA rule.
#include <cstdio>
#include <string>
#include "baloon/core_layout.hpp"
#include "baloon/rt_layout.hpp"
static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)
using namespace baloon;

static rt::LayoutIndex good(const rt::LayoutGeometry& g) {
    rt::LayoutIndex idx;
    for (int l = 0; l < g.n_layers; ++l) {
        rt::LayerView v; v.layer = l; v.qsa = g.is_qsa(l);
        idx[v.name("attn_norm")] = {g.n_embd, 0}; idx[v.name("ffn_norm")] = {g.n_embd, 0};
        if (v.qsa) {
            idx[v.name("attn_q")] = {g.n_head * g.head_dim, g.n_embd};
            idx[v.name("attn_k")] = {g.n_head_kv * g.head_dim, g.n_embd};
            idx[v.name("attn_v")] = {g.n_head_kv * g.head_dim, g.n_embd};
            idx[v.name("attn_output")] = {g.n_embd, g.n_head * g.head_dim};
        } else { idx[v.name("ssm_in")] = {10240, g.n_embd}; idx[v.name("ssm_out")] = {g.n_embd, 6144}; }
    }
    return idx;
}

int main() {
    // defaults and derived geometry
    core::ModelGeometry m;
    CHECK(m.n_embd == 2560 && m.n_layers == 48 && m.qsa_interval == 4);
    CHECK(m.gdn_s == 128 && m.gdn_k_heads == 16 && m.gdn_v_heads == 48 && m.d_conv == 4 && m.conv_channels() == 10240 && m.value_dim() == 6144);
    CHECK(m.n_head == 24 && m.n_head_kv == 2 && m.head_dim == 256 && m.indexer_heads == 4 && m.indexer_key_dim == 128);
    CHECK(m.hc == 4 && m.hc_lr == 320 && m.n_expert == 512 && m.n_ff == 640);
    CHECK(m.hc_dim() == 10240 && m.n_qsa_layers() == 12 && m.n_gdn_layers() == 36);
    CHECK(m.indexer_cache_floats_per_token() == 128 && m.indexer_cache_floats_per_token() * m.indexer_heads == 512);   // one shared head, not 4
    int qsa = 0;
    for (int l = 0; l < m.n_layers; ++l) { const bool q = core::is_qsa_layer(m, l); CHECK(q == (l % 4 == 3)); qsa += q; }
    CHECK(qsa == 12 && core::is_qsa_layer(m, 3) && core::is_qsa_layer(m, 47) && !core::is_qsa_layer(m, 0));
    // names, get, check_layer / check_all on the tensor index
    rt::LayoutGeometry g;
    CHECK(g.n_embd == 2560 && g.n_head == 24 && g.required_qsa == 12);
    rt::LayoutIndex idx = good(g);
    std::string why;
    CHECK(rt::check_all(idx, g, &why));
    rt::LayerView v7; v7.layer = 7; v7.qsa = true;
    CHECK(v7.name("attn_q") == "blk.7.attn_q");
    const rt::TensorShape* q = v7.get(idx, "attn_q");
    CHECK(q && q->rows == 24 * 256 && q->cols == 2560 && v7.get(idx, "ssm_in") == nullptr);
    { auto x = idx; x["blk.2.attn_q"] = {1, 1}; CHECK(!rt::check_all(x, g, &why) && why.find("GDN layer carries blk.2.attn_q") != std::string::npos); }
    { auto x = idx; x["blk.3.attn_qkv"] = {1, 1}; CHECK(!rt::check_all(x, g, &why) && why.find("QSA layer carries blk.3.attn_qkv") != std::string::npos); }
    { auto x = idx; x["blk.11.attn_k"] = {256, 2560};   // the first mismatch, by name, found shape and required shape
      CHECK(!rt::check_all(x, g, &why) && why == "blk.11.attn_k has wrong row count: found (256x2560), required (512x2560)"); }
    { auto x = idx; x["blk.0.attn_norm"] = {2048, 0};
      CHECK(!rt::check_layer(x, g, 0, &why) && why == "blk.0.attn_norm has wrong length: found (2048), required (2560)"); }
    { auto x = idx; x["blk.1.ffn_norm"] = {2560, 2}; x["blk.9.ffn_norm"] = {1, 0};    // reports the first one only
      CHECK(!rt::check_all(x, g, &why) && why.rfind("blk.1.ffn_norm must be a vector", 0) == 0); }
    { rt::LayoutGeometry s = g; s.n_layers = 44; auto x = good(s);                    // 11 QSA layers
      CHECK(!rt::check_all(x, s, &why) && why == "expected exactly 12 QSA layers, found 11"); }
    if (fails) { std::printf("LAYOUT TESTS FAILED (%d)\n", fails); return 1; }
    std::printf("LAYOUT TESTS PASSED\n");
    return 0;
}
