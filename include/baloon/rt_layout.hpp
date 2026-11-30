// rt_layout.hpp - per-layer tensor layout verification over a name -> shape index (pure host code).
// Layers with l % 4 == 3 are QSA attention layers, all others GDN. Every layer carries two norm vectors; a GDN layer
// carries ssm_in / ssm_out matrices, a QSA layer carries attn_q / attn_k / attn_v / attn_output; the other kind's
// tensors must be absent. Tensor names are "blk.<layer>.<suffix>".
#pragma once
#include <cstdint>
#include <map>
#include <string>

namespace baloon {
namespace rt {

struct TensorShape { uint64_t rows = 0, cols = 0; };         // cols == 0 marks a vector of `rows` elements
using LayoutIndex = std::map<std::string, TensorShape>;

struct LayoutGeometry {
    int n_layers = 48;
    uint64_t n_embd = 2048, n_head = 16, head_dim = 256, n_head_kv = 2;
    int qsa_period = 4;                                       // layer l is QSA iff l % qsa_period == qsa_period - 1
    bool is_qsa(int l) const { return qsa_period > 0 && l >= 0 && l % qsa_period == qsa_period - 1; }
};

struct LayerView {
    int layer = 0;
    bool qsa = false;
    std::string name(const char* suffix) const;               // "blk.<layer>.<suffix>"
};

struct Want1 { const char* suffix; uint64_t len; };           // vector of exactly len elements
struct Want2 { const char* suffix; uint64_t rows, cols; };    // matrix; a 0 dimension accepts any positive value

bool fail(std::string* why, const std::string& msg);   // stores msg, returns false
// Two inline overloads that resolve every call site in layout_check.cpp unambiguously:
//   fail(why, "literal")          → const char* overload (exact match; beats both const-string& candidates)
//   fail(why, str_a + str_b)      → string&&   overload (rvalue-ref binding beats const-ref for rvalue args)
// The const-string& declaration above is kept as-is; these overloads are strictly preferred
// for the actual argument types used in layout_check.cpp, so overload resolution never reaches
// the ambiguous pair of const-string& candidates.
inline bool fail(std::string* why, const char* msg)  { if (why) *why = msg; return false; }
inline bool fail(std::string* why, std::string&& msg) { if (why) *why = msg; return false; }
bool check_one(const LayoutIndex& idx, const LayerView& v, const Want1& w, std::string* why = nullptr);
bool check_one(const LayoutIndex& idx, const LayerView& v, const Want2& w, std::string* why = nullptr);
bool check_layer(const LayoutIndex& idx, const LayoutGeometry& g, int layer, std::string* why = nullptr);
bool check_all(const LayoutIndex& idx, const LayoutGeometry& g, std::string* why = nullptr);

}  // namespace rt
}  // namespace baloon
