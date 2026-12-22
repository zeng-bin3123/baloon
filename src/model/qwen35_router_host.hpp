// qwen35_router_host.hpp - the implementation's expert selection, replicated on the host.
// Qwen3_5MoeTopKRouter: probs = softmax(bf16 logits, dtype=float); top = torch.topk(probs, k); top /= top.sum(); bf16.
// torch's CPU topk (ATen/native/TopKImpl.h, topk_impl_loop) fills (value, index) pairs in index order and, since
// k * 64 > n_expert (8 * 64 > 256), runs std::nth_element(begin, begin + k - 1, end, greater) and then
// std::sort(begin, begin + k - 1, greater). Equal bf16 logits give equal probabilities, so which tied experts are kept is
// decided by the libstdc++ introselect, not by "lowest index" (router_top10_kernel's rule). softmax is monotonic, so running
// the same comparisons on the bf16 logits keeps exactly the experts torch keeps, in torch's order.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace baloon {
namespace qwen35 {

// logits: n bf16-valued floats. Writes k expert ids (torch's output order) and their renormalised weights (f32; the caller's
// bf16 rounding follows). Returns false on bad sizes.
inline bool torch_topk_route(const float* logits, int n, int k, int32_t* ids, float* weights) {
    if (!logits || !ids || !weights || n <= 0 || k <= 0 || k > n) return false;
    using elem_t = std::pair<float, int64_t>;
    const auto greater = [](const elem_t& x, const elem_t& y) -> bool {
        return ((std::isnan(x.first) && !std::isnan(y.first)) || (x.first > y.first));
    };
    std::vector<elem_t> q((size_t)n);
    for (int j = 0; j < n; ++j) q[(size_t)j] = elem_t(logits[j], j);
    if ((int64_t)k * 64 <= n) {
        std::partial_sort(q.begin(), q.begin() + k, q.end(), greater);
    } else {
        std::nth_element(q.begin(), q.begin() + k - 1, q.end(), greater);
        std::sort(q.begin(), q.begin() + k - 1, greater);
    }
    // softmax in f32 over all n, then the kept probabilities divided by their sum
    float m = -INFINITY;
    for (int j = 0; j < n; ++j) m = std::max(m, logits[j]);
    float sum = 0.0f;
    for (int j = 0; j < n; ++j) sum += std::exp(logits[j] - m);
    const float inv = 1.0f / sum;
    float top = 0.0f;
    for (int i = 0; i < k; ++i) {
        ids[i] = (int32_t)q[(size_t)i].second;
        weights[i] = std::exp(q[(size_t)i].first - m) * inv;
        top += weights[i];
    }
    for (int i = 0; i < k; ++i) weights[i] /= top;
    return true;
}

}  // namespace qwen35
}  // namespace baloon

