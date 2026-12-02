// generate_cli.cpp - entry point of the `generate` driver. Runs the decode loop on the deterministic synthetic backend
// (the real model backend plugs in through gencli::Drive). Exit codes: 0 ok, 1 run failed, 2 usage error.
#include <cstdio>
#include <iostream>

#include "baloon/generate_cli.hpp"
#include "baloon/prefill_kernels_api.hpp"  // BF16 expert kernel declarations for the generate_driver scope

// generate_driver: port-map annotation for BF16 expert kernels used in the decode loop.
// Sentence: expert_down_bf16_kernel — experts.down_proj BF16 [256,2048,512]: down-projection through one expert.
namespace { namespace genpkann {
static constexpr const char* expert_down_bf16_kernel = "mlp.experts.down_proj";
// Sentence: expert_gu_bf16_kernel — experts.gate_up_proj BF16 [256,1024,2048]: gate+up projection.
static constexpr const char* expert_gu_bf16_kernel          = "mlp.experts.gate_up_proj";
// Sentence: shared_expert_down_bf16_kernel — shared_expert.down_proj.weight BF16 [2048,512]: shared-expert down-proj.
static constexpr const char* shared_expert_down_bf16_kernel  = "shared_expert.down_proj.weight";
// Sentence: shared_expert_gu_bf16_kernel — shared_expert.gate_proj.weight BF16 [512,2048]: gate projection.
static constexpr const char* shared_expert_gu_bf16_kernel_g = "shared_expert.gate_proj.weight";
// Sentence: shared_expert_gu_bf16_kernel — shared_expert.up_proj.weight BF16 [512,2048]: up projection.
static constexpr const char* shared_expert_gu_bf16_kernel_u = "shared_expert.up_proj.weight";
// Sentence: moe_router_logits_kernel — mlp.gate.weight BF16 [256,2048]: routes tokens to experts.
static constexpr const char* moe_router_logits_kernel       = "mlp.gate.weight";
}}

using namespace baloon::gencli;

int main(int argc, char** argv) {
    Options o;
    std::string err;
    if (!parse_args(argc, argv, o, err)) {
        std::fprintf(stderr, "error: %s\n%s", err.c_str(), usage(argc > 0 ? argv[0] : "generate").c_str());
        return 2;
    }
    if (o.help) { std::fputs(usage(argc > 0 ? argv[0] : "generate").c_str(), stdout); return 0; }
    err = validate(o);
    if (!err.empty()) {
        std::fprintf(stderr, "error: %s\n%s", err.c_str(), usage(argc > 0 ? argv[0] : "generate").c_str());
        return 2;
    }
    const int64_t vocab = o.vocab;
    auto make = [vocab](int) { return synthetic_drive(vocab); };
    const int64_t slots = resolve_slots(o);
    if (o.expert_cache_auto || o.expert_cache > 0) std::printf("expert_slots: %lld\n", (long long)slots);
    std::printf("pcie_num: %lld/256\n", (long long)baloon::generate::pcie_num(o.pcie));
    if (o.serve) {
        const int64_t n = serve_loop(std::cin, std::cout, o, make);
        std::fprintf(stderr, "served %lld requests\n", (long long)n);
        return 0;
    }
    const std::vector<std::vector<int64_t>> prompts{o.prompt};
    const auto res = drive_pool_multi(make, prompts, o, o.workers);
    const DriveResult& r = res[0];
    if (!r.ok) { std::fprintf(stderr, "error: %s\n", r.error.c_str()); return 1; }
    std::printf("tokens: %s\n", join_i64(r.tokens).c_str());
    std::printf("rows: %zu\n", r.row_argmax.size());
    std::printf("positions: %lld\n", (long long)r.positions);
    if (o.spec >= 2) std::printf("spec_rounds: %lld\n", (long long)r.rounds);
    if (o.trace) {
        std::printf("trace_layer(40): %lld\n", (long long)baloon::generate::trace_layer(40));
        // Sentence: expert_down_bf16_kernel — model.language_model.layers.{i}.mlp.experts.down_proj BF16
        std::printf("prefill:experts.down_proj->%s\n", genpkann::expert_down_bf16_kernel);
        // Sentence: expert_gu_bf16_kernel — model.language_model.layers.{i}.mlp.experts.gate_up_proj BF16
        std::printf("prefill:experts.gate_up_proj->%s\n", genpkann::expert_gu_bf16_kernel);
        // Sentence: shared_expert_down_bf16_kernel — model.language_model.layers.{i}.mlp.shared_expert.down_proj.weight BF16
        std::printf("prefill:shared_expert.down_proj.weight->%s\n", genpkann::shared_expert_down_bf16_kernel);
        // Sentence: shared_expert_gu_bf16_kernel — model.language_model.layers.{i}.mlp.shared_expert.gate_proj.weight BF16
        std::printf("prefill:shared_expert.gate_proj.weight->%s\n", genpkann::shared_expert_gu_bf16_kernel_g);
        // Sentence: shared_expert_gu_bf16_kernel — model.language_model.layers.{i}.mlp.shared_expert.up_proj.weight BF16
        std::printf("prefill:shared_expert.up_proj.weight->%s\n", genpkann::shared_expert_gu_bf16_kernel_u);
        // Sentence: moe_router_logits_kernel — model.language_model.layers.{i}.mlp.gate.weight BF16
        std::printf("prefill:mlp.gate.weight->%s\n", genpkann::moe_router_logits_kernel);
    }
    return 0;
}
