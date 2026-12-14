// generate_cli.cpp - entry point of the `generate` driver. Without --model it runs the decode loop on the deterministic
// synthetic backend. Built with -DBALOON_REAL_MODEL (the integration build links every .cu of src/model and src/cu),
// `--model DIR` runs the real-model backend on the HF safetensors checkpoint in DIR through the init/prefill/decode entry
// points of include/baloon/model_layers.hpp, picks every next token on the device with sampler_greedy_kernel
// (kern::sample_tokens, temperature 0) over the lm_head logits, and prints the `generated:` token ids and the rates.
// Exit codes: 0 ok, 1 run failed, 2 usage error, 3 --model given to a build without the real backend, 4 non-finite logits.
#include <cstdio>
#include <iostream>

#include "baloon/generate_cli.hpp"
#include "baloon/generate_driver.hpp"
#include "baloon/generate_options.hpp"

#if defined(BALOON_REAL_MODEL)
#include <cuda_runtime.h>

#include "baloon/kern_cuda_misc.hpp"
#include "baloon/model_layers.hpp"
#endif

using namespace baloon::gencli;

#if defined(BALOON_REAL_MODEL)
namespace {

#define GC_CK(x)                                                                                              \
    do {                                                                                                      \
        const cudaError_t e_ = (x);                                                                           \
        if (e_ != cudaSuccess) { std::fprintf(stderr, "error: %s: %s\n", #x, cudaGetErrorString(e_)); return 1; } \
    } while (0)

// Greedy pick of one logits row that already sits on the device: sampler_greedy_kernel writes the argmax (ties -> lowest
// index, NaN -> -inf) to out_dev; the chosen logit is read back so an all-non-finite row is reported, not sampled as 0.
int greedy_pick(const float* logits_dev, int vocab, float* ws_dev, int32_t* out_dev, int32_t& tok) {
    baloon::kern::SamplerParams p;
    p.temperature = 0.f;   // <= 0 selects sampler_greedy_kernel
    p.repeat_penalty = 1.f;
    p.presence_penalty = 0.f;
    p.frequency_penalty = 0.f;
    p.last_n = 0;          // no history window: plain argmax of the lm_head logits
    GC_CK(baloon::kern::sample_tokens(logits_dev, 1, vocab, nullptr, 0, nullptr, p, 0, 0, ws_dev, out_dev, 0));
    GC_CK(cudaMemcpy(&tok, out_dev, sizeof(int32_t), cudaMemcpyDeviceToHost));
    if (tok < 0 || tok >= vocab) { std::fprintf(stderr, "error: sampler returned token %d outside [0, %d)\n", tok, vocab); return 1; }
    float v = 0.f;
    GC_CK(cudaMemcpy(&v, logits_dev + tok, sizeof(float), cudaMemcpyDeviceToHost));
    if (!std::isfinite(v)) { std::fprintf(stderr, "error: non-finite logits row (picked %d, value %f)\n", tok, v); return 4; }
    return 0;
}

// Prefill the whole prompt, then max_new - 1 single-token decode steps; every token is chosen by greedy_pick.
int run_real_model(const Options& o) {
    namespace mdl = baloon::model;
    const int64_t np = (int64_t)o.prompt.size();
    const int ctx = (int)std::max<int64_t>(o.max_context, baloon::gdrv::model_context(np, o.max_new));
    std::vector<int> gpus;
    for (int64_t g : o.gpus) gpus.push_back((int)g);

    const auto t_load = Clock::now();
    std::string err;
    if (!mdl::init(o.model, ctx, gpus, err)) { std::fprintf(stderr, "error: model init: %s\n", err.c_str()); return 1; }
    std::fprintf(stderr, "load: %.1f s\n", std::chrono::duration<double>(Clock::now() - t_load).count());
    const int vocab = mdl::vocab();
    if (vocab < 2) { std::fprintf(stderr, "error: model reports vocab %d\n", vocab); return 1; }
    for (int64_t t : o.prompt) if (t >= vocab) { std::fprintf(stderr, "error: prompt id %lld >= vocab %d\n", (long long)t, vocab); return 2; }

    GC_CK(cudaSetDevice(mdl::logits_device()));
    float* ws = nullptr;
    int32_t* out = nullptr;
    GC_CK(cudaMalloc((void**)&ws, (size_t)vocab * sizeof(float)));
    GC_CK(cudaMalloc((void**)&out, sizeof(int32_t)));

    std::vector<int32_t> prompt32(o.prompt.begin(), o.prompt.end());
    std::vector<int64_t> gen;
    gen.reserve((size_t)o.max_new);

    const auto t0 = Clock::now();
    const float* lg = mdl::prefill(prompt32.data(), (int)np);
    if (!lg) { std::fprintf(stderr, "error: model prefill failed\n"); return 1; }
    GC_CK(cudaSetDevice(mdl::logits_device()));
    int32_t cur = 0;
    if (int rc = greedy_pick(lg, vocab, ws, out, cur)) return rc;
    const double t_pre = std::chrono::duration<double>(Clock::now() - t0).count();
    gen.push_back(cur);

    const uint64_t steps = baloon::gen_opts::decode_steps((uint64_t)o.max_new);
    const auto t1 = Clock::now();
    for (uint64_t k = 0; k < steps; ++k) {
        const int pos = (int)baloon::gen_opts::decode_position((uint64_t)np, k);
        lg = mdl::decode(cur, pos);  // model_layers.hpp: decode(token, pos) runs one token at position np + k
        if (!lg) { std::fprintf(stderr, "error: model decode failed at position %d\n", pos); return 1; }
        GC_CK(cudaSetDevice(mdl::logits_device()));
        if (int rc = greedy_pick(lg, vocab, ws, out, cur)) return rc;
        gen.push_back(cur);
    }
    const double t_dec = std::chrono::duration<double>(Clock::now() - t1).count();

    GC_CK(cudaFree(ws));
    GC_CK(cudaFree(out));
    mdl::shutdown();  // model_layers.hpp: frees the device memory of the model

    std::printf("prompt:");
    for (int64_t t : o.prompt) std::printf(" %lld", (long long)t);
    std::printf("\ngenerated:");
    for (int64_t t : gen) std::printf(" %lld", (long long)t);
    std::printf("\n");
    std::printf("prefill: %.2f tok/s\n", baloon::gdrv::tok_per_s(np, t_pre));
    std::printf("decode: %.2f tok/s\n", baloon::gdrv::tok_per_s((int64_t)steps, t_dec));
    return 0;
}

}  // namespace
#endif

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
    if (!o.model.empty()) {
#if defined(BALOON_REAL_MODEL)
        return run_real_model(o);
#else
        std::fprintf(stderr, "error: --model needs the real-model build (-DBALOON_REAL_MODEL with src/model linked)\n");
        return 3;
#endif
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
    if (o.trace) std::printf("trace_layer(48): %lld\n", (long long)baloon::generate::trace_layer(48));
    return 0;
}
