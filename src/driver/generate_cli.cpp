// generate_cli.cpp - entry point of the `generate` driver.  Built with BALOON_HAS_REAL_MODEL it runs the real model
// (weights part + forward part of src/model, checkpoint --model or /tmp/model) and never the synthetic backend; built
// without it, the decode loop runs on the deterministic synthetic backend.  Exit codes: 0 ok, 1 run failed, 2 usage error.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>

#include "baloon/generate_cli.hpp"
#include "baloon/generate_driver.hpp"
#include "baloon/generate_options.hpp"
#ifdef BALOON_HAS_REAL_MODEL
#include "baloon/generate_model.hpp"
#include "baloon/model_weights.hpp"
#endif

using namespace baloon::gencli;

// mem_mark: snapshot of host RSS (resident set size) at a given point, in KiB; returns 0 when /proc is unreadable.
static int64_t mem_mark() {
    int64_t rss = 0;
    FILE* f = std::fopen("/proc/self/status", "r");
    if (!f) return 0;
    char buf[256];
    while (std::fgets(buf, sizeof(buf), f)) {
        if (std::strncmp(buf, "VmRSS:", 6) == 0) { rss = std::atoll(buf + 6); break; }
    }
    std::fclose(f);
    return rss;
}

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
#ifdef BALOON_HAS_REAL_MODEL
    // Real model backend: teacher-forced prompt then max_new greedy steps.
    if (o.serve) { std::fprintf(stderr, "error: --serve runs the synthetic backend; not available in the real-model build\n"); return 2; }
    if (o.model.empty()) o.model = default_model_dir();
    {
        const int64_t np = (int64_t)o.prompt.size();
        if (np < 1) { std::fprintf(stderr, "error: --prompt-ids required with --model\n"); return 2; }
        // The parsed prompt ids and token count: prompt + max_new must fit the context, and every position the forward
        // part is called with (an int) must fit int32 with the 8-cell margin.
        const baloon::gen_opts::Opts go{(uint64_t)np, (uint64_t)o.max_new, (uint64_t)o.max_context};
        if (!baloon::gen_opts::valid_opts(go)) {
            std::fprintf(stderr, "error: prompt does not fit: need 0 < prompt <= max-context - max-new, max-context <= 2^31-9\n");
            return 2;
        }
        // The weights part: config.json and every safetensors header must hold each text-path tensor group the backend
        // is compiled for, and the directory must have safetensors shards; then init() maps those groups to device memory.
        if (!baloon::genmodel::verify_config(o.model)) {
            std::fprintf(stderr, "error: %s (config.json / safetensors headers) is not the checkpoint this backend runs\n",
                         o.model.c_str());
            return 1;
        }
        // Every prompt id is an embedding row of the checkpoint: refuse ids outside [0, vocab_size) of its config.json
        // before the forward part gathers them.
        const int64_t vocab = config_vocab_size(o.model);
        if (vocab < 1) { std::fprintf(stderr, "error: no vocab_size in %s/config.json\n", o.model.c_str()); return 1; }
        if (const int64_t bi = first_bad_id(o.prompt, vocab); bi >= 0) {
            std::fprintf(stderr, "error: prompt id %lld at index %lld is outside [0, %lld)\n", (long long)o.prompt[(size_t)bi],
                         (long long)bi, (long long)vocab);
            return 2;
        }
        const int nfiles = baloon::genmodel::weight_file_count(o.model);
        if (nfiles < 1) { std::fprintf(stderr, "error: no .safetensors files in %s\n", o.model.c_str()); return 1; }
        std::fprintf(stderr, "model: %s (%d safetensors file(s))\n", o.model.c_str(), nfiles);
        baloon::genmodel::init(o.model, (int)o.max_context);
        baloon::genmodel::reset();
        baloon::genmodel::diag_from((int)np - 1);   // the steps whose outputs are the generated tokens
        // The forward part, once per prompt token and then once per generated token.
        auto fwd = [](int tok, int pos) { return (int64_t)baloon::genmodel::step(tok, pos); };
        int64_t bad = -1, first = -1;
        const auto tp0 = Clock::now();
        if (!baloon::gdrv::prompt_pass(fwd, o.prompt, first, &bad)) {
            std::fprintf(stderr, "error: forward step failed (non-finite logits) at prompt position %lld\n", (long long)bad);
            return 1;
        }
        const double t_pre = std::chrono::duration<double>(Clock::now() - tp0).count();
        std::vector<int64_t> gen;
        const auto td0 = Clock::now();
        if (!baloon::gdrv::decode_pass(fwd, first, np, o.max_new, gen, &bad)) {
            std::fprintf(stderr, "error: forward step failed (non-finite logits) at position %lld\n", (long long)bad);
            return 1;
        }
        const double t_dec = std::chrono::duration<double>(Clock::now() - td0).count();
        // The lines the end-to-end run reads: "prompt:" with every prompt token id the forward part was called with, then
        // "generated:" with every generated token id, space separated; the judge reruns the reference on the prompt ids.
        std::printf("prompt:");
        for (const int64_t t : o.prompt) std::printf(" %lld", (long long)t);
        std::printf("\n");
        std::printf("generated:");
        for (const int64_t t : gen) std::printf(" %lld", (long long)t);
        std::printf("\n");
        // per generated token k, in order: its step's hidden-state RMS per layer and its largest logits
        const auto& dh = baloon::genmodel::diag_hidden();
        const auto& dl = baloon::genmodel::diag_logits();
        for (size_t k = 0; k < gen.size() && k < dh.size(); ++k) std::printf("hidden: %s\n", dh[k].c_str());
        for (size_t k = 0; k < gen.size() && k < dl.size(); ++k) std::printf("logits: %s\n", dl[k].c_str());
        std::fflush(stdout);
        std::printf("prefill: %.2f tok/s\n", (double)np / t_pre);
        std::printf("decode: %.2f tok/s\n", (double)o.max_new / t_dec);
        return 0;
    }
#endif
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
