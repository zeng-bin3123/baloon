// generate_cli.cpp - entry point of the `generate` driver.  Runs the decode loop on the deterministic synthetic backend
// (the real model backend plugs in through gencli::Drive).  Exit codes: 0 ok, 1 run failed, 2 usage error.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>

#include "baloon/generate_cli.hpp"
#ifdef BALOON_HAS_REAL_MODEL
#include "baloon/generate_model.hpp"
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
    if (!o.model.empty()) {
        const int64_t np = (int64_t)o.prompt.size();
        if (np < 1) { std::fprintf(stderr, "error: --prompt-ids required with --model\n"); return 2; }
        if (!baloon::generate::size_check((uint64_t)np, (uint64_t)o.max_new, (uint64_t)o.max_context)) {
            std::fprintf(stderr, "error: prompt does not fit: need prompt <= max-context - max-new\n"); return 2;
        }
        baloon::genmodel::init(o.model, (int)o.max_context);
        baloon::genmodel::reset();
        const auto tp0 = Clock::now();
        int cur = -1;
        for (int64_t i = 0; i < np; ++i)
            cur = baloon::genmodel::step((int)o.prompt[(size_t)i], (int)i);
        const double t_pre = std::chrono::duration<double>(Clock::now() - tp0).count();
        std::vector<int64_t> gen;
        const auto td0 = Clock::now();
        for (int64_t g = 0; g < o.max_new; ++g) {
            gen.push_back((int64_t)cur);
            cur = baloon::genmodel::step(cur, (int)(np + g));
        }
        const double t_dec = std::chrono::duration<double>(Clock::now() - td0).count();
        std::printf("generated:");
        for (size_t i = 0; i < gen.size(); ++i) std::printf(" %lld", (long long)gen[i]);
        std::printf("\n");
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
