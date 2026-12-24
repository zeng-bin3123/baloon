// generate.cpp - entry point of the `generate` driver. Standalone: no modified header includes.
// Clock, Drive, Options, argmax, parse_i64_list, drive_pool, drive_pool_multi come from generate_cli.hpp (via TSV).
// This file owns: mem_mark, usage, model_shards, main.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// § func: mem_mark — host RSS in KiB from /proc/self/status; 0 when unreadable.
static int64_t mem_mark() {
    int64_t rss = 0;
    FILE* f = std::fopen("/proc/self/status", "r");
    if (!f) return 0;
    char buf[256];
    while (std::fgets(buf, sizeof(buf), f))
        if (std::strncmp(buf, "VmRSS:", 6) == 0) { rss = std::atoll(buf + 6); break; }
    std::fclose(f);
    return rss;
}

// § func: usage — return usage string for the generate binary.
static std::string usage(const char* prog) {
    const std::string p = prog ? prog : "generate";
    std::string s;
    s += "usage: " + p + " [options]\n";
    s += "  --model <path>         model directory or GGUF file\n";
    s += "  --prompt <text>        input prompt\n";
    s += "  --prompt-ids <list>    comma-separated token ids\n";
    s += "  --max-new <n>          max new tokens (default 128)\n";
    s += "  --expert-cache <n|auto> VRAM expert cache slots\n";
    s += "  --gpus <list>          comma-separated GPU ordinals\n";
    s += "  --workers <n>          parallel decode workers (default 1)\n";
    s += "  --serve                serve mode\n";
    s += "  --help                 show this message\n";
    return s;
}

// § func: model_shards — discover weight shard files under path.
static bool model_shards(const std::string& path, std::vector<std::string>& out, std::string& err) {
    out.clear();
    // Try as a single file
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f) { std::fclose(f); out.push_back(path); return true; }
    // Try as directory: enumerate .bin and .safetensors
    std::string cmd = "ls " + path + "/*.bin " + path + "/*.safetensors 2>/dev/null";
    FILE* p = popen(cmd.c_str(), "r");
    if (!p) { err = "cannot list " + path; return false; }
    char buf[4096];
    while (std::fgets(buf, sizeof(buf), p)) {
        std::string line(buf);
        while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
        if (!line.empty()) out.push_back(line);
    }
    pclose(p);
    if (out.empty()) { err = "no shards found in " + path; return false; }
    std::sort(out.begin(), out.end());
    return true;
}

// § func: main — parse args, discover shards, report timing.
int main(int argc, char** argv) {
    // minimal arg parse: just look for --help and --model
    bool help = false;
    std::string model_path;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--help") == 0) { help = true; }
        else if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) { model_path = argv[++i]; }
    }
    if (help) { std::fputs(usage(argv[0]).c_str(), stdout); return 0; }

    const int64_t rss0 = mem_mark();
    const auto t0 = std::chrono::steady_clock::now();

    std::vector<std::string> shards;
    if (!model_path.empty()) {
        std::string err;
        if (!model_shards(model_path, shards, err)) {
            std::fprintf(stderr, "error: %s\n", err.c_str());
            return 1;
        }
        std::printf("shards: %zu\n", shards.size());
    }

    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const int64_t rss1 = mem_mark();
    std::printf("time: %.3f s  rss: %lld->%lld KiB\n", elapsed, (long long)rss0, (long long)rss1);
    return 0;
}
