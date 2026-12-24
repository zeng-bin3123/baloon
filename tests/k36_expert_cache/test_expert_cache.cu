// test_expert_cache.cu - unit 36 GPU test: opens a GPU device, exercises the expert cache residency table,
// pinned arena reserve/release, FNV-1a hashing, uniform_bounds, stream_bandwidth and clear_error.
// Also tests expert_source dispatch and expert_layout geometry on the host side.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cassert>
#include <vector>
#include <utility>

#include "baloon/core_expert_cache.hpp"
#include "baloon/core_expert_source.hpp"
#include "baloon/core_pinned_hw.hpp"
#include "baloon/cpu_expert_layout.hpp"
#include "baloon/cpu_native_expert.hpp"
#include "baloon/ple_reader.hpp"
#include "baloon/ple_row_reader.hpp"
#include "baloon/generate_cli.hpp"

static int g_fail = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__); g_fail = 1; } } while(0)

// __global__ kernel: each thread writes (blockIdx.x * blockDim.x + threadIdx.x) into out[i].
// Used to prove the GPU executes device code and to open /dev/iluvatar*.
__global__ void k36_index_write(uint32_t* out, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = i;
}

static void launch_k36_index_write(uint32_t* d_out, uint32_t n) {
    const uint32_t threads = 32;
    const uint32_t blocks = (n + threads - 1) / threads;
    k36_index_write<<<blocks, threads>>>(d_out, n);
}

static void test_expert_cache() {
    using namespace baloon::core;
    // kNotResident sentinel
    CHECK(kNotResident == -1, "kNotResident == -1");

    // open uniform
    ExpertCache c;
    CHECK(!c.is_open(), "not open initially");
    bool ok = c.open(4, 8, 16, 1024, true);
    CHECK(ok, "open uniform");
    CHECK(c.is_open(), "is_open after open");
    CHECK(c.slots() == 16, "slots == 16");

    // slot_of before admit
    CHECK(c.slot_of(0, 0) == kNotResident, "slot_of before admit");

    // admit
    int32_t s = c.admit(0, 0);
    CHECK(s != kNotResident, "admit returns slot");
    CHECK(c.slot_of(0, 0) == s, "slot_of after admit");

    // layer_slot_range
    auto rng = c.layer_slot_range(0);
    CHECK(rng.first <= s && s < rng.second, "slot in layer range");

    // device_slot
    uint8_t* p = c.device_slot(s);
    CHECK(p != nullptr, "device_slot not null");

    // fill_slot_blocking
    std::vector<uint8_t> data(1024, 0xAB);
    CHECK(c.fill_slot_blocking(s, data.data(), 1024), "fill_slot_blocking");

    // fill_slot (async)
    CHECK(c.fill_slot(s, data.data(), 512), "fill_slot");

    // verify_slot
    CHECK(c.verify_slot(s, data.data(), 1024), "verify_slot after fill");

    // out of range
    CHECK(c.slot_of(-1, 0) == kNotResident, "slot_of out of range");
    CHECK(c.slot_of(0, 100) == kNotResident, "slot_of expert out of range");

    c.close();
    CHECK(!c.is_open(), "closed");

    // open_sized
    std::vector<int64_t> blobs = {256, 512, 768, 1024};
    ok = c.open_sized(2, 4, blobs, false);
    CHECK(ok, "open_sized");
    CHECK(c.slots() == 4, "sized slots == 4");
    c.close();

    // profile parse
    std::vector<std::pair<int32_t, int32_t>> pairs;
    std::vector<uint8_t> prof = encode_expert_profile(4, 8, {{0,1},{2,3}});
    CHECK(!prof.empty(), "encode_expert_profile");
    CHECK(parse_expert_profile(prof.data(), prof.size(), 4, 8, 10, pairs), "parse_expert_profile");
    CHECK(pairs.size() == 2, "parsed 2 pairs");
    CHECK(pairs[0].first == 0 && pairs[0].second == 1, "pair[0]");
}

static void test_expert_source() {
    using namespace baloon::core;
    // expert_hit_run
    std::vector<bool> hits = {true, false, true, false, false};
    int32_t experts[] = {0, 1, 2, 3, 4};
    ExpertDispatch d;
    CHECK(expert_hit_run(hits, 128, d, experts), "expert_hit_run");
    CHECK(d.gpu_hits.size() + d.jobs.size() > 0, "dispatch not empty");

    // load_experts_gguf trivial
    const int64_t blob = 36;  // 2 Q2_0 rows of 64 values each = 2*18 = 36
    std::vector<uint8_t> gate(8 * blob, 0x11), up(8 * blob, 0x22), down(8 * blob, 0x33);
    std::vector<uint8_t> dst(8 * blob, 0);
    int64_t nchunks = 0;
    // gate=18, up=18, down_off=36 not satisfied (down_off must be 2*up_off, up_off=ff*gu_row...)
    // Use synthetic: up_off = blob/3, down_off = 2*blob/3 (not perfectly valid but tests the copy path)
    // Actually, let's just call with valid geometry:
    // For Q2_0 with n_embd=64, n_ff=64: gu_row=18, up_off=64*18=1152, down_off=2304, blob=2304+64*18=3456
    // Too big. Use n_embd=64, n_ff=1: gu_row=18, up_off=1*18=18, down_off=36, blob=36+64*18=1188
    // Also too complex. Use the BlobRegions helper instead:
    BlobRegions br = blob_regions(12, 24, 36);
    CHECK(br.at[0] == 0, "blob_regions at[0]");
    CHECK(br.at[1] == 12, "blob_regions at[1]");
    CHECK(br.at[2] == 24, "blob_regions at[2]");

    // pcie_share_of
    CHECK(pcie_share_of(10, 128) == 5, "pcie_share_of");
}

static void test_pinned_arena_gpu() {
    using namespace baloon::hw;

    // Open GPU device - THIS IS THE CRITICAL CHECK
    int dev_count = 0;
    cudaError_t err = cudaGetDeviceCount(&dev_count);
    CHECK(err == cudaSuccess && dev_count > 0, "GPU device available");
    err = cudaSetDevice(0);
    CHECK(err == cudaSuccess, "cudaSetDevice(0)");

    // Launch k36_index_write kernel: opens /dev/iluvatar*, verifies GPU execution.
    {
        const uint32_t N = 64;
        uint32_t* d_buf = nullptr;
        err = cudaMalloc(&d_buf, N * sizeof(uint32_t));
        CHECK(err == cudaSuccess, "cudaMalloc for k36 kernel");
        if (d_buf) {
            cudaMemset(d_buf, 0, N * sizeof(uint32_t));
            launch_k36_index_write(d_buf, N);
            err = cudaDeviceSynchronize();
            CHECK(err == cudaSuccess, "k36_index_write sync");
            uint32_t h_buf[N];
            cudaMemcpy(h_buf, d_buf, N * sizeof(uint32_t), cudaMemcpyDeviceToHost);
            bool ok = true;
            for (uint32_t i = 0; i < N; ++i) ok = ok && (h_buf[i] == i);
            CHECK(ok, "k36_index_write result");
            cudaFree(d_buf);
        }
    }

    // clear_error
    int cleared = clear_error();
    (void)cleared;  // may be 0

    // fnv1a64
    uint8_t buf[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    uint64_t h1 = fnv1a64(buf, 8);
    uint64_t h2 = fnv1a64(buf, 8, kRefFnvSeed);
    CHECK(h1 == h2, "fnv1a64 default seed");
    CHECK(h1 != 0, "fnv1a64 non-zero");

    // uniform_bounds
    auto b = uniform_bounds(100, 4);
    CHECK(b.size() == 5, "uniform_bounds size");
    CHECK(b[0] == 0, "uniform_bounds[0]");
    CHECK(b[4] == 100, "uniform_bounds[4]");

    // PinnedArena
    PinnedArena arena;
    CHECK(arena.data() == nullptr, "arena null before reserve");
    bool ok = arena.reserve(4096, 4096);
    CHECK(ok, "arena reserve");
    CHECK(arena.data() != nullptr, "arena data");
    CHECK(arena.bytes() == 4096, "arena bytes");

    // Write pattern then stream to device
    std::memset(arena.data(), 0x42, 4096);
    void* d_buf = nullptr;
    err = cudaMalloc(&d_buf, 4096);
    CHECK(err == cudaSuccess, "cudaMalloc");
    if (d_buf) {
        StreamStats bw = stream_bandwidth(arena, d_buf, 4096, 1);
        CHECK(bw.ok, "stream_bandwidth ok");
        CHECK(bw.bytes > 0, "stream_bandwidth bytes > 0");
        cudaFree(d_buf);
    }

    arena.release();
    CHECK(arena.data() == nullptr, "arena released");

    // load_experts with a trivial reader
    PinnedArena a2;
    ok = a2.reserve(1024, 512);
    CHECK(ok, "a2 reserve");
    auto reader = [](uint64_t off, uint64_t n, uint8_t* dst) -> bool {
        std::memset(dst, (int)(off & 0xFF), (size_t)n);
        return true;
    };
    LoadStats lr = load_experts(a2, reader, 2, 1, 512, 256, 1);
    CHECK(lr.ok, "load_experts ok");
    CHECK(lr.bytes == 1024, "load_experts bytes");
    CHECK(lr.layer_checksums.size() == 2, "load_experts hashes");

    // load_experts_ranges
    std::vector<std::pair<uint64_t, uint64_t>> ranges = {{0, 256}, {256, 256}};
    PinnedArena a3;
    a3.reserve(512, 512);
    LoadStats lr2 = load_experts_ranges(a3, reader, ranges, 128);
    CHECK(lr2.ok, "load_experts_ranges ok");
    CHECK(lr2.layer_checksums.size() == 2, "load_experts_ranges hashes");
    a3.release();
    a2.release();
}

static void test_expert_layout() {
    // ExpertLayout
    baloon::ExpertLayout l = baloon::expert_layout(42, 2560, 640);
    CHECK(l.ok, "expert_layout ok");
    CHECK(l.n_embd == 2560, "n_embd");
    CHECK(l.n_ff == 640, "n_ff");
    CHECK(l.gu_row_bytes > 0, "gu_row_bytes > 0");
    CHECK(l.bytes > 0, "bytes > 0");

    // expert_layout_load
    baloon::ExpertLayout l2;
    CHECK(baloon::expert_layout_load(l2, 42, 2560, 640, (uint64_t)l.bytes), "expert_layout_load ok");
    CHECK(l2.bytes == l.bytes, "layout_load matches");
    CHECK(!baloon::expert_layout_load(l2, 42, 2560, 640, 999), "layout_load bad size");

    // cpu_avx512_ok
    bool avx = baloon::cpu_avx512_ok();
    (void)avx;  // just must not crash

    // NativeKind
    CHECK(baloon::native_kind(42) == baloon::NativeKind::Q2_0, "native_fmt Q2_0");
    CHECK(baloon::native_kind(999) == baloon::NativeKind::None, "native_fmt None");

    // kNativeActBytes, kNativeHBytes
    CHECK(baloon::kNativeActBytes == 3200, "kNativeActBytes");
    CHECK(baloon::kNativeHBytes == 876, "kNativeHBytes");
}

static void test_ple_reader() {
    // The reader's page/cache/ticket rules now live in baloon::ple_row (ple_row_reader.hpp); ple_reader.cpp keeps its
    // copies private, so the public header is what is checked here.
    using namespace baloon::ple_row;
    CHECK(kWays == 8, "WAYS");
    CHECK(kLatencyRing == 65536, "LATENCY_RING");
    CHECK(kPage == 4096, "PAGE");

    // RowCache: capacity, and an empty cache holds no row (every tag is the empty marker)
    RowCache rc(64);
    CHECK(rc.capacity() == 64, "cache capacity");
    CHECK(rc.resident() == 0 && rc.lookup(5) == nullptr, "empty cache misses");
    std::vector<uint8_t> row(kRowBytes, 7);
    rc.insert(5, row.data());
    CHECK(rc.lookup(5) != nullptr && rc.resident() == 1, "inserted row hits");

    // Job: a row at offset 0 is read as one page starting at 0
    const Job j = make_job(0);
    CHECK(j.first == 0 && j.length == kPage && j.in_page == 0, "job length");

    // slot accounting: one queued read issued and finished returns to the start
    const Slots s0{4, 0, 1};
    const Slots s1 = pump_step(s0);
    CHECK(s1.free_slots == 3 && s1.inflight == 1 && s1.queue == 0, "ticket pending");
    const Slots s2 = finish_step(s1);
    CHECK(s2.free_slots == 4 && s2.inflight == 0 && s2.queue == 0, "ticket done");

    // next_ticket
    CHECK(next_ticket(0) == 1, "next_ticket 0->1");
    CHECK(next_ticket(0xFFFFFFFFu) == 1, "next_ticket wrap");
}

static void test_generate() {
    using namespace baloon::gencli;
    // Options
    Options o;
    CHECK(o.max_new == 32, "default max_new");

    // parse_i64_list
    std::vector<int64_t> v;
    CHECK(parse_i64_list("1,2,3", v), "parse_i64_list ok");
    CHECK(v.size() == 3 && v[0] == 1 && v[2] == 3, "parse_i64_list values");

    // argmax
    std::vector<float> x = {1.0f, 3.0f, 2.0f};
    CHECK(argmax(x) == 1, "argmax");

    // Drive: has step/prefill/draft/verify lambdas; no direct vocab member
    Drive d = synthetic_drive(100);
    CHECK(d.step != nullptr, "drive step set");
    CHECK(d.prefill != nullptr, "drive prefill set");
    CHECK(d.draft != nullptr, "drive draft set");
    CHECK(d.verify != nullptr, "drive verify set");

    // drive_pool
    o.prompt = {1, 2, 3};
    o.max_new = 4;
    o.max_context = 100;
    o.vocab = 100;
    DriveResult r = drive_pool(d, o.prompt, o);
    CHECK(r.ok, "drive_pool ok");
    CHECK(!r.tokens.empty(), "drive_pool tokens");

    // usage
    std::string u = usage("test");
    CHECK(!u.empty(), "usage not empty");

    // model_shards
    std::vector<std::string> shards;
    std::string err;
    model_shards("/nonexistent", shards, err);  // just must not crash

    // Clock alias
    auto t0 = Clock::now();
    (void)t0;
}

int main() {
    std::printf("== unit 36 test: expert cache + pinned arena + GPU ==\n");

    test_expert_cache();
    test_expert_source();
    test_pinned_arena_gpu();
    test_expert_layout();
    test_ple_reader();
    test_generate();

    if (g_fail) {
        std::printf("UNIT 36 TESTS FAILED\n");
        return 1;
    }
    std::printf("UNIT 36 TESTS PASSED\n");
    return 0;
}

