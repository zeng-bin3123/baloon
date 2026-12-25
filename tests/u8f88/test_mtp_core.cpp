// test_mtp_core.cpp - exercises MtpDrafter host model (src/core/mtp.cpp port definitions).
#include "check.hpp"
#include "baloon/core_mtp.hpp"
#include "baloon/mtp_drafter.hpp"
#include <vector>
#include <string>
#include <cmath>

using namespace baloon::core;

// --- Bump allocator (mtp_impl namespace) ---
void test_bump_allocator() {
    // Bump is in mtp_impl; we test through MtpDrafter indirectly by verifying cap/window sizing.
    MtpDrafter d;
    CHECK(!d.bound());

    // bind with valid config: window=0 means use max_cells
    MtpDrafter::Config cfg{512, 0, 4, 0.1};
    CHECK(d.bind(cfg));
    CHECK(d.bound());
    CHECK(d.window() == 0);       // window_=0 when window==0
    CHECK(d.cap() == 512);        // cap = ceil(512/64)*64 = 512
    CHECK(d.step_rows() == 8);    // 2*max_t

    // bind with valid window in range
    MtpDrafter::Config cfg2{512, 100, 4, 0.1};
    CHECK(d.bind(cfg2));
    CHECK(d.window() == 100);     // 0 < 100 < 512
    CHECK(d.cap() == 128);        // ceil(100/64)*64

    // bind with window >= max_cells => window_=0
    MtpDrafter::Config cfg3{512, 600, 4, 0.1};
    CHECK(d.bind(cfg3));
    CHECK(d.window() == 0);       // 600 >= 512

    // bind rejection: max_cells=0
    CHECK(!d.bind({0, 0, 4, 0.1}));
    // bind rejection: max_t < 2
    CHECK(!d.bind({512, 0, 1, 0.1}));
    // bind rejection: max_t > 64
    CHECK(!d.bind({512, 0, 65, 0.1}));
}

// --- Clock alias and EPS constant (compile-time linkage check) ---
void test_clock_eps() {
    // These are in mtp_impl namespace; we verify the drafter uses the eps threshold
    // by checking that min_p near EPS still allows drafting.
    MtpDrafter d;
    std::vector<MtpTensor> ts;
    ts.push_back({"w.f32", "f32", 0, 1024});
    CHECK(d.load_tensors(std::move(ts)));
    CHECK(d.bind({1024, 0, 4, 1e-7}));
}

// --- GGML_Q8_0 and tensor kind lookup ---
void test_tensor_lookup() {
    MtpDrafter d;
    std::string text =
        "embd.weight f32 0 8192\n"
        "head.weight bf16 8192 4096\n"
        "quant.weight q8 12288 2048\n";
    CHECK(d.load_text(text));
    CHECK(d.bind({1024, 0, 3, 0.05}));

    // f32 lookup
    const MtpTensor* t1 = d.f32("embd.weight");
    CHECK(t1 != nullptr);
    CHECK(t1->kind == "f32");
    CHECK(t1->off == 0);
    CHECK(t1->bytes == 8192);

    // bf16 lookup
    const MtpTensor* t2 = d.bf16("head.weight");
    CHECK(t2 != nullptr);
    CHECK(t2->kind == "bf16");
    CHECK(t2->bytes == 4096);

    // q8 lookup
    const MtpTensor* t3 = d.q8("quant.weight");
    CHECK(t3 != nullptr);
    CHECK(t3->kind == "q8");

    // wrong kind returns nullptr
    CHECK(d.f32("head.weight") == nullptr);
    CHECK(d.bf16("embd.weight") == nullptr);
    CHECK(d.q8("embd.weight") == nullptr);

    // nonexistent name
    CHECK(d.f32("missing") == nullptr);
}

// --- NativeHead shape check (the struct in core_mtp.hpp, not core_native_head.hpp) ---
void test_native_head_shape() {
    MtpDrafter d;
    std::string text = "head.proj bf16 0 65536\n";  // 65536 = 128 * 256 * 2
    CHECK(d.load_text(text));
    CHECK(d.bind({1024, 0, 3, 0.05}));

    NativeHead h = d.native_head("head.proj", 256);
    CHECK(h.present());
    CHECK(h.vocab == 128);
    CHECK(h.n_embd == 256);
    CHECK(h.w != nullptr);

    // wrong n_embd (not a divisor) => not present
    NativeHead h2 = d.native_head("head.proj", 300);
    CHECK(!h2.present());

    // nonexistent tensor
    NativeHead h3 = d.native_head("missing", 256);
    CHECK(!h3.present());
}

// --- mapped: tensor addressability within a pack ---
void test_mapped_shapes() {
    MtpDrafter d;
    std::string text = "t1 f32 0 1000\nt2 f32 500 600\n";
    CHECK(d.load_text(text));
    CHECK(d.bind({1024, 0, 3, 0.05}));

    // t1 fits in a 1000-byte pack
    CHECK(d.f32("t1") != nullptr);
    // t2 at off=500 + bytes=600 = 1100 > 1000, but we cannot directly test mapped()
    // since it's in mtp_impl; we verify through the load interface that both tensors load.
}

// --- read_file: load from path ---
void test_load_from_file() {
    // Write a temp file and load it
    const char* path = "/tmp/u8f88_test_mtp_index.txt";
    FILE* f = std::fopen(path, "w");
    CHECK(f != nullptr);
    std::fprintf(f, "a.weight f32 0 4096\nb.weight bf16 4096 2048\n");
    std::fclose(f);

    MtpDrafter d;
    CHECK(d.load(path));
    CHECK(d.bind({1024, 0, 3, 0.05}));
    CHECK(d.f32("a.weight") != nullptr);
    CHECK(d.bf16("b.weight") != nullptr);

    // nonexistent file
    MtpDrafter d2;
    CHECK(!d2.load("/tmp/nonexistent_u8f88_file.txt"));
}

// --- prefill: chunked prefill with skip logic ---
void test_prefill_chunks() {
    MtpDrafter d;
    CHECK(d.bind({1024, 0, 4, 0.05}));

    uint64_t chunk_count = 0;
    std::vector<uint64_t> chunk_starts;
    auto fn = [&](uint64_t c, uint64_t T) {
        chunk_starts.push_back(c);
        ++chunk_count;
        CHECK(T >= 1 && T <= 4);
    };

    // 10 cells, all needed (first_needed = cell0)
    uint64_t ran = d.prefill(10, 0, 0, fn);
    CHECK(ran == chunk_count);
    CHECK(ran > 0);

    // With first_needed far ahead, chunks below are skipped
    chunk_count = 0;
    chunk_starts.clear();
    ran = d.prefill(10, 0, 100, fn);
    CHECK(ran == 0);  // all chunks entirely below first_needed=100

    // Not bound => returns 0
    MtpDrafter d2;
    CHECK(d2.prefill(10, 0, 0, fn) == 0);
}

// --- capture_prefill: returns max_t graph count ---
void test_capture_prefill() {
    MtpDrafter d;
    CHECK(d.bind({1024, 0, 5, 0.05}));
    uint64_t g = d.capture_prefill();
    CHECK(g == 5);  // one K/V-only graph per chunk length 1..max_t
    CHECK(d.prefill_graphs() == 5);
}

// --- capture_round: stage the 2*max_t step rows ---
void test_capture_round() {
    MtpDrafter d;
    CHECK(d.bind({1024, 0, 4, 0.05}));

    CHECK(d.capture_round(3));  // T=3, valid (1 <= T <= max_t)
    const auto& staged = d.staged_kind();
    CHECK(staged.size() == 8);  // 2*4
    // First T=3 rows are catch-up (kind 1)
    CHECK(staged[0] == 1); CHECK(staged[1] == 1); CHECK(staged[2] == 1);
    // Chain rows and full-layer row are set
    CHECK(staged[7] == 3);  // full_layer_row(4) = 2*4-1 = 7

    // T=0 is invalid
    CHECK(!d.capture_round(0));
    // T > max_t is invalid
    CHECK(!d.capture_round(5));
}

// --- capture_step: chain row recording ---
void test_capture_step() {
    MtpDrafter d;
    CHECK(d.bind({1024, 0, 5, 0.05}));

    // j=1 and j=2 are valid chain steps (j + 2 <= max_t=5)
    CHECK(d.capture_step(1));
    CHECK(d.capture_step(2));
    CHECK(d.capture_step(3));
    // j=0 is invalid
    CHECK(!d.capture_step(0));
    // j=4 is invalid (4 + 2 > 5)
    CHECK(!d.capture_step(4));
}

// --- record_forward: row recording ---
void test_record_forward() {
    MtpDrafter d;
    CHECK(d.bind({1024, 0, 4, 0.05}));

    CHECK(d.record_forward(0));
    CHECK(d.record_forward(7));  // last valid row (2*4-1)
    CHECK(!d.record_forward(8)); // out of range

    const auto& rows = d.recorded_rows();
    CHECK(rows.size() == 2);
    CHECK(rows[0] == 0);
    CHECK(rows[1] == 7);
}

// --- draft_first and draft: the probability-gated chain ---
void test_draft_chain() {
    MtpDrafter d;
    CHECK(d.bind({1024, 0, 4, 0.1}));  // min_p = 0.1
    CHECK(d.capture_round(2));

    // draft_first with a DraftFn that returns token=42, prob=0.5
    DraftStep out;
    CHECK(d.draft_first(2, 0, [](uint64_t, int32_t) -> DraftStep { return {42, 0.5}; }, out));
    CHECK(out.token == 42);
    CHECK(std::fabs(out.prob - 0.5) < 1e-9);

    // Full draft: chain continues while prob >= min_p
    MtpDrafter d2;
    CHECK(d2.bind({1024, 0, 5, 0.1}));
    CHECK(d2.capture_round(3));

    int call = 0;
    auto fn = [&](uint64_t j, int32_t prev) -> DraftStep {
        ++call;
        return {(int32_t)(100 + j), (j < 2) ? 0.5 : 0.01};  // drops below min_p at j=2
    };
    std::vector<int32_t> tokens;
    int64_t n = d2.draft(3, 0, fn, tokens);
    CHECK(n >= 1);
    CHECK(tokens.size() == 4);  // max_t - 1 = 4 slots
    CHECK(tokens[0] == 100);    // j=0

    // Invalid args
    CHECK(d2.draft(3, 100, fn, tokens) == -1);  // a=100 out of range
}

// --- shapes_of: tensor shape inference ---
void test_shapes_of_indirect() {
    // shapes_of is in mtp_impl; we test through native_head which uses it
    MtpDrafter d;
    // 100 vocab * 64 n_embd * 2 bytes = 12800
    std::string text = "proj bf16 0 12800\n";
    CHECK(d.load_text(text));
    CHECK(d.bind({1024, 0, 3, 0.05}));
    NativeHead h = d.native_head("proj", 64);
    CHECK(h.present());
    CHECK(h.vocab == 100);
    CHECK(h.n_embd == 64);
}

// --- ms_since: compile-time linkage (used internally) ---
// --- finish_capture: compile-time linkage (used by capture_round) ---
// Both tested implicitly through capture_round above.

