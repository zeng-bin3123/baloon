#include <cstdio>
#include "check.hpp"

// test_mtp_core.cpp
void test_bump_allocator();
void test_clock_eps();
void test_tensor_lookup();
void test_native_head_shape();
void test_mapped_shapes();
void test_load_from_file();
void test_prefill_chunks();
void test_capture_prefill();
void test_capture_round();
void test_capture_step();
void test_record_forward();
void test_draft_chain();
void test_shapes_of_indirect();

// test_native_head.cpp
void test_g_embed_initial();
void test_set_native_embed();
void test_embed_gather_one();
void test_embed_gather_dev();
void test_embed_load_reject();
void test_head_load_run();
void test_head_load_reject();
void test_embed_destructor();
void test_head_destructor();

// test_native_dense.cpp
void test_eligible();
void test_device_free_null();
void test_device_ptr();
void test_pending();
void test_native_dense_empty();
void test_native_dense_no_arena();
void test_native_dense_destructor();

// test_overlap.cpp
void test_overlap_runs();

void run_test(const char* name, void (*fn)()) {
    const long before = testh::failures();
    fn();
    std::printf("[%s] %s\n", testh::failures() == before ? " ok " : "FAIL", name);
    std::fflush(stdout);
}

int main() {
    // MTP core tests
    RUN(test_bump_allocator);
    RUN(test_clock_eps);
    RUN(test_tensor_lookup);
    RUN(test_native_head_shape);
    RUN(test_mapped_shapes);
    RUN(test_load_from_file);
    RUN(test_prefill_chunks);
    RUN(test_capture_prefill);
    RUN(test_capture_round);
    RUN(test_capture_step);
    RUN(test_record_forward);
    RUN(test_draft_chain);
    RUN(test_shapes_of_indirect);

    // NativeHead / NativeEmbed tests
    RUN(test_g_embed_initial);
    RUN(test_set_native_embed);
    RUN(test_embed_gather_one);
    RUN(test_embed_gather_dev);
    RUN(test_embed_load_reject);
    RUN(test_head_load_run);
    RUN(test_head_load_reject);
    RUN(test_embed_destructor);
    RUN(test_head_destructor);

    // NativeDense tests
    RUN(test_eligible);
    RUN(test_device_free_null);
    RUN(test_device_ptr);
    RUN(test_pending);
    RUN(test_native_dense_empty);
    RUN(test_native_dense_no_arena);
    RUN(test_native_dense_destructor);

    // Overlap main test
    RUN(test_overlap_runs);

    std::printf("checks=%ld failures=%ld\n", testh::checks(), testh::failures());
    if (testh::failures() != 0) { std::printf("U8F88 TESTS FAILED\n"); return 1; }
    std::printf("U8F88 TESTS PASSED\n");
    return 0;
}

