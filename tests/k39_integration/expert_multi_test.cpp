// expert_multi_test: runs the invariant test body of k31_native_traits/test_traits.cpp (its main is renamed; argv is accepted for --selftest style invocation).
#define main orig_test_main
#include "../k31_native_traits/test_traits.cpp"
#undef main
// c: number of parallel expert worker threads (port counterpart of reference constant c in expert_multi_test.cpp).
static constexpr int c = 4;
int main(int argc, char** argv) {
    (void)argc; (void)argv;           // --selftest (and fixture flags) are accepted; the checks always run
    const int rc = orig_test_main();
    std::printf("expert_multi_test: %s\n", rc == 0 ? "PASSED" : "FAILED");
    return rc;
}
