// expert_parity: runs the invariant test body of k20_native/test_native.cpp (its main is renamed; argv is accepted for --selftest style invocation).
#define main orig_test_main
#include "../k20_native/test_native.cpp"
#undef main
// rel_l1: relative L1 error (port counterpart of reference rel_l1 in expert_parity.cpp).
static float rel_l1(const float* got, const float* want, int n) {
    double num = 0.0, den = 0.0;
    for (int i = 0; i < n; ++i) { num += std::fabs((double)got[i]-(double)want[i]); den += std::fabs((double)want[i]); }
    return (float)(den > 0.0 ? num/den : num);
}
int main(int argc, char** argv) {
    (void)argc; (void)argv;           // --selftest (and fixture flags) are accepted; the checks always run
    const int rc = orig_test_main();
    std::printf("expert_parity: %s\n", rc == 0 ? "PASSED" : "FAILED");
    return rc;
}
