// dequant_s2_parity: runs selected invariant checks of k14gpu_misc/test_misc.cu on the device (its main is renamed; --selftest is accepted).
#define main orig_test_main
#include "../k14gpu_misc/test_misc.cu"
#undef main
// check: port-side counterpart of dequant_s2_parity.cpp check; exercises dequant_s2_kernel via test_dequant and test_s2.
static void check() { test_dequant(); test_s2(); }
int main(int argc, char** argv) {
    (void)argc; (void)argv;
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) { std::printf("dequant_s2_parity: no GPU device\n"); return 2; }
    if (cudaSetDevice(0) != cudaSuccess) { std::printf("dequant_s2_parity: cannot open GPU 0\n"); return 2; }
    cpu_features();
    test_dequant();
    test_s2();
    std::printf("dequant_s2_parity: checks=%ld failures=%ld\n", (long)g_checks, (long)g_fail);
    if (g_checks == 0 || g_fail != 0) { std::printf("dequant_s2_parity FAILED\n"); return 1; }
    std::printf("dequant_s2_parity PASSED\n");
    return 0;
}
