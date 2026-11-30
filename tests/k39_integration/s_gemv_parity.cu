// s_gemv_parity: runs selected invariant checks of k14gpu_misc/test_misc.cu on the device (its main is renamed; --selftest is accepted).
#define main orig_test_main
#include "../k14gpu_misc/test_misc.cu"
#undef main
// check: port-side counterpart of s_gemv_parity.cpp check; exercises s_gemv_kernel via test_sgemv.
static void check() { test_sgemv(); }
int main(int argc, char** argv) {
    (void)argc; (void)argv;
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) { std::printf("s_gemv_parity: no GPU device\n"); return 2; }
    if (cudaSetDevice(0) != cudaSuccess) { std::printf("s_gemv_parity: cannot open GPU 0\n"); return 2; }
    cpu_features();
    test_sgemv();
    std::printf("s_gemv_parity: checks=%ld failures=%ld\n", (long)g_checks, (long)g_fail);
    if (g_checks == 0 || g_fail != 0) { std::printf("s_gemv_parity FAILED\n"); return 1; }
    std::printf("s_gemv_parity PASSED\n");
    return 0;
}
