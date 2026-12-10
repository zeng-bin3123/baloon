// pool_test: runs the invariant test body of k14cpu_kernels/test_cpu_kernels.cpp (its main is renamed; argv is accepted for --selftest style invocation).
#define main orig_test_main
#include "../k14cpu_kernels/test_cpu_kernels.cpp"
#undef main
#include <fstream>
// read_blob: read a file into a byte vector (port counterpart of reference read_blob in pool_test.cpp).
static bool read_blob(const char* path, std::vector<uint8_t>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) return false;
    out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    return !out.empty();
}
int main(int argc, char** argv) {
    (void)argc; (void)argv;           // --selftest (and fixture flags) are accepted; the checks always run
    const int rc = orig_test_main();
    std::printf("pool_test: %s\n", rc == 0 ? "PASSED" : "FAILED");
    return rc;
}
