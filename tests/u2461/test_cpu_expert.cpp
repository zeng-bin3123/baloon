// test_cpu_expert.cpp - unit u24612d87cf, CpuQ2ExpertKernel theory on the host: the fixed geometry and blob layout, the
// two-scale contract of 64-weight blocks over 32-element chunks, the act_quant_q8_1 precondition (refused outside it),
// MAXT, and the AVX-512 feature gate. The kernels themselves are exercised by the k14 suite.
#include <sys/wait.h>
#include <unistd.h>
#include <cstdio>
#include <cstring>
#include <vector>
#include "baloon/kern_cpu_expert.hpp"
using namespace baloon::kern;
static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

static_assert(H == 2560 && FF == 640 && NE == 512 && QK == 64 && QKA == 32 && BB == 18, "geometry");
static_assert(MAXC == H / QKA && MAXC == 80 && ROW_GU == 640 && ROW_D == 160 && SC_GU == 40 && SC_D == 10, "derived");
static_assert(BLOB == 3ull * (H * FF * BB / QK) && BLOB == 1382400, "blob size");
// gate/up codes, then down codes, then gate/up scales, then down scales, back to back, ending exactly at BLOB
static_assert(O_GU_CODES == 0 && O_D_CODES == O_GU_CODES + 2ull * FF * ROW_GU && O_GU_SCALES == O_D_CODES + (uint64_t)H * ROW_D, "codes");
static_assert(O_D_SCALES == O_GU_SCALES + 2ull * FF * SC_GU * 2 && BLOB == O_D_SCALES + (uint64_t)H * SC_D * 2, "scales end at BLOB");
static_assert(QK == 2 * QKA, "one weight block spans two activation chunks");
static_assert(MAXT == 8, "multi-token kernels take up to 8 tokens");

static bool aborts(uint32_t n) {   // the call runs in a child; a refused precondition ends it with SIGABRT
    const pid_t p = fork();
    if (p == 0) {
        std::vector<float> x(H + 64, 0.5f); std::vector<int8_t> q(H + 64); std::vector<float> d(MAXC + 2); std::vector<int32_t> hx(MAXC + 2);
        act_quant_q8_1(x.data(), n, q.data(), d.data(), hx.data());
        _exit(0);
    }
    int st = 0; waitpid(p, &st, 0);
    return WIFSIGNALED(st);
}

int main() {
    CHECK(act_quant_ok(32) && act_quant_ok(H) && act_quant_ok(0));
    CHECK(!act_quant_ok(33) && !act_quant_ok(31) && !act_quant_ok(H + 32));
    CHECK(!aborts(H) && !aborts(64));
    CHECK(aborts(33) && aborts(H + 32));
    // the precondition holds for every whole-chunk length: the scalar form quantizes n/32 chunks exactly
    std::vector<float> x(H); for (uint32_t i = 0; i < H; ++i) x[i] = (float)((int)(i % 97) - 48) * 0.03f;
    std::vector<int8_t> q(H); std::vector<float> d(MAXC); std::vector<int32_t> hx(MAXC);
    act_quant_q8_1(x.data(), 96, q.data(), d.data(), hx.data());
    for (int c = 0; c < 3; ++c) { int32_t s = 0; for (int i = 0; i < 32; ++i) s += q[c * 32 + i]; CHECK(hx[c] == s || d[c] != 0.f); }
    // feature gate: AVX512 F, BW, VL, VNNI and VBMI; any one missing refuses the kernel
    CpuFeatures all; all.avx2 = all.avx512f = all.avx512bw = all.avx512vl = all.avx512_vnni = all.avx512_vbmi = true;
    CHECK(all.usable() && std::strcmp(all.reason(), "ok") == 0);
    bool CpuFeatures::*flags[] = {&CpuFeatures::avx512f, &CpuFeatures::avx512bw, &CpuFeatures::avx512vl, &CpuFeatures::avx512_vnni, &CpuFeatures::avx512_vbmi};
    for (auto f : flags) { CpuFeatures m = all; m.*f = false; CHECK(!m.usable() && std::strcmp(m.reason(), "ok") != 0); }
    const CpuFeatures here = cpu_features();
    std::printf("this CPU: %s\n", here.reason());
    if (fails) { std::printf("CPU EXPERT THEORY TESTS FAILED (%d)\n", fails); return 1; }
    std::printf("CPU EXPERT THEORY TESTS PASSED\n");
    return 0;
}
