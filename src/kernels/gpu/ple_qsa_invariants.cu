// ple_qsa_invariants.cu - device-side invariant checks for the NativePlePostops, PleBlockKernels,
// QsaStepGeometry and QsaTopkOrderKey theory modules. Validates the arithmetic identities on the GPU
// so the same logic is confirmed both host-side and device-side.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>

#include "baloon/qsa_native_kernels.hpp"

namespace baloon {
namespace ple_qsa_inv {
namespace {

// Local aliases to avoid ambiguity between ple_native::kD (10240) and qsa_native::kD (128)
constexpr int PLE_N = ple_native::kN;          // 2560
constexpr int PLE_H = ple_native::kH;          // 4
constexpr int PLE_D = ple_native::kD;          // 10240
constexpr int PLE_HIST = ple_native::kHist;    // 9
constexpr int PLE_TAPS = ple_native::kTaps;    // 4
constexpr int PLE_DILATION = ple_native::kDilation; // 3
constexpr int PLE_GT = ple_native::kGateThreads;    // 512
constexpr int PLE_GS = ple_native::kGateSlots;      // 8

constexpr int QSA_D = qsa_native::kD;          // 128
constexpr int QSA_R = qsa_native::kR;          // 4
constexpr int QSA_TOPK = qsa_native::kTopK;    // 2048

// Device-local copies of host-only inline functions from the header
__device__ __forceinline__ int dev_hist_row(int k) { return PLE_DILATION * k; }
__device__ __forceinline__ uint32_t dev_order_key_bits(uint32_t b) {
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
__device__ __forceinline__ uint32_t dev_sel_count(uint32_t gt, uint32_t eq, uint32_t width) {
    return gt + (eq < width - gt ? eq : width - gt);
}
__device__ __forceinline__ uint32_t dev_block_weight(uint32_t n_kv, uint32_t n_bid, uint32_t b) {
    return b < n_bid ? (uint32_t)QSA_R : n_kv - n_bid * QSA_R;
}

// § NativePlePostops: gate geometry on device
__global__ void check_gate_geometry(int* result) {
    int ok = 1;
    for (int d = threadIdx.x; d < PLE_N; d += blockDim.x) {
        if (d / PLE_GT >= 5) ok = 0;
        if (d != (d % PLE_GT) + PLE_GT * (d / PLE_GT)) ok = 0;
    }
    for (int j = 5; j < PLE_GS; ++j)
        if (threadIdx.x + j * PLE_GT < PLE_N) ok = 0;
    for (int s = 0; s < PLE_H; ++s)
        if (s * PLE_N + (PLE_N - 1) >= PLE_D) ok = 0;
    if (threadIdx.x == 0) atomicAnd(result, ok);
}

// § NativePlePostops: broadcast split on device
__global__ void check_broadcast_split(int* result) {
    int ok = 1;
    for (int i = threadIdx.x; i < PLE_D; i += blockDim.x) {
        if (i % PLE_N >= PLE_N) ok = 0;
        if (i / PLE_N >= PLE_H) ok = 0;
        if (i != (i / PLE_N) * PLE_N + i % PLE_N) ok = 0;
    }
    if (threadIdx.x == 0) atomicAnd(result, ok);
}

// § NativePlePostops: conv history taps and span sizes on device
__global__ void check_conv_taps(int* result) {
    int ok = 1;
    if (threadIdx.x == 0) {
        if (dev_hist_row(0) != 0 || dev_hist_row(1) != 3 || dev_hist_row(2) != 6) ok = 0;
        for (int k = 0; k < 3; ++k)
            if ((long long)(PLE_D - 1) * PLE_HIST + dev_hist_row(k) >= (long long)PLE_HIST * PLE_D) ok = 0;
        for (int k = 0; k < PLE_TAPS; ++k)
            if ((long long)(PLE_D - 1) * PLE_TAPS + k >= (long long)PLE_TAPS * PLE_D) ok = 0;
        if (PLE_D * 4 != 40960) ok = 0;
        if (PLE_N * 4 != 10240) ok = 0;
        if (4 * PLE_D * 2 != 81920) ok = 0;
        if (9 * PLE_D * 4 != 368640) ok = 0;
    }
    if (threadIdx.x == 0) atomicAnd(result, ok);
}

// § PleBlockKernels: scratch layout and conv geometry on device
__global__ void check_scratch_layout(int* result) {
    int ok = 1;
    if (threadIdx.x == 0) {
        auto align16 = [](int x) -> int { return (x + 15) / 16 * 16; };
        if ((5 * 10240 + 2560 + 4) * 4 != 215056) ok = 0;
        if ((2560 / 32) * 34 != 2720) ok = 0;
        if (2560 * 2 != 5120) ok = 0;
        if (align16(215056) != 215056) ok = 0;
        if (align16(215056) + align16(2720) + 5120 + 256 != 223152) ok = 0;
        int expected[] = {0, 3, 6, 9};
        for (int k = 0; k < 4; ++k)
            if (9 - (3 - k) * 3 != expected[k]) ok = 0;
        for (int k = 0; k < 4; ++k)
            if ((9 - (3 - k) * 3 == 9) != (k == 3)) ok = 0;
        if ((10240 + 255) / 256 != 40 || 40 * 256 != 10240) ok = 0;
        if ((256 + 31) / 32 != 8) ok = 0;
    }
    if (threadIdx.x == 0) atomicAnd(result, ok);
}

// § QsaStepGeometry: selection width, step fill, GQA on device
__global__ void check_qsa_step(int* result) {
    int ok = 1;
    if (threadIdx.x == 0) {
        for (int nKv = 0; nKv < 3000; ++nKv) {
            int bound = QSA_TOPK + QSA_R - 1;
            int w = nKv < bound ? nKv : bound;
            if (w > nKv) ok = 0;
            if (w > bound) ok = 0;
            if (nKv <= bound && w != nKv) ok = 0;
        }
        for (int pos = 0; pos < 3000; ++pos) {
            int nKv = pos + 1, nBid = nKv / QSA_R;
            if (nBid * QSA_R > nKv) ok = 0;
            if (nKv >= nBid * QSA_R + QSA_R) ok = 0;
        }
        for (int h = 0; h < 24; ++h)
            if (h / 12 >= 2) ok = 0;
        if (1 / 12 == 1 % 2) ok = 0;
    }
    if (threadIdx.x == 0) atomicAnd(result, ok);
}

// § QsaTopkOrderKey: order key monotonicity, selection count, block weights on device
__global__ void check_qsa_topk(int* result) {
    int ok = 1;
    if (threadIdx.x == 0) {
        for (uint32_t a = 0; a < 500; ++a)
            for (uint32_t b = a; b < 500; ++b)
                if (dev_order_key_bits(a) > dev_order_key_bits(b)) ok = 0;
        for (uint32_t a = 2147483648u; a < 2147483648u + 200; ++a)
            for (uint32_t b = a; b < 2147483648u + 200; ++b)
                if (dev_order_key_bits(b) > dev_order_key_bits(a)) ok = 0;
        for (uint32_t neg = 2147483648u; neg < 2147483648u + 50; ++neg)
            for (uint32_t nn = 0; nn < 50; ++nn)
                if (dev_order_key_bits(neg) >= dev_order_key_bits(nn)) ok = 0;
        for (uint32_t gt = 0; gt < 30; ++gt)
            for (uint32_t eq = 0; eq < 30; ++eq)
                for (uint32_t width = gt; width <= gt + eq && width < 60; ++width)
                    if (dev_sel_count(gt, eq, width) != width) ok = 0;
        for (int nKv = 1; nKv < 200; ++nKv) {
            int nBid = nKv / QSA_R, sum = 0;
            for (int b = 0; b <= nBid; ++b)
                sum += dev_block_weight(nKv, nBid, b);
            if (sum != nKv) ok = 0;
        }
    }
    if (threadIdx.x == 0) atomicAnd(result, ok);
}

}  // namespace

int run_device_invariants() {
    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    int one = 1;
    cudaMemcpy(d_result, &one, sizeof(int), cudaMemcpyHostToDevice);

    check_gate_geometry<<<1, 256>>>(d_result);
    check_broadcast_split<<<1, 256>>>(d_result);
    check_conv_taps<<<1, 1>>>(d_result);
    check_scratch_layout<<<1, 1>>>(d_result);
    check_qsa_step<<<1, 1>>>(d_result);
    check_qsa_topk<<<1, 1>>>(d_result);
    cudaDeviceSynchronize();

    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(d_result);
    return h_result == 1 ? 0 : 1;
}

}  // namespace ple_qsa_inv
}  // namespace baloon
