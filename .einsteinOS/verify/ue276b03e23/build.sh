#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="${BALOON_BUILD_DIR:-/tmp/baloon_unit_ue276_build}"
rm -rf "$OUT"; mkdir -p "$OUT"
COREX=/usr/local/corex
CLANG="$COREX/bin/clang++"
[ -x "$CLANG" ] || { echo "corex clang++ not found at $CLANG"; exit 2; }
CUF="-x cuda --cuda-gpu-arch=ivcore10 --cuda-path=$COREX -std=c++17 -D__ILUVATAR__ -I$COREX/include -Iinclude -Isrc -O2 -ffp-contract=off"
LDF="-L$COREX/lib64 -L$COREX/lib -lcudart -lpthread -lstdc++ -lm"
obj() { echo "$OUT/$(echo "$1" | sed 's#/#__#g').o"; }

echo "== lean modules =="
for m in GatedDeltaNetStep FusedGatedDeltaNet NativeGatedDeltaNet NativeGdnPreprocess; do
  f="lean/ue276/$m.lean"
  [ -s "$f" ] || { echo "missing $f"; exit 1; }
  if grep -qwE 'sorry|native_decide|admit' "$f"; then echo "unproved step in $f"; exit 1; fi
done

echo "== CUDA sources =="
CUDA_SOURCES=(
  src/kernels/cuda/ilu_native_gdn_pre.cu
  src/kernels/cuda/ilu_native_gdn.cu
  src/verify_kernels.cu
  src/ix_gdn.cu
  src/kernels/cuda/ix_gdn_port.cu
  src/kernels/gpu/verify_window_kernels.cu
)
for f in "${CUDA_SOURCES[@]}"; do
  [ -f "$f" ] || { echo "missing: $f"; exit 1; }
  echo "[cuda] $f"
  "$CLANG" $CUF -c "$f" -o "$(obj "$f")"
done

echo "== test source =="
cat > "$OUT/test_ue276_gpu.cu" << 'TESTCU'
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include "baloon/ilu_native_gdn.hpp"

static float cpu_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static float cpu_softplus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

int main() {
    int ndev = 0;
    cudaError_t e = cudaGetDeviceCount(&ndev);
    if (e != cudaSuccess || ndev == 0) { fprintf(stderr, "no GPU\n"); return 1; }
    cudaSetDevice(0);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // === TEST native_gdn_conv_silu (4 channels, d_conv=4) ===
    const int C = 4;
    float h_hist[C * 3], h_x[C], h_w[C * 4], h_out[C];
    for (int c = 0; c < C; ++c) {
        h_hist[c * 3 + 0] = 0.1f * (float)(c + 1);
        h_hist[c * 3 + 1] = 0.2f * (float)(c + 1);
        h_hist[c * 3 + 2] = 0.3f * (float)(c + 1);
        h_x[c] = 0.4f * (float)(c + 1);
        for (int t = 0; t < 4; ++t) h_w[c * 4 + t] = 0.25f;
    }
    float *d_hist, *d_x, *d_w, *d_out;
    cudaMalloc(&d_hist, C * 3 * sizeof(float));
    cudaMalloc(&d_x, C * sizeof(float));
    cudaMalloc(&d_w, C * 4 * sizeof(float));
    cudaMalloc(&d_out, C * sizeof(float));
    cudaMemcpy(d_hist, h_hist, C * 3 * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x, C * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, h_w, C * 4 * sizeof(float), cudaMemcpyHostToDevice);

    int rc = baloon::ilu_nat::native_gdn_conv_silu(d_hist, d_x, d_w, d_out, C, stream);
    cudaStreamSynchronize(stream);
    if (rc != 0) { fprintf(stderr, "conv_silu returned %d\n", rc); return 1; }
    cudaMemcpy(h_out, d_out, C * sizeof(float), cudaMemcpyDeviceToHost);
    float h_hist2[C * 3];
    cudaMemcpy(h_hist2, d_hist, C * 3 * sizeof(float), cudaMemcpyDeviceToHost);
    for (int c = 0; c < C; ++c) {
        float acc = h_hist[c * 3] * 0.25f + h_hist[c * 3 + 1] * 0.25f + h_hist[c * 3 + 2] * 0.25f + h_x[c] * 0.25f;
        float expected = acc * cpu_sigmoid(acc);
        if (fabsf(h_out[c] - expected) > 1e-4f) {
            fprintf(stderr, "conv_silu mismatch at c=%d: gpu=%f cpu=%f\n", c, h_out[c], expected);
            return 1;
        }
        // Check history slide: h1,h2,x
        if (fabsf(h_hist2[c * 3 + 0] - h_hist[c * 3 + 1]) > 1e-6f ||
            fabsf(h_hist2[c * 3 + 1] - h_hist[c * 3 + 2]) > 1e-6f ||
            fabsf(h_hist2[c * 3 + 2] - h_x[c]) > 1e-6f) {
            fprintf(stderr, "conv_silu history slide mismatch at c=%d\n", c);
            return 1;
        }
    }

    // === TEST native_gdn_beta_gate (sigmoid) ===
    const int N = 128;
    float h_raw[N], h_beta[N];
    for (int i = 0; i < N; ++i) h_raw[i] = -2.0f + 0.04f * (float)i;
    float *d_raw, *d_beta;
    cudaMalloc(&d_raw, N * sizeof(float));
    cudaMalloc(&d_beta, N * sizeof(float));
    cudaMemcpy(d_raw, h_raw, N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_beta, 0, N * sizeof(float));
    rc = baloon::ilu_nat::native_gdn_beta_gate(d_raw, d_beta, N, stream);
    cudaStreamSynchronize(stream);
    if (rc != 0) { fprintf(stderr, "beta_gate returned %d\n", rc); return 1; }
    cudaMemcpy(h_beta, d_beta, N * sizeof(float), cudaMemcpyDeviceToHost);
    { bool any_nonzero = false; for (int i = 0; i < N; ++i) if (h_beta[i] != 0.0f) { any_nonzero = true; break; }
      if (!any_nonzero) { fprintf(stderr, "beta_gate: output is all zeros (kernel did not write)\n"); return 1; } }
    for (int i = 0; i < N; ++i) {
        float expected = cpu_sigmoid(h_raw[i]);
        if (fabsf(h_beta[i] - expected) > 1e-5f) {
            fprintf(stderr, "beta_gate mismatch at %d: gpu=%f cpu=%f\n", i, h_beta[i], expected);
            return 1;
        }
    }

    // === TEST native_gdn_gate (softplus gate) ===
    float h_alpha[N], h_bias[N], h_aneg[N], h_gate[N];
    for (int i = 0; i < N; ++i) { h_alpha[i] = 0.1f * (float)i; h_bias[i] = 0.05f; h_aneg[i] = -1.0f; }
    float *d_alpha, *d_bias, *d_aneg, *d_gate;
    cudaMalloc(&d_alpha, N * sizeof(float));
    cudaMalloc(&d_bias, N * sizeof(float));
    cudaMalloc(&d_aneg, N * sizeof(float));
    cudaMalloc(&d_gate, N * sizeof(float));
    cudaMemcpy(d_alpha, h_alpha, N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_bias, h_bias, N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_aneg, h_aneg, N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_gate, 0, N * sizeof(float));
    rc = baloon::ilu_nat::native_gdn_gate(d_alpha, d_bias, d_aneg, d_gate, N, stream);
    cudaStreamSynchronize(stream);
    if (rc != 0) { fprintf(stderr, "gate returned %d\n", rc); return 1; }
    cudaMemcpy(h_gate, d_gate, N * sizeof(float), cudaMemcpyDeviceToHost);
    { bool any_nonzero = false; for (int i = 0; i < N; ++i) if (h_gate[i] != 0.0f) { any_nonzero = true; break; }
      if (!any_nonzero) { fprintf(stderr, "gate: output is all zeros (kernel did not write)\n"); return 1; } }
    for (int i = 0; i < N; ++i) {
        float v = h_alpha[i] + h_bias[i];
        float sp = cpu_softplus(v);
        float expected = sp * h_aneg[i];
        if (fabsf(h_gate[i] - expected) > 1e-3f) {
            fprintf(stderr, "gate mismatch at %d: gpu=%f cpu=%f\n", i, h_gate[i], expected);
            return 1;
        }
    }

    // === TEST native_gdn_l2_norm (1 row of 128) ===
    const int COLS = 128;
    float h_in[COLS], h_norm[COLS];
    for (int i = 0; i < COLS; ++i) h_in[i] = 0.1f * (float)(i + 1);
    float *d_in, *d_norm;
    cudaMalloc(&d_in, COLS * sizeof(float));
    cudaMalloc(&d_norm, COLS * sizeof(float));
    cudaMemcpy(d_in, h_in, COLS * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_norm, 0, COLS * sizeof(float));
    float eps = 1e-5f, scale = 1.0f / sqrtf(128.0f);
    rc = baloon::ilu_nat::native_gdn_l2_norm(d_in, d_norm, 1, eps, scale, stream);
    cudaStreamSynchronize(stream);
    if (rc != 0) { fprintf(stderr, "l2_norm returned %d\n", rc); return 1; }
    cudaMemcpy(h_norm, d_norm, COLS * sizeof(float), cudaMemcpyDeviceToHost);
    { bool any_nonzero = false; for (int i = 0; i < COLS; ++i) if (h_norm[i] != 0.0f) { any_nonzero = true; break; }
      if (!any_nonzero) { fprintf(stderr, "l2_norm: output is all zeros (kernel did not write)\n"); return 1; } }
    float ss = 0.0f;
    for (int i = 0; i < COLS; ++i) ss += h_in[i] * h_in[i];
    float l2_inv = 1.0f / sqrtf(ss + eps) * scale;
    // only check approximately: rsqrt precision
    for (int i = 0; i < COLS; ++i) {
        float expected = h_in[i] * l2_inv;
        if (fabsf(h_norm[i] - expected) / (fabsf(expected) + 1e-8f) > 1e-2f) {
            fprintf(stderr, "l2_norm mismatch at %d: gpu=%f cpu=%f\n", i, h_norm[i], expected);
            return 1;
        }
    }

    cudaFree(d_hist); cudaFree(d_x); cudaFree(d_w); cudaFree(d_out);
    cudaFree(d_raw); cudaFree(d_beta);
    cudaFree(d_alpha); cudaFree(d_bias); cudaFree(d_aneg); cudaFree(d_gate);
    cudaFree(d_in); cudaFree(d_norm);
    cudaStreamDestroy(stream);
    printf("smoke: ok\n");
    return 0;
}
TESTCU
echo "[cuda] test_ue276_gpu.cu"
"$CLANG" $CUF -c "$OUT/test_ue276_gpu.cu" -o "$(obj test_ue276_gpu.cu)"
echo "[link] test_ue276_gpu"
"$CLANG" "$(obj test_ue276_gpu.cu)" "$(obj src/kernels/cuda/ilu_native_gdn_pre.cu)" "$(obj src/kernels/cuda/ilu_native_gdn.cu)" \
  -o "$OUT/test_ue276_gpu" -rdynamic $LDF

echo "build: ok"
