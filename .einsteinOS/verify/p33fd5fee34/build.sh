#!/bin/bash
# Unit p33fd5fee34 (15 native CUDA kernels in src/kernels/cuda/:
#   bf16_gemv, dequant_bf16, native_bf16, native_gdn, native_gr_norm, native_gr_postops,
#   native_moe, native_ple_postops, native_qsa, native_qsa_indexer, native_rope, native_router,
#   s2_gemv_fast, s2_gemv_q8, s2_gemv_quads).
# Compiles each .cu with the corex clang++ (ivcore10/wave64) and builds a GPU smoke-test binary.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="${BALOON_BUILD_DIR:-/tmp/baloon_unit_p33f_build}"
rm -rf "$OUT"; mkdir -p "$OUT"
COREX=/usr/local/corex
CLANG="$COREX/bin/clang++"
[ -x "$CLANG" ] || { echo "corex clang++ not found at $CLANG"; exit 2; }
CUFLAGS="-x cuda --cuda-gpu-arch=ivcore10 --cuda-path=$COREX -std=c++17 -D__ILUVATAR__ -I$COREX/include -Isrc -Isrc/cu -Isrc/kernels/gpu -Itests -Iinclude -O2"

# ---- compile the 15 port-table CUDA sources ----
CUDA_SOURCES=(
  src/kernels/cuda/bf16_gemv.cu
  src/kernels/cuda/dequant_bf16.cu
  src/kernels/cuda/native_bf16.cu
  src/kernels/cuda/native_gdn.cu
  src/kernels/cuda/native_gr_norm.cu
  src/kernels/cuda/native_gr_postops.cu
  src/kernels/cuda/native_moe.cu
  src/kernels/cuda/native_ple_postops.cu
  src/kernels/cuda/native_qsa.cu
  src/kernels/cuda/native_qsa_indexer.cu
  src/kernels/cuda/native_rope.cu
  src/kernels/cuda/native_router.cu
  src/kernels/cuda/s2_gemv_fast.cu
  src/kernels/cuda/s2_gemv_q8.cu
  src/kernels/cuda/s2_gemv_quads.cu
)
for f in "${CUDA_SOURCES[@]}"; do
  [ -f "$f" ] || { echo "missing: $f"; exit 1; }
  echo "[cuda] $f"
  "$CLANG" $CUFLAGS -c "$f" -o "$OUT/$(echo "$f" | sed 's#/#__#g').o"
done

# ---- build GPU smoke-test binary ----
echo "[build] $OUT/test_p33f"
cat > "$OUT/test_p33f.cu" << 'TESTEOF'
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include "baloon/kg_kernels.hpp"

static bool ok(cudaError_t e, const char* tag) {
    if (e == cudaSuccess) return true;
    fprintf(stderr, "FAIL %s: %s\n", tag, cudaGetErrorString(e));
    return false;
}

static float* dev_alloc(size_t n) {
    float* p = nullptr;
    if (cudaMalloc(&p, n * sizeof(float)) != cudaSuccess) return nullptr;
    cudaMemset(p, 0, n * sizeof(float));
    return p;
}

int main() {
    cudaError_t e = cudaSetDevice(0);
    if (e != cudaSuccess) {
        fprintf(stderr, "cudaSetDevice(0): %s\n", cudaGetErrorString(e));
        return 1;
    }
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("GPU 0: %s\n", prop.name);

    bool pass = true;

    // ---- native_moe_combine: 2 experts, 64 dims ----
    {
        const int NE = 2, D = 64;
        float *parts = dev_alloc(NE * D), *w = dev_alloc(NE), *out = dev_alloc(D);
        float hw[NE] = {0.5f, 0.5f};
        cudaMemcpy(w, hw, NE * sizeof(float), cudaMemcpyHostToDevice);
        // parts all 1.0 -> out all 1.0
        float ones[NE * D]; for (int i = 0; i < NE * D; ++i) ones[i] = 1.0f;
        cudaMemcpy(parts, ones, NE * D * sizeof(float), cudaMemcpyHostToDevice);
        pass &= ok(baloon::kg::native_moe_combine(parts, w, nullptr, out, D, NE, 0, 0), "moe_combine");
        cudaDeviceSynchronize();
        float host[D]; cudaMemcpy(host, out, D * sizeof(float), cudaMemcpyDeviceToHost);
        if (fabsf(host[0] - 1.0f) > 0.01f) { fprintf(stderr, "FAIL moe_combine: out[0]=%.4f\n", host[0]); pass = false; }
        else printf("native_moe_combine: ok\n");
        cudaFree(parts); cudaFree(w); cudaFree(out);
    }

    // ---- native_router_top10: 1 token, 4 experts, top-2 ----
    {
        const int NT = 1, NE = 4, K = 2;
        float *logits = dev_alloc(NT * NE);
        int32_t *ids; cudaMalloc(&ids, NT * K * sizeof(int32_t));
        float *wts = dev_alloc(NT * K);
        float hl[NE] = {1.0f, 2.0f, 0.5f, 1.5f};
        cudaMemcpy(logits, hl, NE * sizeof(float), cudaMemcpyHostToDevice);
        pass &= ok(baloon::kg::native_router_top10(logits, NT, NE, K, ids, wts, 0), "router_top10");
        cudaDeviceSynchronize();
        int32_t hids[K]; cudaMemcpy(hids, ids, K * sizeof(int32_t), cudaMemcpyDeviceToHost);
        // top-2 should be experts 1 and 3 (logits 2.0 and 1.5)
        if (hids[0] != 1) { fprintf(stderr, "FAIL router: ids[0]=%d (expected 1)\n", hids[0]); pass = false; }
        else printf("native_router_top10: ok (top expert=%d)\n", hids[0]);
        cudaFree(logits); cudaFree(ids); cudaFree(wts);
    }

    // ---- native_qsa_gate_apply: n=128, sigmoid gate ----
    {
        const int N = 128;
        float *out = dev_alloc(N), *gv = dev_alloc(N);
        float ho[N], hg[N];
        for (int i = 0; i < N; ++i) { ho[i] = 1.0f; hg[i] = 0.0f; }  // sigmoid(0)=0.5 -> out=0.5
        cudaMemcpy(out, ho, N * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(gv, hg, N * sizeof(float), cudaMemcpyHostToDevice);
        pass &= ok(baloon::kg::native_qsa_gate_apply(out, gv, N, 0), "qsa_gate_apply");
        cudaDeviceSynchronize();
        cudaMemcpy(ho, out, N * sizeof(float), cudaMemcpyDeviceToHost);
        if (fabsf(ho[0] - 0.5f) > 0.01f) { fprintf(stderr, "FAIL qsa_gate: out[0]=%.4f\n", ho[0]); pass = false; }
        else printf("native_qsa_gate_apply: ok\n");
        cudaFree(out); cudaFree(gv);
    }

    // ---- native_qsa_rms_norm_weighted: 4 rows, 64 cols ----
    {
        const int R = 4, C = 64;
        float *x = dev_alloc(R * C), *w = dev_alloc(C);
        float hx[R * C], hw[C];
        for (int i = 0; i < R * C; ++i) hx[i] = 1.0f;
        for (int i = 0; i < C; ++i) hw[i] = 1.0f;
        cudaMemcpy(x, hx, R * C * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(w, hw, C * sizeof(float), cudaMemcpyHostToDevice);
        pass &= ok(baloon::kg::native_qsa_rms_norm_weighted(x, w, R, C, 1e-6f, 0), "qsa_norm");
        cudaDeviceSynchronize();
        cudaMemcpy(hx, x, R * C * sizeof(float), cudaMemcpyDeviceToHost);
        // rms([1,1,...,1]) = 1, so out = 1*1*1 = 1
        if (fabsf(hx[0] - 1.0f) > 0.01f) { fprintf(stderr, "FAIL qsa_norm: x[0]=%.4f\n", hx[0]); pass = false; }
        else printf("native_qsa_rms_norm_weighted: ok\n");
        cudaFree(x); cudaFree(w);
    }

    // ---- native_qsa_indexer_append: pos=0, D=128 ----
    {
        const int CAP = 4, D = 128;
        float *cache = dev_alloc(CAP * D), *norms = dev_alloc(CAP), *key = dev_alloc(D);
        float hk[D]; for (int i = 0; i < D; ++i) hk[i] = 1.0f;
        cudaMemcpy(key, hk, D * sizeof(float), cudaMemcpyHostToDevice);
        pass &= ok(baloon::kg::native_qsa_indexer_append(cache, norms, key, 0, CAP, 0), "qsa_indexer");
        cudaDeviceSynchronize();
        float hn[1]; cudaMemcpy(hn, norms, sizeof(float), cudaMemcpyDeviceToHost);
        // norm of [1,1,...,1]_128 = sqrt(128)
        if (fabsf(hn[0] - sqrtf(128.f)) > 0.1f) { fprintf(stderr, "FAIL indexer: norm=%.4f\n", hn[0]); pass = false; }
        else printf("native_qsa_indexer_append: ok (norm=%.4f)\n", hn[0]);
        cudaFree(cache); cudaFree(norms); cudaFree(key);
    }

    // ---- native_ple_postops: rows=1 cols=1, verifying all three kernels ----
    // gate_kernel:         t_out[0] = gelu_tanh(gate_in=1)*ple(=1) ≈ 0.841
    // conv_residual_kernel: out[0]  = resid(=0.5) + proj(=1)*rms_inv*nw(=1) ≈ 1.5
    // broadcast_kernel:    out[0]  *= scalar(=2) → 3.0
    // With any of these stubbed: t_out or out stays 0 → value checks fail.
    {
        float hgi = 1.0f, hple = 1.0f, hproj = 1.0f, hnw = 1.0f;
        float hresid = 0.5f, hls = 2.0f, hzero = 0.0f;
        float *d_gi, *d_ple, *d_tout, *d_proj, *d_nw, *d_resid, *d_ls, *d_out;
        cudaMalloc(&d_gi,    4); cudaMalloc(&d_ple,   4);
        cudaMalloc(&d_tout,  4); cudaMalloc(&d_proj,  4);
        cudaMalloc(&d_nw,    4); cudaMalloc(&d_resid, 4);
        cudaMalloc(&d_ls,    4); cudaMalloc(&d_out,   4);
        cudaMemcpy(d_gi,    &hgi,    4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_ple,   &hple,   4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_tout,  &hzero,  4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_proj,  &hproj,  4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_nw,    &hnw,    4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_resid, &hresid, 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_ls,    &hls,    4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_out,   &hzero,  4, cudaMemcpyHostToDevice);
        pass &= ok(baloon::kg::native_ple_postops(d_gi, d_ple, d_tout, d_proj, d_nw,
                                                   d_resid, d_ls, d_out,
                                                   1, 1, 1e-6f, 0), "ple_postops");
        cudaDeviceSynchronize();
        float r_tout = 0.f, r_out = 0.f;
        cudaMemcpy(&r_tout, d_tout, 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(&r_out,  d_out,  4, cudaMemcpyDeviceToHost);
        // gate_kernel: gelu_tanh(1.0)*1.0 ≈ 0.841
        if (fabsf(r_tout - 0.841f) > 0.05f) {
            fprintf(stderr, "FAIL ple gate_kernel: t_out=%.4f (expected≈0.841)\n", r_tout);
            pass = false;
        } else printf("ple_postops gate_kernel: ok (t_out=%.4f)\n", r_tout);
        // conv_residual_kernel+broadcast_kernel: 0.5+1*1*1=1.5, *2=3.0
        if (fabsf(r_out - 3.0f) > 0.1f) {
            fprintf(stderr, "FAIL ple conv+broadcast: out=%.4f (expected≈3.0)\n", r_out);
            pass = false;
        } else printf("ple_postops conv+broadcast: ok (out=%.4f)\n", r_out);
        cudaFree(d_gi); cudaFree(d_ple); cudaFree(d_tout);
        cudaFree(d_proj); cudaFree(d_nw); cudaFree(d_resid);
        cudaFree(d_ls); cudaFree(d_out);
    }

    // ---- native_gdn_step: S=128, h_k=1, h_v=1 ----
    {
        cudaStream_t s; cudaStreamCreate(&s);
        const int S = 128, HK = 1, HV = 1;
        const size_t st_sz = (size_t)S * HV * S * sizeof(float);
        float *state, *q, *k, *v, *gate, *beta, *o_buf;
        cudaMalloc(&state, st_sz); cudaMemset(state, 0, st_sz);
        cudaMalloc(&q, S * HK * sizeof(float)); cudaMemset(q, 0, S * HK * sizeof(float));
        cudaMalloc(&k, S * HK * sizeof(float)); cudaMemset(k, 0, S * HK * sizeof(float));
        cudaMalloc(&v, S * HV * sizeof(float)); cudaMemset(v, 0, S * HV * sizeof(float));
        cudaMalloc(&gate, HV * sizeof(float)); cudaMemset(gate, 0, HV * sizeof(float));
        cudaMalloc(&beta, HV * sizeof(float));
        float hbeta[1] = {1.0f}; cudaMemcpy(beta, hbeta, sizeof(float), cudaMemcpyHostToDevice);
        cudaMalloc(&o_buf, S * HV * sizeof(float));
        pass &= ok(baloon::kg::native_gdn_step(state, q, k, v, gate, beta, o_buf, S, HK, HV, s), "gdn_step");
        cudaStreamSynchronize(s);
        printf("native_gdn_step: ok\n");
        cudaStreamDestroy(s);
        cudaFree(state); cudaFree(q); cudaFree(k); cudaFree(v);
        cudaFree(gate); cudaFree(beta); cudaFree(o_buf);
    }

    if (!pass) { printf("FAIL\n"); return 1; }
    printf("UNIT 33 TESTS PASSED\n");
    return 0;
}
TESTEOF

"$CLANG" $CUFLAGS -c "$OUT/test_p33f.cu" -o "$OUT/test_p33f.o"
"$CLANG" --cuda-gpu-arch=ivcore10 --cuda-path="$COREX" \
  "$OUT/test_p33f.o" \
  "$OUT/src__kernels__cuda__native_moe.cu.o" \
  "$OUT/src__kernels__cuda__native_router.cu.o" \
  "$OUT/src__kernels__cuda__native_qsa.cu.o" \
  "$OUT/src__kernels__cuda__native_qsa_indexer.cu.o" \
  "$OUT/src__kernels__cuda__native_ple_postops.cu.o" \
  "$OUT/src__kernels__cuda__native_gdn.cu.o" \
  -L"$COREX/lib" -lcudart -lstdc++ -lm \
  -o "$OUT/test_p33f"
echo "build: ok"
