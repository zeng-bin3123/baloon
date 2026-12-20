#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="${BALOON_BUILD_DIR:-/tmp/baloon_unit_ue2db_build}"
rm -rf "$OUT"; mkdir -p "$OUT"
COREX=/usr/local/corex
CLANG="$COREX/bin/clang++"
[ -x "$CLANG" ] || { echo "corex clang++ not found at $CLANG"; exit 2; }
CUF="-x cuda --cuda-gpu-arch=ivcore10 --cuda-path=$COREX -std=c++17 -D__ILUVATAR__ -I$COREX/include -Iinclude -Isrc -Isrc/kernels/gpu -Itests -O2 -ffp-contract=off"
LDF="-L$COREX/lib64 -L$COREX/lib -lcudart -lpthread -lstdc++ -lm"
obj() { echo "$OUT/$(echo "$1" | sed 's#/#__#g').o"; }

echo "== lean modules =="
for m in GdnLayerComposition FusedGatedDeltaNet GatedDeltaNetStep NativeGatedDeltaNet NativeGdnPreprocess; do
  f="lean/ue2db/$m.lean"
  [ -s "$f" ] || { echo "missing $f"; exit 1; }
  if grep -qwE 'sorry|native_decide|admit' "$f"; then echo "unproved step in $f"; exit 1; fi
done

echo "== CUDA sources =="
CUDA_SOURCES=(
  src/kernels/gpu/gdn_core.cu
  src/kernels/gpu/gdn_fused.cu
  src/kernels/gpu/gdn_native_pre.cu
  src/kernels/gpu/verify_window_kernels.cu
)
for f in "${CUDA_SOURCES[@]}"; do
  [ -f "$f" ] || { echo "missing: $f"; exit 1; }
  echo "[cuda] $f"
  "$CLANG" $CUF -c "$f" -o "$(obj "$f")"
done

echo "== test source =="
cat > "$OUT/test_ue2db_gpu.cu" << 'TESTCU'
#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>
namespace baloon { namespace kg {
cudaError_t gdn_beta_gate(float* beta, int n, cudaStream_t s);
cudaError_t gdn_step(float* state, const float* q, const float* k, const float* v,
                     const float* gate, const float* beta, float* o, int S, int h_k, int h_v, cudaStream_t s);
cudaError_t fused_gdn_ab(const float* a, const float* b, const float* a_log, const float* dt_bias,
                         float* beta, float* g, int n, cudaStream_t s);
cudaError_t native_gdn_beta_gate(float* beta, int n, cudaStream_t s);
}}
namespace baloon { namespace vwin {
int broadcast_streams(const float* x, float* R, int T, int n, int hc, void* stream);
int dense_steps(int32_t* steps, int c0, int T, void* stream);
}}
static float cpu_sig(float x) { return 1.f / (1.f + expf(-x)); }
int main() {
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd == 0) { fprintf(stderr, "no GPU\n"); return 1; }
    cudaSetDevice(0);
    cudaStream_t s; cudaStreamCreate(&s);
    const int N = 48;
    float hin[48], hout[48]; float* db;
    cudaMalloc(&db, N * sizeof(float));
    for (int i = 0; i < N; ++i) hin[i] = -3.f + .125f * (float)i;
    cudaMemcpy(db, hin, N * sizeof(float), cudaMemcpyHostToDevice);
    baloon::kg::gdn_beta_gate(db, N, s);
    cudaStreamSynchronize(s);
    cudaMemcpy(hout, db, N * sizeof(float), cudaMemcpyDeviceToHost);
    for (int i = 0; i < N; ++i) {
        if (fabsf(hout[i] - cpu_sig(hin[i])) > 1e-5f) { fprintf(stderr, "beta_gate fail %d\n", i); return 1; }
    }
    cudaMemcpy(db, hin, N * sizeof(float), cudaMemcpyHostToDevice);
    baloon::kg::native_gdn_beta_gate(db, N, s);
    cudaStreamSynchronize(s);
    cudaMemcpy(hout, db, N * sizeof(float), cudaMemcpyDeviceToHost);
    for (int i = 0; i < N; ++i) {
        if (fabsf(hout[i] - cpu_sig(hin[i])) > 1e-5f) { fprintf(stderr, "native_beta fail %d\n", i); return 1; }
    }
    float ha[16], hb[16], hal[16], hdt[16], hbeta[16], hg[16];
    float *da, *dbb, *dal, *ddt, *dbeta, *dg;
    for (int i = 0; i < 16; ++i) { ha[i] = .1f*i; hb[i] = -1.f+.2f*i; hal[i] = -1.f; hdt[i] = .5f; }
    cudaMalloc(&da, 64); cudaMalloc(&dbb, 64); cudaMalloc(&dal, 64);
    cudaMalloc(&ddt, 64); cudaMalloc(&dbeta, 64); cudaMalloc(&dg, 64);
    cudaMemcpy(da, ha, 64, cudaMemcpyHostToDevice); cudaMemcpy(dbb, hb, 64, cudaMemcpyHostToDevice);
    cudaMemcpy(dal, hal, 64, cudaMemcpyHostToDevice); cudaMemcpy(ddt, hdt, 64, cudaMemcpyHostToDevice);
    baloon::kg::fused_gdn_ab(da, dbb, dal, ddt, dbeta, dg, 16, s);
    cudaStreamSynchronize(s);
    cudaMemcpy(hbeta, dbeta, 64, cudaMemcpyDeviceToHost);
    for (int i = 0; i < 16; ++i) {
        if (fabsf(hbeta[i] - cpu_sig(hb[i])) > 1e-4f) { fprintf(stderr, "fused_ab fail %d\n", i); return 1; }
    }
    float hx[4] = {1,2,3,4}, hR[12]; float *dx, *dR;
    cudaMalloc(&dx, 16); cudaMalloc(&dR, 48);
    cudaMemcpy(dx, hx, 16, cudaMemcpyHostToDevice); cudaMemset(dR, 0, 48);
    baloon::vwin::broadcast_streams(dx, dR, 1, 4, 3, s);
    cudaStreamSynchronize(s);
    cudaMemcpy(hR, dR, 48, cudaMemcpyDeviceToHost);
    for (int c = 0; c < 3; ++c)
        for (int d = 0; d < 4; ++d)
            if (fabsf(hR[c*4+d] - hx[d]) > 1e-6f) { fprintf(stderr, "bcast fail\n"); return 1; }
    int32_t hst[8]; int32_t *dst;
    cudaMalloc(&dst, 32);
    baloon::vwin::dense_steps(dst, 5, 2, s);
    cudaStreamSynchronize(s);
    cudaMemcpy(hst, dst, 32, cudaMemcpyDeviceToHost);
    if (hst[0]!=5||hst[1]!=6||hst[2]!=1||hst[3]!=6) { fprintf(stderr, "steps fail\n"); return 1; }
    cudaFree(db); cudaFree(da); cudaFree(dbb); cudaFree(dal); cudaFree(ddt);
    cudaFree(dbeta); cudaFree(dg); cudaFree(dx); cudaFree(dR); cudaFree(dst);
    cudaStreamDestroy(s);
    printf("smoke: ok\n");
    return 0;
}
TESTCU
echo "[cuda] test_ue2db_gpu.cu"
"$CLANG" $CUF -c "$OUT/test_ue2db_gpu.cu" -o "$(obj test_ue2db_gpu.cu)"
echo "[link] test_ue2db_gpu"
"$CLANG" "$(obj test_ue2db_gpu.cu)" \
  "$(obj src/kernels/gpu/gdn_core.cu)" \
  "$(obj src/kernels/gpu/gdn_fused.cu)" \
  "$(obj src/kernels/gpu/gdn_native_pre.cu)" \
  "$(obj src/kernels/gpu/verify_window_kernels.cu)" \
  -o "$OUT/test_ue2db_gpu" -rdynamic $LDF

echo "build: ok"
