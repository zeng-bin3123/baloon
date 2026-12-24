#!/bin/bash
# Unit pa5fd68c24c: runs device_main which opens GPU devices (cudaSetDevice + cudaGetDeviceProperties).
# Also tests DeviceArena alloc/free and poison_kernel launch on the real GPU.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="${BALOON_TEST_DIR:-/tmp/baloon_unit_pa5fd_test}"
rm -rf "$OUT"; mkdir -p "$OUT"
COREX=/usr/local/corex
CLANG="$COREX/bin/clang++"
[ -x "$CLANG" ] || { echo "corex toolchain missing at $CLANG"; exit 2; }
CUFLAGS="-x cuda --cuda-gpu-arch=ivcore10 --cuda-path=$COREX -std=c++17 -D__ILUVATAR__ -I$COREX/include -Isrc -Iinclude -O2"
rc=0

# ---- build device_main from source -------------------------------------------------------
echo "== build device_main =="
"$CLANG" $CUFLAGS -c src/core/device.cu -o "$OUT/device.cu.o" || { echo "COMPILE FAILED device.cu"; exit 1; }
"$CLANG" $CUFLAGS -c src/core/device_main.cpp -o "$OUT/device_main.o" || { echo "COMPILE FAILED device_main.cpp"; exit 1; }
"$CLANG" "$OUT/device.cu.o" "$OUT/device_main.o" -o "$OUT/device_main" \
  -L"$COREX/lib64" -lcudart -lpthread || { echo "LINK FAILED device_main"; exit 1; }

# ---- run device_main: it calls cudaSetDevice which opens /dev/iluvatar* -------------------
echo "== run device_main =="
"$OUT/device_main" 2>&1 | tee "$OUT/device_main.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "device_main FAILED"; rc=1; }
grep -q "devices:" "$OUT/device_main.log" || { echo "no device listing in output"; rc=1; }

# ---- build and run arena+poison smoke test ------------------------------------------------
echo "== build arena+poison smoke test =="
cat > "$OUT/smoke_test.cu" << 'CUEOF'
#include "baloon/core_device_cu.hpp"
#include "baloon/device_launch.cuh"
#include <cstdio>
#include <cstdlib>
#include <cstring>

int main() {
    // Open device 0
    cudaError_t e = cudaSetDevice(0);
    if (e != cudaSuccess) { std::fprintf(stderr, "cudaSetDevice failed\n"); return 1; }

    // Test device_info
    baloon::cu::DevInfo d = baloon::cu::device_info(0);
    if (!d.valid) { std::fprintf(stderr, "device_info returned invalid\n"); return 1; }
    std::printf("device_info: %s total=%lu MPs=%d\n", d.name.c_str(), (unsigned long)d.total_mem, d.mp_count);

    // Test DeviceArena: allocate 4096 bytes
    baloon::cu::DeviceArena arena(4096);
    if (!arena.valid()) { std::fprintf(stderr, "arena not valid\n"); return 1; }
    void* p = arena.alloc(1024);
    if (!p) { std::fprintf(stderr, "arena alloc failed\n"); return 1; }
    std::printf("arena: cap=%lu used=%lu alloc=%p\n", (unsigned long)arena.capacity(), (unsigned long)arena.used(), p);

    // Test poison_kernel: zero the buffer first, then write 0xDE, then verify.
    // If poison_kernel is a no-op the buffer stays zeroed and this test fails.
    char* dp = (char*)arena.alloc(256);
    if (!dp) { std::fprintf(stderr, "second alloc failed\n"); return 1; }
    cudaMemset(dp, 0x00, 256);
    cudaDeviceSynchronize();
    launch_poison_kernel(dp, 256);
    cudaDeviceSynchronize();
    char host[256];
    std::memset(host, 0x00, 256);
    cudaMemcpy(host, dp, 256, cudaMemcpyDeviceToHost);
    int correct = 0;
    for (int i = 0; i < 256; ++i) {
        if ((unsigned char)host[i] == 0xDE) ++correct;
    }
    if (correct != 256) {
        std::fprintf(stderr, "poison_kernel: only %d/256 bytes are 0xDE (expected all 256)\n", correct);
        return 1;
    }
    std::printf("poison_kernel: 256/256 bytes == 0xDE (verified against zeroed baseline)\n");

    // Test check with cudaSuccess (should not abort)
    baloon::cu::check(cudaSuccess);

    std::printf("SMOKE PASSED\n");
    return 0;
}
CUEOF
"$CLANG" $CUFLAGS -c "$OUT/smoke_test.cu" -o "$OUT/smoke_test.o" || { echo "COMPILE FAILED smoke_test"; exit 1; }
"$CLANG" "$OUT/device.cu.o" "$OUT/smoke_test.o" -o "$OUT/smoke_test" \
  -L"$COREX/lib64" -lcudart -lpthread || { echo "LINK FAILED smoke_test"; exit 1; }

echo "== run smoke test =="
"$OUT/smoke_test" 2>&1 | tee "$OUT/smoke.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "smoke test FAILED"; rc=1; }
grep -q "SMOKE PASSED" "$OUT/smoke.log" || { echo "smoke test did not report PASSED"; rc=1; }

[ $rc -eq 0 ] && echo "ALL TESTS PASSED" || echo "TESTS FAILED"
exit $rc
