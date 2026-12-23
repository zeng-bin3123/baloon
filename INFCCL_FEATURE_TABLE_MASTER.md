# infccl for BI-V100 — Master PM Feature Table (v19)

> **Source**: Niko1221/Strata (**9073 commits**, 2026-09-24 → 2026-11-28, HEAD `8db8753d`)
> **Target**: Iluvatar BI-V100 (ivcore10) — zeng-bin3123/baloon & zeng-bin3123/ikun
> **Model**: Qwen3.6-35B-A3B (MoE 256 experts, top-8, 36 layers, TP=4, 4× BI-V100 PCIe)
> **This document** is the single PM reference. Delta docs (v2–v19) are inputs; this table is the output.
> **Engineer rule**: take issues from §3 in rank order. Never guess — the Strata SHA is the ground truth.

---

## §1. Build Environment (Hard Facts — from zeng-bin3123/baloon main)

### Hardware

| Item | Value |
|------|-------|
| GPU | 4× Iluvatar BI-V100, **32 GB HBM2** each (128 GB total) |
| Architecture | **ivcore10** — NOT ivcore11 (compiles but produces wrong results) |
| IX-ML / Driver | 3.2.3 / 3.2.1 |
| CUDA compat | **10.2** (max) |
| warpSize | **64** (wave64, same as AMD gfx906) |
| Interconnect | **PCIe only** — no NVLink, no CUDA IPC |
| FP16 tensor cores | YES (HMMA.884 = `mma.sync m8n8k4`) via `libcutlass.so` |
| BF16 tensor cores | **NO** — BF16 → FP16 conversion required |
| Closest NVIDIA arch | Volta / sm_70 |
| Closest AMD arch | gfx906 (wave64) |

### Compiler Toolchain

```makefile
# Sourced from ENV.md via tools/ix_env.sh — single source of truth
CXX      := /usr/local/corex/bin/clang++    # real compiler: clang-16
ARCH     := ivcore10
CUDAPATH := /usr/local/corex

# Standard compile (executables / test binaries):
CFLAGS   := -x cuda --cuda-gpu-arch=ivcore10 --cuda-path=/usr/local/corex \
            -I/usr/local/corex/include -O2
LDFLAGS  := -L/usr/local/corex/lib64 -lcudart -lpthread

# Shared library (.so):
SOFLAGS  := -x cuda --cuda-gpu-arch=ivcore10 --cuda-path=/usr/local/corex \
            -std=c++17 -O3 \
            -D__ILUVATAR__ -D__ILUVATAR_WORKAROUND__ -D__ILUVATAR_DIAG__ \
            -cl-single-precision-constant -fPIC \
            -mllvm --bonus-inst-threshold=0 -shared \
            -I/usr/local/corex/include -L/usr/local/corex/lib64 -lcudart
```

> **CRITICAL**: `/usr/local/corex/bin/nvcc` is a **194-byte wrapper script**, NOT real nvcc. Always use `clang++` directly with `-x cuda`.
> Alternate `--cuda-path` if versioned SDK: `/usr/local/corex-3.2.3`

### Known BI-V100 Limitations (port rules)

| Limitation | Workaround | Strata reference |
|------------|------------|-----------------|
| `__threadfence_system()` not supported | `__threadfence()` or host barriers | AllReduce, fused GR kernels |
| `cudaIpcGetMemHandle` not supported | `cudaMemcpyPeer` | Multi-GPU comm path |
| CUDA compat 10.2 max | No `cooperative_groups` advanced, no `cudaLaunchKernelEx` (PDL) | Skip PDL (D19-7) |
| warpSize = 64 | All `__shfl_*` must use width-64 form via `ix_shfl_*` in `ix_compat.h` | `ix_compat.h` |
| No BF16 tensor cores | Use FP16 TC (HMMA.884); convert BF16→FP16 before matmul | `skwmma.hip.h` (D18-7) |
| `__shfl_sync` NVIDIA mask (`0xffffffffu`) | Use `ix_shfl_xor32` for 32-lane half-wave reductions; never 64-bit mask | `FUSED_GR_WAVE64_AUDIT.md` |
| No NVLink | PCIe-only AllReduce; no P2P via IPC | infccl comm design |
| `__activemask()` returns 64-bit | Never use 32-bit popcount on it | `ix_compat.h` |

### Available Libraries (`/usr/local/corex/lib64/`)

| Library | Purpose |
|---------|---------|
| `libcublas.so`, `libcublasLt.so` | FP16 TC GEMM (`cublasGemmEx(CUDA_R_16F, CUDA_R_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP)`) |
| `libcudart.so`, `libcuda.so` | CUDA runtime |
| `libcudnn.so` | cuDNN |
| `libcutlass.so` | CUTLASS (HMMA.884 paths confirmed usable) |
| `libixattn.so` | ixformer flash attention |
| `libcuinfer.so` | inference lib |
| `libibverbs.so` | RDMA verbs |

### ixformer SDK (import ixformer)

```python
flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False)
flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, ...)
fused_add_rms_norm(input, residual, weight, eps=1e-05)
silu_and_mul(input, output=None)
rms_norm(input, weight, output=None, eps=1e-06)
rotary_embedding(...)
scaled_dot_product_attention(query, key, value, ...)
# NOT available: topk, moe, expert, gate ops → must implement in baloon/src/
```

### Probe & Build Shell Commands

```bash
# Toolchain probe
head -c 20 /usr/local/corex/bin/nvcc | xxd | head -1          # confirm 194-byte wrapper
stat -c "clang-16 size: %s bytes" /usr/local/corex/bin/clang-16
grep -E 'CUDART_VERSION|CUDA_VERSION' /usr/local/corex/include/cuda_runtime_api.h | head -3

# Hardware probe (compile & run)
CXX=/usr/local/corex/bin/clang++
FLAGS="-x cuda --cuda-gpu-arch=ivcore10 --cuda-path=/usr/local/corex-3.2.3 \
       -L/usr/local/corex/lib64 -lcudart -I/usr/local/corex/include"
$CXX $FLAGS tests/probe_hw.cu -o /tmp/probe_hw && CUDA_VISIBLE_DEVICES=0,1,2,3 /tmp/probe_hw

# GPU status
ixsmi                       # like nvidia-smi
ixsmi -q                    # detailed
ixsmi topo -m               # topology
ixsmi -L | grep -c GPU      # count

# Standard build (using ix_env.sh)
source tools/ix_env.sh
ix_build src/ix_mmvq_wave.cu /tmp/test_mmvq $EXTRA_FLAGS
# or directly:
/usr/local/corex/bin/clang++ -x cuda --cuda-gpu-arch=ivcore10 \
  --cuda-path=/usr/local/corex -I/usr/local/corex/include \
  -std=c++17 -D__ILUVATAR__ -O2 -Isrc -Itests \
  tests/test_mmvq_wave.cu -o /tmp/test_mmvq \
  -L/usr/local/corex/lib64 -lcudart -lpthread
```

---

## §2. What is Already Built (Phase 1 — zeng-bin3123/baloon main)

| File | Strata source | Status | Test |
|------|--------------|--------|------|
| `src/ix_compat.h` | — (hand-written) | ✅ DONE | n/a |
| `src/ix_q81_div.h` | ggml Q8_1 div | ✅ DONE | inline |
| `src/ix_mmvq_wave.cu` | `native_mmvq.cu` (Q8_0) | ✅ DONE, wave64 | `tests/test_mmvq_wave.cu` |
| `src/ix_gdn.cu` | `gdn.cu` (gdn_step, gdn_conv, gdn_l2_norm, gdn_beta_gate, gdn_out_norm) | ✅ DONE | `tests/test_gdn.cu` |
| `src/ix_router_top10_wave.cu` | `router_top10.cu` (wave64 path) | ✅ DONE | `tests/test_router.cu` |
| `src/ix_native_moe.cu` | `native_moe.cu` | ✅ DONE | `tests/test_moe_combine.cu` |
| `src/ix_moe_combine.cu` | `shared_expert.cu::moe_combine_kernel` | ✅ DONE | `tests/test_moe_combine.cu` |
| `src/ix_shared_expert.cu` | `shared_expert.cu` (swiglu, scalar_gate, scale) | ✅ DONE | `tests/test_shared_expert.cu` |
| `src/ix_bf16_gemv.cu` | `s2_gemv.cu` BF16 path | ✅ DONE | `tests/test_bf16_gemv.cu` |

**Wave64 compat layer rules** (enforced in `ix_compat.h`):
- `ix_shfl_xor(v, o)` → width-64 `__shfl_xor` (replaces all warp-32 versions)
- `ix_shfl_xor32(v, o)` → width-32 form (for half-wave reductions in fused_gr.cu ports)
- `ix_dp4a(a, b, c)` → software dp4a (hardware dp4a not confirmed on ivcore10)
- `ix_warp_sum_d(v)` → double warp-reduce width-64
- Never use `__shfl_sync`, `__activemask`, `__ballot_sync` — replace with `ix_*` equivalents

---

## §3. Feature Backlog — Ranked PM Table (ground truth from Strata commits)

*This is the PM table engineers implement in order. Rank = estimated implementation order (lower = sooner). Cost = Strata function count (from FEATURE_ISSUES.md baseline, HEAD `697b6d67`). All costs are estimates — use Strata SHA to read the actual file.*

### Tier 1 — Immediate (Phase 1 completion, decode path)

| Rank | Feature ID | Strata file | Cost (fns) | BI-V100 wave64 risk | Strata ref SHA | baloon output file |
|------|-----------|-------------|------------|---------------------|----------------|-------------------|
| 1 | `ix-moe-atomic-free` | `inkling2/cuda/ink_moe_pf.cu` | ~8 | LOW (no shuffle ops in MoE combine) | `90577e65` (D19-1) | `src/ix_moe_combine.cu` (update) |
| 2 | `ix-iq-expert-dots` | `native_mmvq.cu` IQ2/IQ3 path + `iq_kernels.cu` | ~15 | MEDIUM (dp4a, LUT16 byte perm) | `73acfd25` (D19-4), `5ea521af` (D18-3) | `src/ix_mmvq_wave.cu` (extend) |
| 3 | `ix-native-gr-postops` | `native_gr_postops.cu` | ~6 | LOW (no warp ops) | look up HEAD | `src/ix_gr_postops.cu` |
| 4 | `ix-rope` | `rope.cu` | ~8 | MEDIUM (warp-level rope may use shfl) | look up HEAD | `src/ix_rope.cu` |
| 5 | `ix-s2-gemv-fast` | `s2_gemv_fast.cu` | ~12 | HIGH (butterfly reduction) | look up HEAD | `src/ix_s2_gemv_fast.cu` |
| 6 | `ix-dequant-s2` | `dequant_s2.cu` | ~6 | LOW | look up HEAD | `src/ix_dequant_s2.cu` |
| 7 | `ix-s2-gemv` | `s2_gemv.cu` | ~10 | HIGH (wave64 rewrite) | look up HEAD | `src/ix_s2_gemv.cu` |
| 8 | `ix-s2-gemv-quads` | `s2_gemv_quads.cu` | ~8 | HIGH | look up HEAD | `src/ix_s2_gemv_quads.cu` |
| 9 | `ix-s2-gemv-q8` | `s2_gemv_q8.cu` | ~6 | MEDIUM | look up HEAD | `src/ix_s2_gemv_q8.cu` |
| 10 | `ix-dequant-bf16` | `dequant_bf16.cu` | ~4 | LOW (no warp ops) | look up HEAD | `src/ix_dequant_bf16.cu` |

### Tier 2 — Prefill path (medium-term)

| Rank | Feature ID | Strata file | Cost (fns) | BI-V100 wave64 risk | Strata ref SHA | baloon output file |
|------|-----------|-------------|------------|---------------------|----------------|-------------------|
| 11 | `ix-moe-mmq-tab` | `moe_mmq_tab.cuh` | ~5 | LOW | look up HEAD | `src/ix_moe_mmq_tab.cuh` |
| 12 | `ix-moe-f16-kq` | `moe_f16_kq.cu` | ~8 | MEDIUM | look up HEAD | `src/ix_moe_f16_kq.cu` |
| 13 | `ix-native-gdn` | `native_gdn.cu` | ~6 | MEDIUM (SSM, checkpoint path) | D18-2 `43da4fda` | `src/ix_native_gdn.cu` |
| 14 | `ix-pf-common` | `pf_common.cuh` | ~10 | LOW (header only) | look up HEAD | `src/ix_pf_common.cuh` |
| 15 | `ix-qsa-score` | `native_qsa_score.cu` | ~12 | HIGH (warp-level attention score) | D18-5 `0f1738e6` | `src/ix_qsa_score.cu` |
| 16 | `ix-s-gemv-pair` | `s_gemv_pair.cu` | ~8 | HIGH | look up HEAD | `src/ix_s_gemv_pair.cu` |
| 17 | `ix-kv-q8` | `kv_q8.cu` | ~8 | MEDIUM | look up HEAD | `src/ix_kv_q8.cu` |
| 18 | `ix-rco-prefill` | `ink_rco_pf.cu` (new Inkling v19) | ~20 | HIGH (WMMA) | `93e5e393` (D19-2) | `src/ix_qsa_pf.cu` |
| 19 | `ix-qsa-decode-attn` | `qsa_decode_attn.cu` | ~15 | HIGH (TC_ATTN probe first) | D18-5, D19-3 `6ad0c000` | `src/ix_qsa_decode_attn.cu` |
| 20 | `ix-kv-stream` | `kv_stream.cu` | ~10 | MEDIUM | D18-5 `0f1738e6` | `src/ix_kv_stream.cu` |

### Tier 3 — Higher-level and long-tail

| Rank | Feature ID | Strata file | Cost (fns) | Notes |
|------|-----------|-------------|------------|-------|
| 21–30 | `ix-iq-codebook` | `iq_kernels.cu` | 165 | Largest file — do in passes by quant type |
| 31–40 | `ix-fused-gr` | `fused_gr.cu` | ~40 | Wave64 audit done (FUSED_GR_WAVE64_AUDIT.md); L571 `__shfl_sync` NOT safe verbatim |
| 41–50 | `ix-prefill-wmma` | `prefill/wmma_gemm.cu` | ~15 | WMMA path, probe TC first |
| 51–60 | `ix-moe-fused-iq` | `moe_fused_iq.cu` | ~20 | Unsloth dispatch guards, see D18-4 |
| 61+ | Various split, MTP, graph capture | `split/`, `graph/` | many | Phase 3+ |

---

## §4. Wave64 Port Rules (mandatory — apply to every new file)

Derived from FUSED_GR_WAVE64_AUDIT.md, QFUSE_PARITY_NOTES.md, and all delta docs.

### Must-do for every CUDA → ivcore10 port

1. **warpSize**: Change all `warpSize == 32` checks/assumptions to `64`. Check `blockDim.x / 32` → `blockDim.x / 64`.
2. **`__shfl_xor_sync(0xffffffff, v, o)`**: Replace with `ix_shfl_xor(v, o)` (width-64) for wave-wide reductions. For 32-value block reductions that must stay inside a 32-lane half-wave, use `ix_shfl_xor32(v, o)`.
3. **`__shfl_sync(mask, v, src_lane)`**: Only safe if src_lane is a **relative offset** within the same 32-lane or 64-lane group. Absolute-lane form (like `fused_gr.cu` L571) is **NOT safe** — must rewrite.
4. **`__ballot_sync`, `__activemask`**: Replace with 64-bit equivalents or avoid entirely.
5. **`lane = t & 31`**: Rewrite to `lane = t & 63` and `warp = t >> 6` for wave-level logic.
6. **Thread block sizing**: If the kernel has `THREADS = 256, WARPS = 8` (8 wave32 warps), keep `THREADS = 256` (= 4 wave64 warps). If it has `JTHREADS = 32`, change to `64`.
7. **`__threadfence_system()`**: Replace with `__threadfence()`.
8. **Guard block**: Every ported file starts with `#if defined(__ILUVATAR__)` for ivcore10-specific paths.
9. **Test**: Write a reference .cpp (`tests/test_*_ref.cpp`) that runs the same function on CPU, compare element-wise with the CUDA output. Tolerance: FP16 1e-3, FP32 1e-5, BF16 (converted to FP32 first) 1e-3.

### Safe to copy verbatim (no warp intrinsics)

- Pure global/shared memory arithmetic kernels (`native_moe.cu`, `moe_combine_kernel`, `dequant_bf16.cu`, `native_gr_postops.cu`)
- Kernels with ONLY `__shfl_xor(v, o)` where `o < 32` (stays inside half-wave)
- Host-side dispatch and geometry code

### Needs careful audit before port

- Any file with `__shfl_sync(0xffffffffu, v, abs_lane)` — absolute lane form
- Any file with `lane & 31` / `>> 5` warp logic mixed with wave-level barriers
- Any file with `warpSize` hardcoded as literal `32`

---

## §5. Strata Version Timeline (for commit window targeting)

| Strata version | Engine version | Date | Commit count at that point |
|---------------|----------------|------|---------------------------|
| Initial repo | 0.1.1 | 2026-09-24 | 3 |
| 0.1.22 | 0.1.22 | 2026-09-29 | ~200 |
| 0.2.0-beta | 0.1.45 | 2026-10-19 | ~2000 |
| 0.2.4 | 0.1.49 | 2026-10-23 | ~3000 |
| 0.2.7 | 0.1.52 | 2026-10-26 | ~4100 |
| 0.2.9 | 0.1.55 | 2026-10-30 | ~5000 |
| 0.2.13 | 0.1.59 | 2026-11-08 | ~6500 |
| 0.2.16 | 0.1.62 | 2026-11-17 | ~7200 |
| 0.2.20 | 0.1.66 | 2026-11-22 | ~8177 |
| **0.2.21** | **0.1.67** | **2026-11-24** | **~8757** |
| **0.2.22** | **0.1.69** | **2026-11-25** | **~8900** |
| **0.2.23** | **0.1.70** | **2026-11-27** | **~9069** |
| **0.1.71 (inkling)** | 0.1.71 | **2026-11-28** | **9073** |

---

## §6. Key Strata Files for infccl Port (permanent reference)

| Strata path | Purpose | ivcore10 risk | First seen |
|-------------|---------|---------------|-----------|
| `engine/src/kernels/cuda/native_mmvq.cu` | MMVQ quantized decode GEMV | HIGH (wave64, LUT16 v19) | Phase 1 |
| `engine/src/kernels/cuda/native_gdn.cu` | GDN SSM recurrent step | MEDIUM | Phase 1 |
| `engine/src/kernels/cuda/router_top10.cu` | MoE router top-k | LOW (wave64 path exists) | Phase 1 |
| `engine/src/kernels/cuda/native_moe.cu` | MoE expert GEMV | LOW (no warp ops) | Phase 1 |
| `engine/src/kernels/cuda/shared_expert.cu` | Shared expert + combine | LOW | Phase 1 |
| `engine/src/kernels/cuda/fused_gr.cu` | Fused gated residual | HIGH (audit done) | Phase 1 |
| `engine/src/kernels/cuda/s2_gemv_fast.cu` | S2 fast GEMV | HIGH | Tier 1 |
| `engine/src/kernels/cuda/s2_gemv.cu` | S2 GEMV | HIGH | Tier 1 |
| `engine/src/kernels/cuda/rope.cu` | RoPE | MEDIUM | Tier 1 |
| `engine/src/kernels/cuda/kv_q8.cu` | KV cache Q8 | MEDIUM | Tier 2 |
| `engine/src/kernels/cuda/native_qsa_score.cu` | QSA attention score | HIGH | Tier 2 |
| `engine/src/kernels/cuda/qsa_decode_attn.cu` | QSA decode attention | HIGH | Tier 2 |
| `engine/src/kernels/cuda/kv_stream.cu` | KV stream | MEDIUM | Tier 2 |
| `engine/src/kernels/cuda/iq_kernels.cu` | IQ quantized kernels (165 fns) | HIGH | Tier 3 |
| `engine/src/kernels/cuda/moe_fused_iq.cu` | MoE fused IQ | HIGH | Tier 3 |
| `engine/src/prefill/wmma_gemm.cu` | WMMA prefill GEMM | HIGH | Tier 2 |
| `engine/src/qwen35/inkling2/cuda/ink_kernels.cuh` | Inkling-2 self-contained CUDA | HIGH (best sm_70 reference) | D18-6 |
| `engine/src/qwen35/hy4flash/run/skwmma.hip.h` | Volta HMMA.884 warp matmul | HIGH (best HMMA reference) | D18-7 |
| `engine/src/qwen35/inkling2/cuda/ink_rco_pf.cu` | RCO TC prefill | HIGH | D19-2 |

---

## §7. What This Project Is NOT (scope boundary)

- Not the full Strata engine — infccl is **decode kernels + MoE routing + KV cache** for Qwen3.6-35B-A3B on 4× BI-V100
- Not porting DFlash 2 (block diffusion drafter) — reference only for WMMA patterns (§3 D19-6)
- Not porting DeepSeek V4.1 (`dsv41_engine.cu`) — different model
- Not porting Intel Arc SYCL or Apple Metal paths
- Not implementing CUDA graphs — ivcore10 CUDA compat 10.2 may not support all graph APIs

---

*Master table auto-generated 2026-11-30 from full paginated Strata commit scan (9073 commits) + baloon main read. Update by running tools/strata_delta.py and appending the next delta file.*
