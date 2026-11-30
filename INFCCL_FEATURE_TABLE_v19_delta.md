# infccl feature table v19 delta — Strata commits 2026-11-24..11-28 (316 new, 9073 total)

Method: full paginated GitHub API commit scan (tools/strata_repo.py equivalent, 2026-11-30). High-signal kernel commits read by title; diff-read targets marked explicitly. The 316 new commits span Strata 0.2.21 → 0.2.23 (engine 0.1.67 → 0.1.71).

---

## A. Critical: Inkling-2 engine refactor — DFlash 2 drafter (D19-1 through D19-6)

This is the dominant change in v19: Strata replaces its DSpark n-gram drafter entirely with **DFlash 2**, a block-diffusion speculative decoding architecture. For BI-V100 this matters because:
- The sm_70 (Volta) FP32-matrix path (sha `3886fe60`) is the **closest ivcore10 reference** for any future inkling port
- The wave32 HIP RDNA2 port (sha `60aedcda`) shows how to adapt DFlash 2 to a non-NVIDIA wave; ivcore10 needs wave64, same logic

| ID | SHA | Finding | Relevance to BI-V100 | Status |
|----|-----|---------|----------------------|--------|
| D19-1 | `90577e65` | **`inkling2(cuda)`: fast prefill reduces MoE output without atomics** — the same tokens appear on every step, so atomic accumulation is replaced with a deterministic reduction. Files: `inkling2/cuda/ink_moe_pf.cu` (inferred). | HIGH: `ix_native_moe.cu` and `ix_moe_combine.cu` currently use atomic `atomicAdd` paths from the older reference. The atomic-free reduction pattern needs to be diff-read and backported. | **diff-read needed** |
| D19-2 | `93e5e3932` | **`inkling2 CUDA`: RCO tensor-core prefill kernels decode each weight block once for 8 token groups** — files: `inkling2/cuda/ink_rco_pf.cu`, `inkling2/cuda/ink_tc_pf.cu`. K256 SF4 expert GEMM for prefill at TR=128, bit-identical to `k_moe_sf4_tc_tr128`. | HIGH REFERENCE: This is the first WMMA-based prefill path in the Inkling engine. ivcore10 has FP16 tensor cores (sm_70 HMMA.884). The SF4→FP16 conversion + WMMA path at sm_70 (`skwmma.hip.h`, D18-7) is the reference — `ink_rco_pf.cu` is the full productized version. **Read `ink_rco_pf.cu` before writing any `ix_qsa_pf.cu`.** | **diff-read needed** |
| D19-3 | `6ad0c000` | **`inkling cuda TC_ATTN`**: tensor-core split-K decode attention for global visits. Uses `mma.sync.aligned` at sm_70+ (ldmatrix + mma for the QK and AV products). `ea6766` tunes slice count per card. `33b08e` adds `tcattn::force_ref`. `f573f0` fixes a trap below sm_80. | HIGH: `TC_ATTN` at sm_70 uses `m8n8k4` or `m16n8k8` (confirmed from `skwmma.hip.h`). The `f573f072` guard (`if (cc < 80) do not launch ldmatrix/mma`) confirms the kernels *build* for sm_60/70 but `ldmatrix` requires sm_80. ivcore10 has tensor cores (`libcutlass.so`) but the exact instruction form must be probed. **This is the reference for `ix_qsa_decode_attn.cu`.** | **diff-read + BI-V100 probe needed** |
| D19-4 | `73acfd25` | **`inkling2 CUDA`: native expert dot kernels for IQ2_XXS, IQ2_XS, IQ2_S, IQ3_S, IQ1_S, Q2_0** — in a new file or inside `ink_expert_dot.cu`. These are the GGUF-native (no dequant buffer) expert dot kernels, using `dp4a` for the IQ types. | HIGH: `ix_mmvq_wave.cu` currently handles Q8_0 only. The IQ2/IQ3 native dots in v19 are the first source for how to do IQ quantized experts without dequant. The RDNA2 `1853290f` fdot2 path and v19's CUDA `73acfd25` together form the full IQ decode roadmap. | **diff-read needed — extends ix_mmvq_wave.cu** |
| D19-5 | `9eb92bda` | **`inkling cuda`: FP8-KV tile loader for prefill attention** — register prefetch, bit-identical, 1.8–5.x speedup on sm_80+ cards. Files: `inkling2/cuda/ink_pf_attn.cu`. sha `938a678` is a second version. | MEDIUM: FP8 KV requires sm_80+ hardware natively. ivcore10 has no FP8. The *tile loader pattern* (register prefetch of a KV tile from HBM while computing attention) is a valid reference for `ix_qsa_decode_attn.cu`'s memory access pattern — use FP16 instead of FP8. | noted |
| D19-6 | `d9d285068`, `3886fe60` | **`inkling2-cuda`: DFlash 2 block-diffusion drafter** — full CUDA implementation. `d9d285` is the core (`dflash2.safetensors` sidecar, bf16 / Q8 / 4-bit / SF4 weight options). `3886fe60`: **DFlash 2 on sm_60, sm_61, sm_70 and sm_75 cards (FP32 matrices, dp4a head screen)**. | HIGH REFERENCE: `3886fe60` is the **sm_70 FP32 path** = ivcore10 compute class. The DFlash 2 architecture (block diffusion, masked attention, ring context) is not currently planned for infccl Phase 1, but the sm_70 path of the WMMA attention and the dp4a head screen are direct ivcore10 references. | **reference — read sm_70 DFlash 2 path** |

---

## B. New kernel paths useful for BI-V100 port

| ID | SHA | Finding | Relevance | Status |
|----|-----|---------|-----------|--------|
| D19-7 | `9a0b4653` | **`inkling cuda PDL`**: programmatic dependent launch (STRATA_INK_PDL, off by default for non-5090 cards). Uses CUDA 12.4+ `cudaGraphExecUpdate` + `cudaLaunchKernelEx`. | LOW: ivcore10 is CUDA compat 10.2 — `cudaLaunchKernelEx` is not available. Skip for now. | skip |
| D19-8 | `fa48f00d`, `71c8110c` | **opt-in router tail skip** (STRATA_INK_TAIL_SKIP, `--turbo` / `--turbo-max`) — skips the last N router layers whose expert selection is predictable, trading quality for speed. `fa48f00d` is the core; `71c8110c` is the CLI preset. Measured KL and speed per card class in `54c4f28`. | MEDIUM: `ix_router_top10_wave.cu` does full top-10 select. The tail-skip routing bias table (`tail_comp`) is computed offline and loaded at runtime. This is a future optimization — no code change needed now, but the concept is worth tracking for infccl Phase 2. | noted |
| D19-9 | `45785bda` | **INT8-screened exact top-128 head** (STRATA_INK_HEAD_SCREEN, on in 5090 fast path). The head projection is screened with INT8 `dp4a` to identify the top-128 candidates before the full FP16/BF16 head. | MEDIUM: `dp4a` is available on ivcore10 via `ix_dp4a` (software emulation in `ix_compat.h`). The INT8 screen pattern is worth porting to `ix_router_top10_wave.cu` if the head is a bottleneck. | noted |
| D19-10 | `9faad3a3` | **`inkling cuda`: prompt checkpoints save into page-locked buffers** — 20–40 ms less time to first token. `cudaHostAlloc` → `cudaMemcpyAsync` to device. | LOW: ivcore10 `cudaHostAlloc` is available. The page-locked checkpoint pattern is straightforward, relevant for future prefill pipeline in infccl. | noted |
| D19-11 | `c282ce2` | **fix(serve)**: an engine crash the system reports is no longer blamed on RAM (#7245). Pure serve layer. | LOW: no kernel change. | skip |
| D19-12 | `6c3f3fbb` | **feat(serve)**: the conversation cache grows with PC's RAM instead of stopping at 8 GiB. | LOW: control plane change. | skip |

---

## C. AMD RDNA2/3 HIP DFlash 2 port — wave32 reference for wave64 adaptation

The 2026-11-26 mega-merge (`c59abf40`) brings in a full RDNA2/3 HIP DFlash 2 port. This is the most detailed wave32 HIP reference in the repo and shows the exact adaptation steps from CUDA → non-NVIDIA. For wave64 (ivcore10), the same steps apply but with 64-lane shuffles.

| ID | SHA | Finding | ivcore10 adaptation rule |
|----|-----|---------|--------------------------|
| D19-R1 | `60aedcda` | HIP DFlash 2 drafter for RDNA2/RDNA3 (wave32). Contains: ring bookkeeping, ingest stage, draft graph capture. | wave32 → wave64: `__shfl_xor(v, o, 32)` → `ix_shfl_xor(v, o)` (width 64), `lane & 31` → `lane & 63`. |
| D19-R2 | `1853290f` | RDNA2: 64×64 tiled fdot2 GEMM for dense BF16 projections and tiled fdot2 grouped-MoE. | ivcore10 has no BF16 TC → use FP16 TC (HMMA.884). The 64×64 tile size maps well to wave64. |
| D19-R3 | `e1ff7b5f` | HIP: native GGUF expert decode for IQ2_XXS, IQ2_XS, IQ2_S, IQ3_S, IQ1_S, Q2_0 (RDNA2 and RDNA3). | Same quantization path as D19-4 CUDA. RDNA2 version = wave32 reference. Apply wave64 adaptation for ivcore10. |

---

## D. Files touched in v19 that affect Phase 1 (already-ported kernels)

| File | v19 SHA | Action needed in baloon |
|------|---------|-------------------------|
| `native_mmvq.cu` | No direct change in v19 (last touched D18-3) | Deferred — apply D18-3 LUT16 patch before next mmvq re-port |
| `gdn.cu` / `native_gdn.cu` | No change in v19 | `ix_gdn.cu` is current with v18 |
| `router_top10.cu` | No change in v19 | `ix_router_top10_wave.cu` is current; D19-8 tail skip is tracked as future |
| `shared_expert.cu` / `moe_combine` | No change in v19 | Current |

---

## E. New model family: Ornith-1.5-35B-A3B

| ID | SHA | Finding | Relevance |
|----|-----|---------|-----------|
| D19-M1 | `484a0204`, `d21329299` | **Ornith-1.5-35B-A3B** added to catalog as family `ornith` (#7134). Reverted `7347f043`, re-added `d2132979`. | LOW for Phase 1: Ornith is a new model family. The infccl target remains Qwen3.6-35B-A3B. No kernel changes in v19 for Ornith. |

---

## F. Summary: v19 action items for baloon engineers

| Priority | Item | File to write/update | Strata reference SHA |
|----------|------|---------------------|----------------------|
| **P1-NOW** | Atomic-free MoE output reduction | `src/ix_moe_combine.cu` | `90577e65` |
| **P1-NOW** | Native IQ2/IQ3 expert dot kernels (Q8_0 → IQ2_XS/IQ3_S) | `src/ix_mmvq_wave.cu` (extend) | `73acfd25`, `e1ff7b5f` |
| **P1-NOW** | Diff-read `ink_rco_pf.cu` before writing prefill | `src/ix_qsa_pf.cu` (new) | `93e5e393` |
| **P2** | TC_ATTN sm_70 path → BI-V100 probe | `tests/probe_tc_attn.cu` (new) | `6ad0c000`, `f573f072` |
| **P2** | DFlash 2 sm_70 FP32 path as reference | Reference only | `3886fe60` |
| **P3** | Tail skip routing optimization | Deferred to Phase 2 | `fa48f00d` |

---

## G. Strata version markers in v19

| Date | SHA | Event |
|------|-----|-------|
| 2026-11-24 | `eada4591` | Release prep 0.2.21 |
| 2026-11-24 | `4da72cca` | Product 0.2.20 → 0.2.21, engine 0.1.66 → 0.1.67 |
| 2026-11-25 | `bbbf28a9` | Release 0.2.22, engine 0.1.69 |
| 2026-11-27 | `4560d037` | Release prep 0.2.23, engine 0.1.70 |
| 2026-11-28 | `8db8753d` | Release prep 0.1.71 (inkling engine bump) |

---

*Auto-generated 2026-11-30 from full paginated GitHub API scan (9073 commits). Next scan: after next Strata activity.*
