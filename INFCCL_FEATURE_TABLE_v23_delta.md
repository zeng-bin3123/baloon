# INFCCL Feature Table v23 — Delta from v22 (Strata HEAD a88dd186, 2026-12-14)

> **Generated**: 2026-12-14
> **Strata**: HEAD `a88dd186`, **11,538 commits** (up from 6,318 at v22)
> **New since v22** (2026-11-11 HEAD `697b6d67`): **4910 commits**

## 1. Headline Changes for ivcore10 Porting

### 1.1 fused_gr (Hyper-Connection Gated Residual)
- `1066512b` 2026-12-14: fused_gr: lock gr_down_q8_fast_kernel's ssp order only on CUDA >= 13.2 (#9141 8f9a4a3
- `5013c514` 2026-12-13: Merge pull request #10 from zacharyblasczyk/fix/9141-hc
- `c93bd04f` 2026-12-13: [Engine] Reject partial HC SoA128 repacks and preserve wide Q8 dispatch
- `8f9a4a31` 2026-12-11: [Engine] Lock gr_down_q8_fast_kernel ssp with gr_ssp4_locked (CUDA 13.2/13.3 T=1 cont
- `4729427c` 2026-12-10: [Engine] CUDA Tier-1 0-ULP Decode Kernels: HC SoA128, fused_gr fmaf Parity Fix & GDN 
- `f02b1296` 2026-12-08: q4lite,metal(pr2.4): unified MoE prefill, BF16/aliased HC, fused GDN input, Metal WY 
- `ba3f128c` 2026-12-08: q4lite(pr1.1): stream-pack S8_K trunk in place (-1.73 GiB VRAM) and 4-col/CTA HC kern
- `c7ae8583` 2026-12-07: sycl: add opt-in MMVQ KREG, bitwise IQ table decode, QSA batch verify, and fused hype
  _(68 total fused_gr commits in this period)_

**Key for ivcore10**: `1066512b` (2026-12-14) — `fused_gr`: lock `gr_down_q8_fast_kernel`'s ssp order only on CUDA >= 13.2. Confirms our `__threadfence()` replacement strategy is correct.

### 1.2 native_mmvq / MMVQ-IL (wave64 path)
- `d4f2b930` 2026-12-14: Settings register: STRATA_HIP_MMVQ_IL (#9686) and STRATA_RDNA2_PERF (#9688)
- `97f25a9f` 2026-12-14: Merge PR #9686 (cobra91): HIP wave32 opt-in native_mmvq_il (STRATA_HIP_MMVQ_IL=1)
- `dee27396` 2026-12-13: [Engine] HIP Wave32: enable opt-in native_mmvq_il (STRATA_HIP_MMVQ_IL=1)
- `b3ce5d1f` 2026-12-10: CUDA dense_i8_tc_mmvq: launch dim3(grid, 2u) for T=33..64 in T=8 builds
- `ef1b7cea` 2026-12-08: sycl: serve BF16/F16 dense projections as Q8_0 (#4741), planar Q6_K --mtp-q4 all, Q2_
- `c7ae8583` 2026-12-07: sycl: add opt-in MMVQ KREG, bitwise IQ table decode, QSA batch verify, and fused hype
- `bf8c7cc7` 2026-12-06: [Engine] hip: add RDNA2/3 Phase 2B overlap, L1 wide AVX-512 MoE, PLE dedup, and Q8 B6
- `4e246569` 2026-12-04: Merge f-0226-q4-b70 (59f74990fb): Intel B70 (Xe2) work of the owner: ESIMD XMX DPAS M
  _(12 total native_mmvq commits)_

**Key**: `97f25a9f` / `dee27396` — `STRATA_HIP_MMVQ_IL=1` wave32 opt-in merged. For ivcore10 (wave64), use the non-opt-in IL path that was always there.

### 1.3 DFlash2 (Speculative Decoding Drafter)
- `5cad43a5` 2026-12-14: drafting: an explicit output tap is passed to the engine as --draft-tap output (#8806
- `de6a08a9` 2026-12-14: Merge #8806 (dflash2: auto-select --draft-tap block-input for Qwen4 / cfg tap packs) 
- `cca16c49` 2026-12-13: [Engine] Resume batch DFlash2 from fresh taps after backoff
- `9fb825b4` 2026-12-13: Merge PR #9376 (mschoi0411): a custom Qwen4 GGUF launch keeps its saved MTP drafter (
- `5c54188b` 2026-12-10: [Engine] dflash2: auto-select --draft-tap block-input for Qwen4 / cfg tap packs
- `24c3bb41` 2026-12-09: dflash2: read gathered taps in the deferred draft and --draft auto paths
- `cc12cb6e` 2026-12-10: engine(batch): add opt-in GGUF batch-aware DFlash2 auto-backoff (STRATA_DF2_BATCH_AUT
- `83de0012` 2026-12-10: perf(cuda): consolidated opt-in sm_80+/sm_120 decode, prefill, DFlash2, MTP & low-VRA
  _(217 total DFlash2 commits)_

**Key**: `5c54188b` — DFlash2 auto-select for Qwen4 (our target model). Phase 3 priority.

### 1.4 GDN / DeltaNet / SSM
- `4729427c` 2026-12-10: [Engine] CUDA Tier-1 0-ULP Decode Kernels: HC SoA128, fused_gr fmaf Parity Fix & GDN 
- `3b4c803c` 2026-12-08: bridge,tools(pr4.3): Strata Cache Bridge hybrid KV/GDN/QSA-indexer translator and cal
- `f02b1296` 2026-12-08: q4lite,metal(pr2.4): unified MoE prefill, BF16/aliased HC, fused GDN input, Metal WY 
- `e875091b` 2026-12-08: q4lite(pr1.4): dp4a lm_head, constant-memory S1.5/E8P LUTs, BF16 router, and fused GD
- `80660181` 2026-12-07: sycl: fix native_expert_parity ggml_cpu_init, gdn_q8_1_store fp16 clamp, and row_top_
- `3b18f577` 2026-12-07: fix(q4lite): unify win_tc_min_n=4 and gate V100 cublasLt / <14GiB gdn_bf16 for 100% 4
  _(58 total GDN commits)_

### 1.5 MTP / Speculative Decoding (Phase 3)
- `a88dd186` 2026-12-14: test_qwen4_fit: the MTP sidecar precedence test compares paths, not their Windows str
- `92c93822` 2026-12-14: setup: a --gguf-file mtp=PATH is not an explicit MTP sidecar (#9141 follow-up)
- `6fdcb7a0` 2026-12-13: fix(mtp): keep family tensor pins on custom ModelScope mirrors
- `60cfb003` 2026-12-13: tests: the layer_fetch clause of PR #9407 (the safety net that fetches a missing Qwen
- `3cb24d15` 2026-12-13: Merge PR #9407 (gneitzke, draft): DRAFTING=mtp builds the Qwen4 draft layer at a firs
- `9fb825b4` 2026-12-13: Merge PR #9376 (mschoi0411): a custom Qwen4 GGUF launch keeps its saved MTP drafter (
  _(216 total MTP commits)_

### 1.6 Prefill Kernels
- `5f933cb3` 2026-12-09: [Engine] prefill/moe_fused_iq: enable register-lean cur_slot loop on sm_80+ (eliminat
- `f02b1296` 2026-12-08: q4lite,metal(pr2.4): unified MoE prefill, BF16/aliased HC, fused GDN input, Metal WY 
- `91b7f1ad` 2026-12-07: sycl: add Gyro-L pair-trellis TQP5/TQP6/TQP7 decode and prefill kernels (#5896)
- `65ea1b1a` 2026-12-06: prefill: eliminate moe_fused_iq inner-loop spills and scalar SMEM loads on sm_120
- `eabb6923` 2026-12-06: prefill: coalesce R/mixed via cp.async in gr_upmix_cuda_kernel
- `189e5109` 2026-12-06: prefill: bit-exact FP32 fused MoE combine + HC write, coalesced down epilogue, conv_l
  _(86 total prefill commits)_

### 1.7 QSA Prompt Attention
- `e6368206` 2026-12-10: perf(cuda): Free-Half m16n8k32 radix folding across qsa_prompt_attn (#9160)
- `0a3511b4` 2026-12-08: qsa: PR 3.1 verify anchor sharing, elastic ix_pooled, and k8v4 IMMA prompt attn
- `b8fb3fec` 2026-12-08: sycl q4lite: link qsa_prompt_attn_union.dp.cpp into q4lite_gpu (#2808)
- `02c02d3c` 2026-12-08: sycl: derive qsa_prompt_attn_union GQA ratio G from kCompiledGeometry (#2808)
- `5c92a5cb` 2026-12-06: opt(volta): #5523 Smem70 K/V union for 2 blocks/SM on fp16 and k8v4 (-41% prompt attn
- `7928ec5d` 2026-12-06: [Engine] hip: add RDNA2 LDS GQA prompt attn, B6 wave occ, MTP prefix head, and reside

## 2. Wave64 / HIP Architecture Changes

- `5fdf49b5` 2026-12-14: RDNA2 (gfx1030/1031/1032): the #9510 wave32 IQ2/IQ3 decode variants are the default
- `d4f2b930` 2026-12-14: Settings register: STRATA_HIP_MMVQ_IL (#9686) and STRATA_RDNA2_PERF (#9688)
- `97f25a9f` 2026-12-14: Merge PR #9686 (cobra91): HIP wave32 opt-in native_mmvq_il (STRATA_HIP_MMVQ_IL=1)
- `9de620de` 2026-12-14: Merge PR #9510 (rocktboy1982): HIP wave32 IQ2/IQ3 expert decode kernels, CMake option
- `20a500ba` 2026-12-12: [Engine] HIP wave32: IQ2/IQ3 expert decode kernels behind -DSTRATA_HIP_WAVE32_KERNELS
- `dee27396` 2026-12-13: [Engine] HIP Wave32: enable opt-in native_mmvq_il (STRATA_HIP_MMVQ_IL=1)
- `1d23fe62` 2026-12-09: metal geo_pins.py reads the files under engine/; AMD_HIP.md: STRATA_HIP_WMMA=auto als
- `bf8c7cc7` 2026-12-06: [Engine] hip: add RDNA2/3 Phase 2B overlap, L1 wide AVX-512 MoE, PLE dedup, and Q8 B6
- `4c547d3f` 2026-12-05: Strix Halo Q4: Wave32 DPP Q8_0 decode, T>=8 WMMA priority, and n_ff=512 sub16 MoE dow
- `e360d16c` 2026-12-04: q4lite: Q4LITE_HIP builds strata-q4-lite for AMD wave32 (additive CMake option)

**Summary**: The `STRATA_HIP_MMVQ_IL=1` opt-in now has a merged HIP wave32 path. For ivcore10 (wave64 like gfx906), we use the existing non-opt-in path at all times. No architectural change required for baloon.

## 3. Updated Feature Backlog Priority (v23)

Based on v22 backlog + new upstream churn:

| Priority | File | v22 cost | New Strata commits | Why elevated |
|---|---|---|---|---|
| — | `prefill` | — | 355 | High upstream investment |
| — | `dflash2` | — | 87 | High upstream investment |
| — | `fused_gr` | — | 9 | High upstream investment |
| — | `moe_fused` | — | 7 | High upstream investment |
| — | `sampler` | — | 6 | High upstream investment |
| — | `qsa_prompt` | — | 4 | High upstream investment |
| — | `kernels.cu` | — | 4 | High upstream investment |
| — | `native_mmvq` | — | 3 | High upstream investment |
| — | `qsa_select` | — | 3 | High upstream investment |
| — | `qsa_pattn` | — | 2 | High upstream investment |
| — | `verify_kernel` | — | 1 | High upstream investment |
| — | `shared_expert` | — | 1 | High upstream investment |

## 4. Correctness Fixes Critical for ivcore10

| Commit | Date | What | ivcore10 Action |
|---|---|---|---|
| `1066512b` | 2026-12-14 | `fused_gr`: ssp lock only on CUDA>=13.2 | Confirms `__threadfence()` path safe |
| `97f25a9f` | 2026-12-14 | HIP wave32 MMVQ-IL opt-in | Use base path (non-opt-in) for wave64 |
| `53a96334` | 2026-12-13 | prefill: skip dead FP32 m.mixed write | Port the fix into ix_prefill when added |
| `e6368206` | 2026-12-10 | qsa_prompt_attn: Free-Half m16n8k32 radix folding | Phase 2 optimization |
| `5f933cb3` | 2026-12-09 | moe_fused_iq: register-lean cur_slot on sm_80+ | Use non-sm80 path for ivcore10 |

## 5. Scan State Update

| Field | Value |
|---|---|
| Old HEAD | `697b6d67` (2026-11-11, 6,318 commits) |
| New HEAD | `a88dd186` (2026-12-14, 11,538 commits) |
| New commits | 4910 |
| `STRATA_COMMITS_FULL.txt` | Updated ✓ |
| `strata_scan_state.json` | Needs re-scan for new SHAs |

_Auto-generated from 11538 commits. Run `GH_TOKEN=... python3 tools/strata_delta.py list --write --full` then `scan --local` to update strata_scan_state.json._
