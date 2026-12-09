# INFCCL Feature Table — v21 Delta (2026-11-28 → 2026-12-08)

> **Generated**: 2026-12-09
> **Previous HEAD**: `8db8753d` (2026-11-28, master v19)
> **Current HEAD**: `3c18849d` (2026-12-08)
> **New commits (total)**: 2165 in 2201 net new commits (Strata: 9073→11274)
> **Scan method**: full `git clone --no-single-branch` + `git log --name-only` (all 11274 commits)

---

## D21-0: What Changed at a Glance

| Item | Before (v19) | Now (v21) |
|------|-------------|-----------|
| Total Strata commits | 9,073 | 11,274 |
| Scan coverage | 260 (API, rate-limited) | 11,274 (100% via git clone) |
| HEAD | `8db8753d` | `3c18849d` |
| Strata version | 0.1.71 | ≥0.1.75+ |
| New CUDA kernel files | — | `dense_i8_tc.cu`, `loop_adapter.cu`, `mla_latent_attn.cu`, `rdna_gr.cu`, `qsa_pattn.cu` |

---

## D21-1: New Files (not in INFCCL_FEATURE_TABLE_MASTER.md §6)

| File | Lines | Purpose | ivcore10 relevance |
|------|-------|---------|-------------------|
| `engine/src/kernels/cuda/dense_i8_tc.cu` | ~600 | INT8-TC Q8_0/Q6_K decode kernel (STRATA_DENSE_I8_TC); cp.async + PDL pipeline | **HIGH** — BI-V100 has INT8/FP16 TC; this is a potentially faster decode path than MMVQ for T=33..64 (or T=1 large matrices) |
| `engine/src/kernels/cuda/loop_adapter.cu` | ~400 | Recurrent core loop adapter for Qwen3.8-Flash-Next (STRATA_WITH_LOOP) | LOW (Qwen3.6 specific, different model) |
| `engine/src/kernels/cuda/mla_latent_attn.cu` | ~800 | Multi-head Latent Attention (DeepSeek-V3/V4-style kv-compressed attn) | LOW (not Qwen3.6; reference for latent KV) |
| `engine/src/kernels/cuda/rdna_gr.cu` | ~300 | RDNA2/3 wave64 gated residual (rdna_gr, separate from fused_gr) | **MEDIUM** — pure wave64 path, good reference for BI-V100 HC read |
| `engine/src/kernels/cuda/qsa_pattn.cu` | ~600 | QSA prompt attention variant | MEDIUM — Volta-compatible path may apply |

---

## D21-2: Most-Changed Phase-1 Files (new commits vs previous count)

| File | Purpose | Old commits | +New | Key change |
|------|---------|------------|------|-----------|
| `fused_gr.cu` | HC fused gated residual | 166 | +43 | PDL pipelining, Q8_0 up kernels, Volta sm_70 defaults, HC_PERSIST geometry |
| `iq_kernels.cu` | IQ quantized decode | 199 | +42 | Gyro-L pair-trellis TQP5/6/7, RDNA23 paths |
| `verify_kernels.cu` | Verify/MTP window | 107 | +41 | PDL fused router, GDN pair grouped, batch verify, STRATA_RESIDENT_PLAN_FAST |
| `mla_latent_attn.cu` | MLA attn (new file) | — | +52 | New file — tile+unit skipping, fp16 plane for Q8_0 |
| `native_mmvq.cu` | MMVQ decode GEMV | 103 | +29 | IQ1_S support, Strix/RDNA2/sm_120 paths, Volta/sm_72 defaults |
| `qsa_prompt_attn.cu` | Prompt attention | 31 | +27 | Strix Halo, Smem70 K/V union (-41% pressure), RDNA23 |
| `shared_expert.cu` | Shared expert | 26 | +23 | **Wide-64 Q8_0 INT8-TC path (T>=24), nat_xq_ reuse, NV #8211 opt-in** |
| `kv_q8.cu` | KV Q8 cache | 13 | +11 | Various fixes |
| `gdn.cu` / `native_gdn.cu` | GDN/SSM | 5/5 | +8/+8 | GDN pair grouped, q4lite KEXP path |
| `router_top10.cu` | Router top-k | 9 | +4 | **256×8 fast router + batch routing** |
| `s2_expert_grouped.cu` | S2 expert grouped | — | +4 | F2I.U8.F16 ptxas miscompile fix |

---

## D21-3: Key Commits for baloon Port (ivcore10-relevant)

| SHA | Date | File | Impact | baloon action |
|-----|------|------|--------|--------------|
| `cc13434f` | 2026-12-07 | `router_top10.cu` | 256×8 fast router (STRATA_NV8211 opt-in) + vec4 gated combine | Evaluate: add `STRATA_NV8211`-equivalent flag to `ix_router_top10_wave.cu` |
| `9f3256ae` | 2026-12-06 | `shared_expert.cu` | Wide-64 Q8_0 INT8-TC shared expert + nat_xq_ reuse (T≥24) | **PORT** — BI-V100 has INT8 TC; this is higher performance than scalar path |
| `d6712de4` | 2026-12-06 | `fused_gr.cu`, `s2_expert_grouped.cu` | **Correctness fix**: ptxas F2I.U8.F16 miscompile in Q8_0 scale stores | **MUST APPLY** to `ix_shared_expert.cu` and future `ix_s2_expert_grouped.cu` |
| `5c92a5cb` | 2026-12-06 | `qsa_prompt_attn.cu` | Volta sm_70: Smem70 K/V union for 2 blocks/SM on FP16 | Port to `ix_qsa_pf.cu` (Tier-2) — BI-V100 same TC generation |
| `f89e94ac` | 2026-12-06 | `dense_i8_tc.cu` (new) | Opt-in L2-cached Q8_0 TC decode kernel for T=33..64 | **EVALUATE** — new file, may be better than MMVQ for certain T |
| `0ec4c3c7` | 2026-12-04 | `router_top10.cu` | Batch CUDA routing for 256 experts (#7812) | Port to `ix_router_top10_wave.cu` for multi-request decode |
| `92879c33` | 2026-12-04 | `fused_gr.cu`, `native_mmvq.cu` | Enable Volta (sm_70) defaults for Jetson Xavier (sm_72) | **KEY**: sm_70 defaults directly applicable to ivcore10 (same TC gen) |
| `0854b488` | 2026-12-04 | `fused_gr.cu` | HC_PERSIST: persistent read up-projection tiling from hc_lr (#7854) | Port to `ix_fused_gr.cu` after base port done |
| `882a66a0` | 2026-12-04 | `verify_kernels.cu` | Group batch GDN convolution across slots (#7823) | For multi-slot decode — port after single-slot decode works |
| `7928ec5d` | 2026-12-06 | `native_mmvq.cu` (HIP) | RDNA2 LDS GQA prompt attn, B6 wave occupancy | wave64 reference for BI-V100 mmvq variants |

---

## D21-4: New Feature Issues (additions to §3 backlog)

Based on new files and commits:

| Rank | Feature ID | Strata file | Priority | Why added in v21 |
|------|-----------|-------------|----------|-----------------|
| 0.5 | `ix-dense-i8-tc` | `dense_i8_tc.cu` | EVALUATE | New file: INT8-TC dense decode, potentially faster than MMVQ at T≥33 on BI-V100 TC |
| 1.5 | `ix-shared-expert-tc` | `shared_expert.cu` v21 path | HIGH | New wide-64 INT8-TC path (#9f3256ae) — not in prior port |
| new | `ix-router-fast-256x8` | `router_top10.cu` v21 | HIGH | 256×8 batch routing + vec4 combine (cc13434f, 0ec4c3c7) |
| skip | `mla_latent_attn.cu` | `mla_latent_attn.cu` | SKIP | DeepSeek-V3/V4 architecture — not Qwen3.6 |
| skip | `loop_adapter.cu` | `loop_adapter.cu` | SKIP | Qwen3.8-Flash-Next only |

---

## D21-5: Critical Correctness Fix (apply immediately)

**SHA `d6712de4` — "fix(cuda): avoid ptxas F2I.U8.F16 miscompile in Q8_0 scale byte stores"**

Affects: `fused_gr.cu` and `s2_expert_grouped.cu`.

This is a compiler-level miscompile (not a logic bug): `clang`/`ptxas` generates wrong INT8 rounding on
`F2I.U8.F16` when storing Q8_0 scale bytes inline in certain patterns. The fix changes how the scale is
computed and stored. Because BI-V100 uses `clang-16` as its actual compiler, this exact miscompile class
can manifest. **Apply the fix pattern from this commit to every new Q8_0 scale-store site in baloon.**

Review the diff: `git show d6712de4 -- engine/src/kernels/cuda/fused_gr.cu`

---

## D21-6: strata_scan_state.json Update

Previous state: 260 commits scanned (API method, hit rate limit at 6318 commits).
New state: **11,274 commits**, 100% coverage, via `git clone --no-single-branch` + `git log --name-only`.
The kernel-only subset (361 commits with ≥1 `src/kernels/cuda/` or `src/prefill/` file) is in `tools/strata_scan_state.json`.

Reproduce locally:
```bash
GH_TOKEN=... python3 tools/strata_delta.py scan --local
```
or use the strata_repo clone already at the baloon machine's `../Strata`.

---

*Delta generated 2026-12-09 from full Strata clone (git log walk, 100% coverage).*
*Master table update: increment §5 timeline row for HEAD `3c18849d` 2026-12-08 11274 commits.*
