# infccl for BI-V100 — Feature Table Delta v20

> **Source**: Niko1221/Strata **live scan 2026-12-07** (11,126 commits, 2026-09-24 → 2026-12-07)
> **Previous snapshot**: v19 — HEAD `8db8753d`, 9073 commits, 2026-11-28
> **New since v19**: **2,053 commits** (2026-11-29 → 2026-12-07)
> **Target**: Iluvatar BI-V100 (ivcore10) — zeng-bin3123/baloon & zeng-bin3123/ikun
> **Strata HEAD (live)**: `7f7dda38` (2026-12-07)

---

## D20-0  Commit Scan Update

| Metric | v19 (baloon snapshot) | v20 (live) | Delta |
|--------|-----------------------|------------|-------|
| Total Strata commits | 9,073 | **11,126** | +2,053 |
| Scan date | 2026-11-30 | **2026-12-07** | +7 days |
| HEAD SHA | `8db8753d` | **`7f7dda38`** | — |
| New commit file | `STRATA_COMMITS_FULL.txt` | `STRATA_COMMITS_FULL_v20.txt` | replace |

The 2,053 new commits break down as:

| Area | Count | Notes |
|------|-------|-------|
| Qwen4 / ling32 (new model) | ~751 | NEW: Qwen4-235B-A22B model support, different from Qwen3.6 — not directly relevant to baloon |
| Prefill kernel work | ~612 | Lots of GDN TC, WMMA, Blackwell-specific — patterns useful for Tier 2 |
| MoE / expert dispatch | ~119 | Several updates to `shared_expert.cu`, `router_top10.cu` — directly relevant |
| fused_gr work | ~31 | Critical: new K11-A wide-64 Q8 HC pipeline (D20-1 below) |
| release / infra | ~100 | — |
| Other | ~440 | — |

---

## D20-1  Critical New Kernel: `shared_expert.cu` INT8-TC Fuse (2026-12-06)

**Strata SHA**: `9f3256aee3bc`
**File**: `engine/src/kernels/cuda/shared_expert.cu` (+495 lines)

New T≥24 PDL-pipelined Q8_0 INT8-TC shared expert with scalar gate and nat_xq_ reuse.
Quoted result: **-37.4% shared+quant at T=64**.

```
cuda/shared_expert: fuse wide-64 Q8_0 INT8-TC shared expert + nat_xq_ reuse (T>=24)
```

**BI-V100 impact**: 
- PDL (`cudaLaunchKernelEx`) is **NOT available** on ivcore10 (CUDA compat 10.2). Skip PDL dispatch path.
- INT8 TC: ivcore10 has FP16 TC (HMMA.884) but NOT INT8 TC. The Q8_0 path falls back to scalar dot on our hardware.
- **Port decision**: the scalar gate + nat_xq_ reuse pattern is worth porting to `src/ix_shared_expert.cu`; skip the INT8-TC codepath entirely.
- **Action**: Update `src/ix_shared_expert.cu` with the nat_xq_ reuse pattern from this commit.
- **Baloon output**: `src/ix_shared_expert.cu` (update, Rank 0 — existing file, improvement)

---

## D20-2  `fused_gr.cu` K11-A Wide-64 Q8 HC Pipeline (2026-12-06)

**Strata SHA**: `2fc7b7f81006`
**Message**: `cuda(fused_gr): K11-A fused wide-64 Q8 hyper-connection pipeline`

This is **significant**: Strata added an EXPLICIT `wide-64` codepath for the hyper-connection pipeline. This is the same `fused_gr.cu` that baloon's `FUSED_GR_WAVE64_AUDIT.md` flagged as HIGH risk (L571 `__shfl_sync` absolute-lane problem).

**BI-V100 impact**:
- The new `wide-64` path in Strata is tagged for sm_75+ (Turing). The wave64 intrinsics pattern they use is a **direct reference** for our ivcore10 port.
- ivcore10 IS wave64. The `wide-64 Q8 HC pipeline` commit uses `warpSize == 64` explicitly.
- **Action**: Re-read `fused_gr.cu` at this SHA (`2fc7b7f81006`) and extract the K11-A wide-64 path as the port template for `src/ix_fused_gr.cu`.
- **Baloon output**: `src/ix_fused_gr.cu` (Tier 3, rank 31-40 in master table — now upgraded, wide-64 ref exists)

---

## D20-3  `router_top10.cu` BF16/FP32 Projection (2026-12-06)

**Strata SHA**: `649431b15d1c`
**Message**: `perf(cuda): add opt-in single-launch bit-exact wide BF16/FP32 projection (STRATA_ROUTER_WIDE=1)`

Ported from Noir-Lime/Strata qwen4-fast. For T=17..64 tokens, single-launch FP32 16-col grid-tiled MMVF.

**BI-V100 impact**:
- BF16 TC: NOT available on ivcore10 (see §1.3 of master table). The FP32 path is the relevant one.
- `src/ix_router_top10_wave.cu` already exists and passes tests. This new opt-in `STRATA_ROUTER_WIDE=1` path is worth reading for the batched T>1 decode path.
- **Action**: Read the MMVF 16-col tiling pattern for future multi-slot decode optimization of `ix_router_top10_wave.cu`.
- **Priority**: LOW (existing router works; this is a perf optimization)

---

## D20-4  `gdn.cu` / GDN Updates (many commits, 2026-12-01 to 2026-12-07)

164 GDN-related commits since v19. Key ones for baloon:

| SHA | Date | Key change |
|-----|------|-----------|
| `9107b35d` | 2026-12-06 | Blackwell 1-warp BV=8 (512-CTA, 0-barrier, PDL) bit-exact GDN |
| `788911681c` | 2026-12-06 | 0-ULP double-buffered cp.async GDN verify recurrence + 128-col |
| `448007c992` | 2026-12-06 | Transposed 8-col/warp 4-tile GDN TC scan (512 TC pipes) |
| `gdn_chunk.cu` family | 2026-12-05 | Strix Halo chunked WMMA GDN |

**BI-V100 impact**: All PDL and Blackwell paths are out of scope. The cp.async double-buffer and 0-ULP accumulation patterns from `788911681c` are worth studying for `src/ix_gdn.cu` (which is `gdn_step`, `gdn_conv`, `gdn_l2_norm` — already done in Phase 1). The existing `ix_gdn.cu` covers `gdn.cu`; the newer `native_gdn.cu` / `megakernel_gdn.cu` are Tier 2 items.

---

## D20-5  Volta sm_70 WMMA PF Enabled (2026-12-06)

**Strata SHA**: `da8274aefab6`
**Message**: `[Engine] Volta (sm_70): enable STRATA_PF_WMMA for Q4_K, Q5_K, Q6_K, Q8_0 on sm_70`

This is the most directly relevant architecture note: **Strata now explicitly supports Volta (sm_70) WMMA prefill**. BI-V100 is classified as "closest NVIDIA arch = Volta / sm_70" with FP16 TC (HMMA.884).

**BI-V100 impact**:
- Strata's sm_70 WMMA prefill path in `engine/src/prefill/wmma_gemm.cu` is now the tier-2 reference for `ix_qsa_pf.cu`.
- The same `tc_sm75.hpp` patterns will apply (HMMA.884 `mma.sync m8n8k4`).
- **Action**: This upgrades the priority of Tier 2 item `ix-prefill-wmma` (rank 41-50 in master table) — the Volta WMMA path is now production-tested in Strata.
- **Updated risk**: MEDIUM (from HIGH) since sm_70 path is now CI-tested.

---

## D20-6  `moe_fused_iq.cu` Spill Elimination (2026-12-06)

**Strata SHA**: `65ea1b1ae3d3`
**Message**: `prefill: eliminate moe_fused_iq inner-loop spills and scalar SMEM usage`

**BI-V100 impact**:
- `moe_fused_iq.cu` is Tier 3, rank 51-60 in master table. The spill elimination makes it more portable.
- ivcore10's register file: same size as AMD gfx906. Spill reduction is always helpful.
- **Action**: Read this diff when porting `moe_fused_iq.cu`; look for inner-loop scalar spill patterns to avoid.

---

## D20-7  `fused_gr.cu` Q8_0 Up Kernel Inject Rows Fix (2026-12-06)

**Strata SHA**: `f533df61e03d`
**Message**: `fix(fused_gr): reduce the inject rows in the Q8_0 up kernels when N==1`

**BI-V100 impact**: Bug fix. When porting `fused_gr.cu` to `src/ix_fused_gr.cu`, make sure to include this fix (single-token / N=1 inject row reduction). Without it, the port would have the same bug.

---

## D20-8  New Model: Qwen4-235B-A22B (ling32) — Scope Boundary Note

**Volume**: ~751 commits (the largest slice of v20 new commits)

The `qwen4` / `ling32` work is Qwen4-235B-A22B, a different model family from baloon's target (Qwen3.6-35B-A3B). The architecture differences:

| Item | Qwen3.6-35B-A3B (baloon target) | Qwen4-235B-A22B (ling32) |
|------|----------------------------------|--------------------------|
| Experts | 256, top-8 | 128, top-N (variable) |
| Layers | 36 | 94 |
| TP | 4× BI-V100 | 8+ GPUs required |
| Relevance | **Our target** | Reference only |

**Scope**: ling32 commits are **NOT for porting**. They may contain useful kernel patterns (rope, GDN, attention) but the model geometry is different. Read for patterns only when the matching Qwen3.6 path is unclear.

---

## D20-9  Strata Version / Release Timeline Update

| Strata version | Engine version | Date | Approx commits |
|---------------|----------------|------|----------------|
| 0.2.23 | 0.1.70 | 2026-11-27 | ~9069 |
| **0.1.71 (inkling)** | **0.1.71** | **2026-11-28** | **9073** ← v19 HEAD |
| **0.2.24** | **0.1.72** | **2026-12-02** | **~9700** |
| **0.2.25** | **0.1.75** | **2026-12-05** | **~10700** |
| **0.1.76 WIP** | **0.1.76** | **2026-12-07** | **11126** ← v20 HEAD |

---

## D20-10  Engineering Rank Updates for v20

Based on D20-1 through D20-7, the following rank changes apply to §3 of the master table:

| Feature ID | Old rank | New rank | Reason |
|-----------|---------|---------|--------|
| `ix-shared-expert-xq-reuse` | (new, was part of ix_shared_expert.cu) | **0.5** (immediate update) | nat_xq_ reuse pattern from `9f3256aee3bc`, no PDL needed |
| `ix-fused-gr` | 31-40 | **~25** (pull earlier) | K11-A wide-64 reference now exists (`2fc7b7f81006`) — reduces risk |
| `ix-prefill-wmma` | 41-50 | **~35** | Volta sm_70 WMMA path is now production-tested |
| `ix-moe-fused-iq` | 51-60 | 51-60 (unchanged) | Spill fix helps but scope unchanged |

---

## D20-11  Action Items for Next Engineer Session

1. **Immediate**: Update `src/ix_shared_expert.cu` with nat_xq_ reuse pattern from `9f3256aee3bc` (D20-1). No new test needed — existing `tests/test_shared_expert.cu` covers it.
2. **This week**: Read `fused_gr.cu` at `2fc7b7f81006` and start `src/ix_fused_gr.cu` using the K11-A wide-64 path as template (D20-2). This is the highest-risk file; the new Strata reference reduces that risk.
3. **Next**: Pull the Q8_0 inject-row bug fix (`f533df61e03d`) into the fused_gr port immediately (D20-7).
4. **Tier 2 planning**: The Volta sm_70 WMMA prefill (`da8274aefab6`) confirms `engine/src/prefill/wmma_gemm.cu` is production-tested on our target architecture analogue. Schedule `ix-prefill-wmma` (ix_qsa_pf.cu) earlier than previously planned.
5. **Tool update**: Replace `STRATA_COMMITS_FULL.txt` in baloon with the v20 live scan (11,126 commits).

---

*Delta v20 generated 2026-12-07. Next delta: run `tools/strata_delta.py` after the next significant Strata release (expected: 0.2.26 or 0.1.76 final, ~2026-12-10).*
