# INFCCL Feature Table — v22 Delta (2026-12-08 → 2026-12-13)

> **Generated**: 2026-12-14
> **Previous HEAD**: `3c18849d` (2026-12-08, v21 delta)
> **Current HEAD**: `53f58154` (2026-12-13)
> **New commits**: ~165 (Strata: 11274→11439)
> **Scan method**: full paginated GitHub API (115 pages × 100 commits, 11439 total)
> **Commits file**: STRATA_COMMITS_FULL.txt (11439 lines, pushed to baloon main)

---

## D22-0: What Changed at a Glance

| Item | Before (v21) | Now (v22) |
|------|-------------|-----------|
| Strata commits | 11,274 | **11,439** |
| HEAD | `3c18849d` | `53f58154` |
| New CUDA kernel work | (see below) | SYCL MMVQ KREG, HIP KV-grow fix, Q4S stabilized |
| gfx906 (MI50) reference | mentioned | **benchmark numbers landed** (commit `4ece090b`) |
| STRATA_HIP_WMMA | gfx11 unknown | `auto` on gfx11 confirmed (`1d23fe62`) |
| HIP elastic KV | race condition known | **fixed** (`5173db09`) |

---

## D22-1: Critical Reference — MI50 (gfx906) Benchmark Numbers

**Commit `4ece090b` (2026-12-07)**: "MI50 32 GB (gfx906) / Qwen4-35B-A3B Q8_0 + MTP on a source-built 0.2.27 q4_lite"

This is the **single most important v22 addition for BI-V100 targeting**. gfx906 (MI50) is the closest publicly tested hardware to ivcore10 — both are wave64 GPUs with 32GB HBM2, no BF16 TC, and PCIe interconnect.

| Metric | MI50 gfx906 Q8_0+MTP | Strata V100 sm_70 | Target BI-V100 |
|--------|----------------------|-------------------|----------------|
| Decode (MTP) | see bench-results doc | 38–51 tok/s | ≥35 tok/s |
| Build | q4_lite 0.2.27 source | 0.2.27 | baloon main |
| Quant | Q8_0 + MTP drafter | Q8_0 + MTP | Q8_0 + MTP |
| Expert layout | Q4S v6 mmap not needed | — | port when stable |

**Engineer action**: pull `docs/bench-results/` from Strata HEAD `53f58154` to get the actual tok/s numbers for MI50. This sets the floor for BI-V100.

---

## D22-2: HIP KV-Grow Race Fixed (apply to baloon immediately)

**Commit `5173db09` (2026-12-09)**: "engine/hip: the elastic K/V maps a pool's chunks before it zeroes any of them"

**Problem**: `pool_grow()` was zeroing KV cache chunks before mapping them. Under concurrent access this caused stale reads visible to other wavefronts.
**Fix**: map all chunks, then zero.

**ivcore10 impact**: baloon's infccl AllReduce and KV cache code may have the same latent race if they use the same grow pattern. Apply the fix pattern to any `ix_kv_*.cu` grow path.

**How to get the diff**:
```bash
# On the local Strata clone
git show 5173db09 -- engine/src/kernels/cuda/kv_q8.cu engine/src/kernels/cuda/kv_q4.cu
# Look for pool_grow / map-before-zero pattern
```

---

## D22-3: SYCL MMVQ KREG + Fused HC (reference for ivcore10 optimizations)

**Commit `c7ae8583` (2026-12-08)**: "sycl: add opt-in MMVQ KREG, bitwise IQ table decode, QSA batch verify, and fused hyper-connection reads"

This SYCL port adds three features that have CUDA equivalents already in Strata, and all three are relevant to the BI-V100 port:

| Feature | SYCL commit | CUDA original | ivcore10 notes |
|---------|-------------|---------------|----------------|
| MMVQ KREG (register-tiled inner loop) | `c7ae8583` | native_mmvq.cu KREG flag | Evaluate: may trade regs for latency on ivcore10 |
| Bitwise IQ table decode | `c7ae8583` | iq_kernels.cu | Port after IQ2/IQ3 base port done |
| QSA batch verify | `c7ae8583` | verify_kernels.cu | Phase 2 — multiple verify slots per kernel |
| Fused HC reads | `c7ae8583` | fused_gr.cu | Already in plan (Tier-3 `ix-fused-gr`) |

---

## D22-4: Q4S Expert Layout v6 Stabilized (track but don't port yet)

**Commit `167e597d` (2026-12-08)**: "q4s,cpu: per-expert v6 layout, Q4sExpertSource mmap, elastic hot-expert cache, and 0-ULP CPU pool"
**Commit `0053c807` (2026-12-08)**: "cuda,hip: Q4S grouped decode/verify, Tensor-Core prefill streaming, and MTP.strata drafter"

Q4S is Strata's new expert quantization format (Gyro trellis codebook + grouped decode). It is now stable across CUDA, HIP, and SYCL.

**ivcore10 verdict**: **SKIP for now.** Q4S requires:
- Trellis codebook decode (dp4a + LUT16 — `dp4a` not confirmed on ivcore10)
- Grouped TC prefill (sm_75+ path)
- v6 layout mmap (not in GGUF baseline)

Track `q4_pair_reuse.cu` and `iq_kernels.cu` Gyro-L paths for when dp4a is confirmed.

---

## D22-5: QSA LSA Indexer — New Attention Architecture (Phase 2+)

Three consecutive commits on 2026-12-08:
- `0a3511b4` PR 3.1: verify anchor sharing, elastic ix_pooled, and k8v4 IMMA prompt attn
- `91671500` PR 3.2: LSA zero-materialization indexer and 1.125×2^e bucketed decode graphs
- `06740002` PR 3.3: opt-in --qsa-lsa semantic mutual-NN Ward clustering

**What it is**: QSA now has an optional learned sparse attention indexer (LSA) that reduces decode attention to a subset of KV blocks. The k8v4 IMMA path uses INT8 matrix multiply for the attention score pass.

**ivcore10 impact**:
- k8v4 IMMA: `mma.sync m8n4k8` — check if ivcore10 has this instruction (not known yet, need probe)
- LSA indexer (native_qsa_indexer.cu): no warp intrinsics, copy-safe
- bucketed graphs: graph capture may fail on ivcore10 (CUDA 10.2 limit)

**Engineer action**: add `probe_imma.cu` to tests/ — probe m8n4k8 INT8 TC on ivcore10. If available, `ix_qsa_decode_attn.cu` can use the k8v4 path instead of falling back to FP16.

---

## D22-6: Megakernel GDN + PDL Fused (Phase 2 optimization)

From strata_scan_state.json (v21 discovery) + v22 confirmation:

**Commits** (discovered via scan state, present in Strata since ~Dec 7):
- `c0e6168506d0` / `7c3f971e1149`: "engine: iq_kernels.cu, megakernel_gdn.cu, moe_fused_iq.cu"
- `d3b59978e738`: includes `megakernel_gdn.cu`, `megakernel.hpp`, `rdna3_wddm_guard.hpp`, `moe_p1a.cu`, `moe_f16_common.cuh`

**What is megakernel_gdn.cu**: A fused single-launch kernel that combines GDN recurrence + elementwise ops + (optionally) attention, eliminating kernel launch overhead between GDN and downstream ops. Uses PDL for persistent thread pools on sm_90+.

**ivcore10 verdict**: 
- PDL (persistent thread launch) is sm_90 only → **skip PDL**
- Fusion concept (merge GDN + elementwise in one launch) → **port without PDL**
- `moe_p1a.cu` (new prefill pass 1a) → Evaluate in Phase 2

---

## D22-7: WMMA on gfx11 (confirms WMMA path direction for ivcore10)

**Commit `1d23fe62` (2026-12-09)**: "AMD_HIP.md: STRATA_HIP_WMMA=auto also on gfx11"

Previously `STRATA_HIP_WMMA` was only auto-enabled on gfx12. Now gfx11 is also added. This is Strata's WMMA flag for enabling wave-matrix multiply operations on AMD HIP.

**ivcore10 implication**: ivcore10 has FP16 TC (HMMA.884 confirmed via libcutlass.so). The question is whether the WMMA/TC path in `wmma_gemm.cu` and `gdn_tc.cuh` will compile with ivcore10's clang-16 targeting `-x cuda`. The gfx11 addition suggests the path is being broadened.

**Engineer action**: After Phase 1 completes, compile `wmma_gemm.cu` with `--cuda-gpu-arch=ivcore10` and check if `mma.sync m8n8k4` or the `wmma::` namespace compiles. If yes, the `gdn_tc.cuh` GDN TC scan (commit `448007c9`) is immediately applicable.

---

## D22-8: UniEP Intra-Rank Multicast (future multi-GPU path)

**Commit `44b63733` (2026-12-08)**: "comm,program(pr4.1): UniEP intra-rank multicast, comm->comp cursor, fixed-slot combine, and split DFlash2"

UniEP (Unified Expert Parallelism) adds intra-rank multicast for expert activations — instead of AllReduce, each rank multicasts its expert output to peers. This is a fundamentally different comm pattern than the current infccl AllReduce approach.

**ivcore10 verdict**: SKIP for Phase 1-2. The PCIe-only constraint on BI-V100 means multicast performance depends on PCIe bandwidth, which may not be better than AllReduce. Track for Phase 3 if infccl P2P AllReduce is the bottleneck.

---

## D22-9: Updated Feature Backlog (§3 additions from v21+v22)

Additions to the master table §3 backlog, in rank order after the existing Tier 1-3:

| Rank | Feature ID | Strata file | Priority | Notes |
|------|-----------|-------------|----------|-------|
| 0.4 | `ix-dense-i8-tc` | `dense_i8_tc.cu` | EVALUATE | INT8-TC decode at T≥33; probe first |
| 0.6 | `ix-shared-expert-tc` | `shared_expert.cu` v21 INT8 path | HIGH | `9f3256ae` — wide-64 Q8_0 INT8-TC |
| 0.8 | `ix-router-fast-256x8` | `router_top10.cu` v21 | HIGH | `cc13434f` batch routing + vec4 combine |
| 1.0 | `ix-kv-grow-fix` | kv_q8.cu / kv_q4.cu | MUST-FIX | `5173db09` map-before-zero pattern |
| 2.5 | `ix-qsa-lsa-indexer` | `native_qsa_indexer.cu` | MEDIUM | No warp ops; copy-safe after probe_imma |
| 2.6 | `probe-imma` | tests/probe_imma.cu | MUST-RUN | Probe k8v4 m8n4k8 INT8 TC on ivcore10 |
| 3.5 | `ix-megakernel-gdn` | `megakernel_gdn.cu` | LOW (Phase 2) | Fuse GDN+elem without PDL |
| skip | `q4s`, `loop_adapter`, `mla_latent_attn` | various | SKIP | Wrong arch / model |

---

## D22-10: Strata Version Timeline (update to §5)

| Strata version | HEAD | Date | Commits |
|---------------|------|------|---------|
| (v21 cutoff) | `3c18849d` | 2026-12-08 | 11,274 |
| **0.2.32 (est)** | `53f58154` | **2026-12-13** | **11,439** |

---

## D22-11: Wave64 Audit — New Files

New files from v21 scan state that need wave64 audit before porting:

| File | Lines (est) | wave64 risk | Audit note |
|------|-------------|-------------|------------|
| `rdna_gr.cu` | ~300 | LOW | RDNA2 pure wave64 HC; direct reference for `ix_fused_gr.cu` down kernel |
| `rdna_mmvq.cu` | ~400 | LOW | RDNA2 MMVQ variants; LDS GQA pattern |
| `qsa_pattn.cu` | ~600 | MEDIUM | QSA prompt attn variant; Volta path exists |
| `dense_i8_tc.cu` | ~600 | HIGH | INT8-TC; cp.async + PDL (must remove PDL) |
| `megakernel_gdn.cu` | ~300 | MEDIUM | PDL-gated; usable without PDL |
| `q4_pair_reuse.cu` | ~200 | LOW | Pair reuse for Gyro decode; track only |
| `vhead_bitplane.cu` | ~200 | LOW | Vocabulary head bitplane; defer |

---

## D22-12: strata_scan_state.json Status

Previous (v21): 361 kernel-only commits tracked via full git clone.
Current (v22): The full 11,439-commit list is now in STRATA_COMMITS_FULL.txt (pushed to baloon main, 2026-12-14). The JSON scan state captures the kernel-commit→file mapping for the most recent epoch.

Reproduce the scan:
```bash
# Full commit list from baloon
wc -l STRATA_COMMITS_FULL.txt  # should show 11440 (header + 11439)

# Or re-scan via GitHub API (rate limit: 5000/hour with auth)
GH_TOKEN=... python3 -c "
import urllib.request, json, base64, time
# Fetch all 115 pages of Strata commits (100/page)
# See tools/strata_repo.py for full implementation
"
```

---

*Delta generated 2026-12-14 from full Strata commit scan via GitHub API (11439 commits, 115 pages, rate limit 5000/hr).*
*Full commit list in STRATA_COMMITS_FULL.txt. Master table update: append §5 row for HEAD `53f58154` 2026-12-13 11439 commits.*
*Previous delta: INFCCL_FEATURE_TABLE_v21_delta.md (2026-12-09).*
