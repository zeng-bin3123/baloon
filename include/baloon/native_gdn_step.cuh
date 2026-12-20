// native_gdn_step.cuh — device-side addressing and validation arithmetic for the
// gated-delta-net state-step kernel (port of Ref src/kernels/cuda/gdn.cu step path).
//
// Matches the theory module GatedDeltaNetStep.lean:
//   JTHREADS := 32, MAX_H := 1, gridX S := (S + JTHREADS - 1) / JTHREADS,
//   gridY hv := (hv + MAX_H - 1) / MAX_H, srcHead h hk := h % hk.
//
// The state layout is [S][h_v][S] with j fastest.  One thread owns one (h,j) column;
// the recurrence needs no barrier.  sigmoid and softplus match the Lean definitions
// (sigmoid_f x = 1/(1+e^{-x}), softplus_f x = x > 20 ? x : log(1+e^x)).
#pragma once
#ifndef __ILUVATAR__
#error "native_gdn_step.cuh targets Iluvatar BI-V100 (ivcore10)"
#endif

#include <cuda_runtime.h>

namespace ix_gdn_step {

// Thread geometry (GatedDeltaNetStep.lean §JTHREADS, §MAX_H).
constexpr int JTHREADS = 32;
constexpr int MAX_H    = 1;

// Grid helpers (GatedDeltaNetStep.lean §gridX, §gridY).
__host__ __device__ inline int gridX(int S)  { return (S  + JTHREADS - 1) / JTHREADS; }
__host__ __device__ inline int gridY(int hv) { return (hv + MAX_H    - 1) / MAX_H;    }

// Head pairing (GatedDeltaNetStep.lean §srcHead).
__host__ __device__ inline int srcHead(int h, int hk) { return h % hk; }

// Activation helpers (GatedDeltaNetStep.lean §sigmoid_f, §softplus_f).
__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float softplus_f(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

// State addressing: flat index into [S][h_v][S] for column (i, h, j).
__host__ __device__ inline long state_idx(int i, int h, int j, int hv, int S) {
    return (long)i * hv * S + (long)h * S + j;
}

// Launch validation (GatedDeltaNetStep.lean §real_geometry_blocks).
__host__ inline bool launch_valid(int S, int hv) {
    return S > 0 && S <= 128 && hv > 0;
}

}  // namespace ix_gdn_step

