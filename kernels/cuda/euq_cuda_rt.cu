// kernels/cuda/euq_cuda_rt.cu — Native CUDA Runtime C-ABI Library for `.eukc v1`
//
// Wraps `euq_llm.cuh` (`EUQ-4` LM4, `EUQ-3` Q3H, `EUQ-Q8_SPLIT`, `Block-FWHT-64`)
// with:
//   - Fused BF16/FP16/FP32 iMix 1/chan_scale + tail-pad + RHT + FWHT-64 + Q8_1
//   - Direct BF16/FP16/FP32 output store (eliminates separate cast kernel launch!)
//   - High-occupancy 32-row CTA GEMV for RTX 3090 (82 SMs) on decode M<=4
//   - Batched Top-K MoE EUQ-3 (Q3H) kernel launching ALL `top_k` routed experts
//     in 2 fused launches total (`grid.z = top_k`) instead of `3 * top_k` launches!
//   - Zero-copy `.eukc v1` mmap-to-CUDA plane uploader with optional CRC32C check.
//
// Zero PyTorch C++ ABI coupling — callable directly from Python via `ctypes`.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "euq_cartridge.h"
#include "euq_llm.cuh"

#ifdef _WIN32
#  define EUQ_RT_EXPORT __declspec(dllexport)
#else
#  define EUQ_RT_EXPORT __attribute__((visibility("default")))
#endif

// dtype codes: 0 = float32, 1 = float16, 2 = bfloat16
static __device__ __forceinline__ float euq_rt_load_elem(const void* ptr, euq_u64 idx, int dtype) {
  if (dtype == 2) return __bfloat162float(((const __nv_bfloat16*)ptr)[idx]);
  if (dtype == 1) return __half2float(((const __half*)ptr)[idx]);
  return ((const float*)ptr)[idx];
}

static __device__ __forceinline__ void euq_rt_store_elem(void* ptr, euq_u64 idx, float v, int dtype) {
  if (dtype == 2) ((__nv_bfloat16*)ptr)[idx] = __float2bfloat16(v);
  else if (dtype == 1) ((__half*)ptr)[idx] = __float2half(v);
  else ((float*)ptr)[idx] = v;
}

// ---- 1. Fused Activation Scale + FWHT-64 + Q8_1 Kernels ---------------------

extern "C" __global__ void __launch_bounds__(128, 8) euq_rt_fwht64_scaled_q8_kernel(
    const void* __restrict__ x, const float* __restrict__ inv_s,
    EuqDevBlockQ8_1* __restrict__ out_q8,
    int M, int K_orig, int K_pad, euq_u32 seed, int dtype) {
  int m    = (int)blockIdx.y;
  int warp = (int)blockIdx.x * ((int)blockDim.x >> 5) + ((int)threadIdx.x >> 5);
  int lane = (int)threadIdx.x & 31;
  int n_b64 = K_pad >> 6;
  if (m >= M || warp >= n_b64) return;

  euq_u32 k0 = (euq_u32)(warp * 64 + lane);
  euq_u32 k1 = k0 + 32u;
  euq_u64 row_off = (euq_u64)m * (euq_u64)K_orig;

  float v0 = 0.0f;
  if ((int)k0 < K_orig) {
    v0 = euq_rt_load_elem(x, row_off + (euq_u64)k0, dtype);
    if (inv_s) v0 *= __ldg(inv_s + k0);
    v0 *= euq_dev_rht_sign(k0, seed);
  }
  float v1 = 0.0f;
  if ((int)k1 < K_orig) {
    v1 = euq_rt_load_elem(x, row_off + (euq_u64)k1, dtype);
    if (inv_s) v1 *= __ldg(inv_s + k1);
    v1 *= euq_dev_rht_sign(k1, seed);
  }

  v0 = euq_dev_fwht32_warp(v0);
  v1 = euq_dev_fwht32_warp(v1);

  float a0 = (v0 + v1) * 0.125f;
  float a1 = (v0 - v1) * 0.125f;

  EuqDevBlockQ8_1* dst = out_q8 + (euq_u64)m * (euq_u64)(K_pad >> 5) + (euq_u64)(warp * 2);
  euq_dev_store_q8_warp(a0, dst,     lane);
  euq_dev_store_q8_warp(a1, dst + 1, lane);
}

extern "C" __global__ void __launch_bounds__(128, 8) euq_rt_act_scaled_q8_kernel(
    const void* __restrict__ x, const float* __restrict__ inv_s,
    EuqDevBlockQ8_1* __restrict__ out_q8,
    int M, int K_orig, int K_pad, int dtype) {
  int m    = (int)blockIdx.y;
  int warp = (int)blockIdx.x * ((int)blockDim.x >> 5) + ((int)threadIdx.x >> 5);
  int lane = (int)threadIdx.x & 31;
  int n_b32 = K_pad >> 5;
  if (m >= M || warp >= n_b32) return;

  int k = warp * 32 + lane;
  float v = 0.0f;
  if (k < K_orig) {
    v = euq_rt_load_elem(x, (euq_u64)m * (euq_u64)K_orig + (euq_u64)k, dtype);
    if (inv_s) v *= __ldg(inv_s + k);
  }
  euq_dev_store_q8_warp(v, out_q8 + (euq_u64)m * (euq_u64)n_b32 + (euq_u64)warp, lane);
}

// ---- 2. High-Occupancy Direct-Dtype EUQ-4 (LM4), EUQ-3 (Q3H), Q8_SPLIT ------
// 128 threads/CTA = 16 8-lane sub-warps = 32 rows/CTA -> doubles CTA count on
// Ampere RTX 3090 (82 SMs) and writes BF16/FP16/FP32 directly (no 3rd kernel!).

extern "C" __global__ void __launch_bounds__(128, 6) euq_rt_lm4_gemv_out_kernel(
    const euq_u8* __restrict__ qs, const euq_u16* __restrict__ sc,
    const EuqDevBlockQ8_1* __restrict__ x_q8, void* __restrict__ y_out,
    int M, int N, int K, int group_size, int y_dtype) {
  int m   = (int)blockIdx.y;
  int tid = (int)threadIdx.x;
  int n_b32 = K >> 5;
  int g_shift = (group_size == 128) ? 2 : 1;
  int ng = K / group_size;

  __shared__ __align__(16) EuqDevBlockQ8_1 s_xq[256];
  const EuqDevBlockQ8_1* x_src = x_q8 + (euq_u64)m * (euq_u64)n_b32;
  int use_smem = (n_b32 <= 256);
  if (use_smem) {
    const uint4* src4 = (const uint4*)x_src;
    uint4* dst4 = (uint4*)s_xq;
    int n_u4 = n_b32 * 3;
    for (int i = tid; i < n_u4; i += 128) dst4[i] = src4[i];
    __syncthreads();
  }
  const EuqDevBlockQ8_1* xptr = use_smem ? s_xq : x_src;

  int sub = tid >> 3;
  int sl  = tid & 7;
  int r0  = (int)blockIdx.x * 32 + sub * 2;
  if (m >= M || r0 >= N) return;
  int r1 = r0 + 1;
  int has_r1 = (r1 < N);

  euq_u64 row_qb = (euq_u64)(K >> 1);
  const euq_u8*  p0 = qs + (euq_u64)r0 * row_qb;
  const euq_u16* s0 = sc + (euq_u64)r0 * (euq_u64)ng;
  const euq_u8*  p1 = has_r1 ? (p0 + row_qb) : p0;
  const euq_u16* s1 = has_r1 ? (s0 + (euq_u64)ng) : s0;

  float a0 = 0.0f, a1 = 0.0f;
  #pragma unroll 1
  for (int b = sl; b < n_b32; b += 8) {
    const EuqDevBlockQ8_1* xb = xptr + b;
    uint4 x0 = *(const uint4*)(xb->qs);
    uint4 x1 = *(const uint4*)(xb->qs + 16);
    float xd = xb->d;
    int g = b >> g_shift;

    uint4 pk0 = euq_dev_ld_cs_u4(p0 + (euq_u64)b * 16ull);
    float sc0 = euq_dev_f16(__ldg(s0 + g)) * xd;
    a0 = fmaf(sc0, (float)euq_dev_nf4_dot32<2>(pk0, x0, x1), a0);

    if (has_r1) {
      uint4 pk1 = euq_dev_ld_cs_u4(p1 + (euq_u64)b * 16ull);
      float sc1 = euq_dev_f16(__ldg(s1 + g)) * xd;
      a1 = fmaf(sc1, (float)euq_dev_nf4_dot32<2>(pk1, x0, x1), a1);
    }
  }

  euq_u32 qmask = 0xffu << (tid & 24);
  a0 += __shfl_xor_sync(qmask, a0, 4);
  a0 += __shfl_xor_sync(qmask, a0, 2);
  a0 += __shfl_xor_sync(qmask, a0, 1);
  if (has_r1) {
    a1 += __shfl_xor_sync(qmask, a1, 4);
    a1 += __shfl_xor_sync(qmask, a1, 2);
    a1 += __shfl_xor_sync(qmask, a1, 1);
  }
  if (sl == 0) {
    const float inv = 1.0f / 127.0f;
    euq_u64 base = (euq_u64)m * (euq_u64)N;
    euq_rt_store_elem(y_out, base + (euq_u64)r0, a0 * inv, y_dtype);
    if (has_r1) euq_rt_store_elem(y_out, base + (euq_u64)r1, a1 * inv, y_dtype);
  }
}

extern "C" __global__ void __launch_bounds__(128, 6) euq_rt_q3h_gemv_out_kernel(
    const euq_u8* __restrict__ q2_p, const euq_u16* __restrict__ sc,
    const euq_u8* __restrict__ q1_p, const EuqDevBlockQ8_1* __restrict__ x_q8,
    void* __restrict__ y_out, int M, int N, int K, int group_size, int y_dtype) {
  int m   = (int)blockIdx.y;
  int tid = (int)threadIdx.x;
  int n_b32 = K >> 5;
  int n_b64 = K >> 6;
  int g_shift = (group_size == 128) ? 1 : 0;
  int ng = K / group_size;

  __shared__ __align__(16) EuqDevBlockQ8_1 s_xq[256];
  const EuqDevBlockQ8_1* x_src = x_q8 + (euq_u64)m * (euq_u64)n_b32;
  int use_smem = (n_b32 <= 256);
  if (use_smem) {
    const uint4* src4 = (const uint4*)x_src;
    uint4* dst4 = (uint4*)s_xq;
    int n_u4 = n_b32 * 3;
    for (int i = tid; i < n_u4; i += 128) dst4[i] = src4[i];
    __syncthreads();
  }
  const EuqDevBlockQ8_1* xptr = use_smem ? s_xq : x_src;

  int sub = tid >> 3;
  int sl  = tid & 7;
  int r0  = (int)blockIdx.x * 32 + sub * 2;
  if (m >= M || r0 >= N) return;
  int r1 = r0 + 1;
  int has_r1 = (r1 < N);

  euq_u64 q2_rb = (euq_u64)(K >> 2);
  euq_u64 q1_rb = (euq_u64)(K >> 3);
  const euq_u8*  p2_0 = q2_p + (euq_u64)r0 * q2_rb;
  const euq_u8*  p1_0 = q1_p + (euq_u64)r0 * q1_rb;
  const euq_u16* s0   = sc   + (euq_u64)r0 * (euq_u64)ng;
  const euq_u8*  p2_1 = has_r1 ? (p2_0 + q2_rb) : p2_0;
  const euq_u8*  p1_1 = has_r1 ? (p1_0 + q1_rb) : p1_0;
  const euq_u16* s1   = has_r1 ? (s0 + (euq_u64)ng) : s0;

  float a0 = 0.0f, a1 = 0.0f;
  #pragma unroll 1
  for (int b64 = sl; b64 < n_b64; b64 += 8) {
    const EuqDevBlockQ8_1* xb0 = xptr + b64 * 2;
    const EuqDevBlockQ8_1* xb1 = xb0 + 1;
    uint4 x0 = *(const uint4*)(xb0->qs), x1 = *(const uint4*)(xb0->qs + 16);
    uint4 x2 = *(const uint4*)(xb1->qs), x3 = *(const uint4*)(xb1->qs + 16);
    float d0 = xb0->d, d1 = xb1->d;
    int g = b64 >> g_shift;

    uint4 q2a = euq_dev_ld_cs_u4(p2_0 + (euq_u64)b64 * 16ull);
    uint2 q1a = euq_dev_ld_cs_u2(p1_0 + (euq_u64)b64 * 8ull);
    float sc0 = euq_dev_f16(__ldg(s0 + g));
    a0 = fmaf(sc0, euq_dev_q3h_dot64(q2a, q1a, x0, x1, x2, x3, d0, d1), a0);

    if (has_r1) {
      uint4 q2b = euq_dev_ld_cs_u4(p2_1 + (euq_u64)b64 * 16ull);
      uint2 q1b = euq_dev_ld_cs_u2(p1_1 + (euq_u64)b64 * 8ull);
      float sc1 = euq_dev_f16(__ldg(s1 + g));
      a1 = fmaf(sc1, euq_dev_q3h_dot64(q2b, q1b, x0, x1, x2, x3, d0, d1), a1);
    }
  }

  euq_u32 qmask = 0xffu << (tid & 24);
  a0 += __shfl_xor_sync(qmask, a0, 4);
  a0 += __shfl_xor_sync(qmask, a0, 2);
  a0 += __shfl_xor_sync(qmask, a0, 1);
  if (has_r1) {
    a1 += __shfl_xor_sync(qmask, a1, 4);
    a1 += __shfl_xor_sync(qmask, a1, 2);
    a1 += __shfl_xor_sync(qmask, a1, 1);
  }
  if (sl == 0) {
    const float inv = 1.0f / 127.0f;
    euq_u64 base = (euq_u64)m * (euq_u64)N;
    euq_rt_store_elem(y_out, base + (euq_u64)r0, a0 * inv, y_dtype);
    if (has_r1) euq_rt_store_elem(y_out, base + (euq_u64)r1, a1 * inv, y_dtype);
  }
}

extern "C" __global__ void __launch_bounds__(256, 4) euq_rt_q8_gemv_out_kernel(
    const euq_i8* __restrict__ qs, const euq_u16* __restrict__ sc,
    const EuqDevBlockQ8_1* __restrict__ x_q8, void* __restrict__ y_out,
    int M, int N, int K, int group_size, int y_dtype) {
  int m   = (int)blockIdx.y;
  int tid = (int)threadIdx.x;
  int n_b32 = K >> 5;
  int g_shift = (group_size == 128) ? 2 : 1;
  int ng = K / group_size;

  __shared__ __align__(16) EuqDevBlockQ8_1 s_xq[256];
  const EuqDevBlockQ8_1* x_src = x_q8 + (euq_u64)m * (euq_u64)n_b32;
  int use_smem = (n_b32 <= 256);
  if (use_smem) {
    const uint4* src4 = (const uint4*)x_src;
    uint4* dst4 = (uint4*)s_xq;
    int n_u4 = n_b32 * 3;
    for (int i = tid; i < n_u4; i += 256) dst4[i] = src4[i];
    __syncthreads();
  }
  const EuqDevBlockQ8_1* xptr = use_smem ? s_xq : x_src;

  int sub = tid >> 3;
  int sl  = tid & 7;
  int r0  = (int)blockIdx.x * 64 + sub * 2;
  if (m >= M || r0 >= N) return;
  int r1 = r0 + 1;
  int has_r1 = (r1 < N);

  const euq_u8*  p0 = (const euq_u8*)qs + (euq_u64)r0 * (euq_u64)K;
  const euq_u16* s0 = sc + (euq_u64)r0 * (euq_u64)ng;
  const euq_u8*  p1 = has_r1 ? (p0 + (euq_u64)K) : p0;
  const euq_u16* s1 = has_r1 ? (s0 + (euq_u64)ng) : s0;

  float a0 = 0.0f, a1 = 0.0f;
  #pragma unroll 1
  for (int b = sl; b < n_b32; b += 8) {
    const EuqDevBlockQ8_1* xb = xptr + b;
    uint4 x0 = *(const uint4*)(xb->qs);
    uint4 x1 = *(const uint4*)(xb->qs + 16);
    float xd = xb->d;
    int g = b >> g_shift;

    uint4 w0a = euq_dev_ld_cs_u4(p0 + (euq_u64)b * 32ull);
    uint4 w0b = euq_dev_ld_cs_u4(p0 + (euq_u64)b * 32ull + 16ull);
    int d0 = euq_dev_dp4a((int)w0a.x, (int)x0.x, 0);
    d0 = euq_dev_dp4a((int)w0a.y, (int)x0.y, d0);
    d0 = euq_dev_dp4a((int)w0a.z, (int)x0.z, d0);
    d0 = euq_dev_dp4a((int)w0a.w, (int)x0.w, d0);
    d0 = euq_dev_dp4a((int)w0b.x, (int)x1.x, d0);
    d0 = euq_dev_dp4a((int)w0b.y, (int)x1.y, d0);
    d0 = euq_dev_dp4a((int)w0b.z, (int)x1.z, d0);
    d0 = euq_dev_dp4a((int)w0b.w, (int)x1.w, d0);
    a0 = fmaf(euq_dev_f16(__ldg(s0 + g)) * xd, (float)d0, a0);

    if (has_r1) {
      uint4 w1a = euq_dev_ld_cs_u4(p1 + (euq_u64)b * 32ull);
      uint4 w1b = euq_dev_ld_cs_u4(p1 + (euq_u64)b * 32ull + 16ull);
      int d1 = euq_dev_dp4a((int)w1a.x, (int)x0.x, 0);
      d1 = euq_dev_dp4a((int)w1a.y, (int)x0.y, d1);
      d1 = euq_dev_dp4a((int)w1a.z, (int)x0.z, d1);
      d1 = euq_dev_dp4a((int)w1a.w, (int)x0.w, d1);
      d1 = euq_dev_dp4a((int)w1b.x, (int)x1.x, d1);
      d1 = euq_dev_dp4a((int)w1b.y, (int)x1.y, d1);
      d1 = euq_dev_dp4a((int)w1b.z, (int)x1.z, d1);
      d1 = euq_dev_dp4a((int)w1b.w, (int)x1.w, d1);
      a1 = fmaf(euq_dev_f16(__ldg(s1 + g)) * xd, (float)d1, a1);
    }
  }

  euq_u32 qmask = 0xffu << (tid & 24);
  a0 += __shfl_xor_sync(qmask, a0, 4);
  a0 += __shfl_xor_sync(qmask, a0, 2);
  a0 += __shfl_xor_sync(qmask, a0, 1);
  if (has_r1) {
    a1 += __shfl_xor_sync(qmask, a1, 4);
    a1 += __shfl_xor_sync(qmask, a1, 2);
    a1 += __shfl_xor_sync(qmask, a1, 1);
  }
  if (sl == 0) {
    euq_u64 base = (euq_u64)m * (euq_u64)N;
    euq_rt_store_elem(y_out, base + (euq_u64)r0, a0, y_dtype);
    if (has_r1) euq_rt_store_elem(y_out, base + (euq_u64)r1, a1, y_dtype);
  }
}

// ---- 3. Batched Top-K MoE EUQ-3 (Q3H) Kernels (ALL top_k Experts in 2 Launches!) ----
// Handles Qwen4-35B-A3B (`E=256`, `top_k=8`) with zero per-expert launch overhead:
//   - `x` is either [M, K_orig] (`x_per_expert=0`, for gate_up) or [M, top_k, K_orig] (`x_per_expert=1`, for down)
//   - `expert_ids` is [M, top_k] int32
//   - `y_out` is [M, top_k, N] in y_dtype

extern "C" __global__ void __launch_bounds__(128, 8) euq_rt_moe_fwht64_q8_kernel(
    const void* __restrict__ x, const float* __restrict__ inv_s_all,
    const int32_t* __restrict__ expert_ids, EuqDevBlockQ8_1* __restrict__ out_q8,
    int M, int top_k, int K_orig, int K_pad, euq_u32 seed, int dtype, int x_per_expert) {
  int m    = (int)blockIdx.y;
  int tk   = (int)blockIdx.z;
  int warp = (int)blockIdx.x * ((int)blockDim.x >> 5) + ((int)threadIdx.x >> 5);
  int lane = (int)threadIdx.x & 31;
  int n_b64 = K_pad >> 6;
  if (m >= M || tk >= top_k || warp >= n_b64) return;

  int eid = expert_ids[(euq_u64)m * (euq_u64)top_k + (euq_u64)tk];
  const float* inv_s = inv_s_all ? (inv_s_all + (euq_u64)eid * (euq_u64)K_orig) : NULL;
  euq_u64 x_row = x_per_expert ? ((euq_u64)m * (euq_u64)top_k + (euq_u64)tk) : (euq_u64)m;
  euq_u64 row_off = x_row * (euq_u64)K_orig;

  euq_u32 k0 = (euq_u32)(warp * 64 + lane);
  euq_u32 k1 = k0 + 32u;
  float v0 = 0.0f;
  if ((int)k0 < K_orig) {
    v0 = euq_rt_load_elem(x, row_off + (euq_u64)k0, dtype);
    if (inv_s) v0 *= __ldg(inv_s + k0);
    v0 *= euq_dev_rht_sign(k0, seed);
  }
  float v1 = 0.0f;
  if ((int)k1 < K_orig) {
    v1 = euq_rt_load_elem(x, row_off + (euq_u64)k1, dtype);
    if (inv_s) v1 *= __ldg(inv_s + k1);
    v1 *= euq_dev_rht_sign(k1, seed);
  }

  v0 = euq_dev_fwht32_warp(v0);
  v1 = euq_dev_fwht32_warp(v1);

  float a0 = (v0 + v1) * 0.125f;
  float a1 = (v0 - v1) * 0.125f;

  euq_u64 slot = (euq_u64)m * (euq_u64)top_k + (euq_u64)tk;
  EuqDevBlockQ8_1* dst = out_q8 + slot * (euq_u64)(K_pad >> 5) + (euq_u64)(warp * 2);
  euq_dev_store_q8_warp(a0, dst,     lane);
  euq_dev_store_q8_warp(a1, dst + 1, lane);
}

extern "C" __global__ void __launch_bounds__(128, 6) euq_rt_moe_q3h_gemv_kernel(
    const euq_u8* __restrict__ q2_all, const euq_u16* __restrict__ sc_all,
    const euq_u8* __restrict__ q1_all, const int32_t* __restrict__ expert_ids,
    const EuqDevBlockQ8_1* __restrict__ x_q8, void* __restrict__ y_out,
    int M, int top_k, int N, int K, int group_size, int y_dtype) {
  int m   = (int)blockIdx.y;
  int tk  = (int)blockIdx.z;
  int tid = (int)threadIdx.x;
  int n_b32 = K >> 5;
  int n_b64 = K >> 6;
  int g_shift = (group_size == 128) ? 1 : 0;
  int ng = K / group_size;

  euq_u64 slot = (euq_u64)m * (euq_u64)top_k + (euq_u64)tk;
  int eid = expert_ids[slot];

  __shared__ __align__(16) EuqDevBlockQ8_1 s_xq[256];
  const EuqDevBlockQ8_1* x_src = x_q8 + slot * (euq_u64)n_b32;
  int use_smem = (n_b32 <= 256);
  if (use_smem) {
    const uint4* src4 = (const uint4*)x_src;
    uint4* dst4 = (uint4*)s_xq;
    int n_u4 = n_b32 * 3;
    for (int i = tid; i < n_u4; i += 128) dst4[i] = src4[i];
    __syncthreads();
  }
  const EuqDevBlockQ8_1* xptr = use_smem ? s_xq : x_src;

  int sub = tid >> 3;
  int sl  = tid & 7;
  int r0  = (int)blockIdx.x * 32 + sub * 2;
  if (m >= M || tk >= top_k || r0 >= N) return;
  int r1 = r0 + 1;
  int has_r1 = (r1 < N);

  euq_u64 q2_rb = (euq_u64)(K >> 2);
  euq_u64 q1_rb = (euq_u64)(K >> 3);
  euq_u64 e_q2_off = (euq_u64)eid * (euq_u64)N * q2_rb;
  euq_u64 e_q1_off = (euq_u64)eid * (euq_u64)N * q1_rb;
  euq_u64 e_sc_off = (euq_u64)eid * (euq_u64)N * (euq_u64)ng;

  const euq_u8*  p2_0 = q2_all + e_q2_off + (euq_u64)r0 * q2_rb;
  const euq_u8*  p1_0 = q1_all + e_q1_off + (euq_u64)r0 * q1_rb;
  const euq_u16* s0   = sc_all + e_sc_off + (euq_u64)r0 * (euq_u64)ng;
  const euq_u8*  p2_1 = has_r1 ? (p2_0 + q2_rb) : p2_0;
  const euq_u8*  p1_1 = has_r1 ? (p1_0 + q1_rb) : p1_0;
  const euq_u16* s1   = has_r1 ? (s0 + (euq_u64)ng) : s0;

  float a0 = 0.0f, a1 = 0.0f;
  #pragma unroll 1
  for (int b64 = sl; b64 < n_b64; b64 += 8) {
    const EuqDevBlockQ8_1* xb0 = xptr + b64 * 2;
    const EuqDevBlockQ8_1* xb1 = xb0 + 1;
    uint4 x0 = *(const uint4*)(xb0->qs), x1 = *(const uint4*)(xb0->qs + 16);
    uint4 x2 = *(const uint4*)(xb1->qs), x3 = *(const uint4*)(xb1->qs + 16);
    float d0 = xb0->d, d1 = xb1->d;
    int g = b64 >> g_shift;

    uint4 q2a = euq_dev_ld_cs_u4(p2_0 + (euq_u64)b64 * 16ull);
    uint2 q1a = euq_dev_ld_cs_u2(p1_0 + (euq_u64)b64 * 8ull);
    float sc0 = euq_dev_f16(__ldg(s0 + g));
    a0 = fmaf(sc0, euq_dev_q3h_dot64(q2a, q1a, x0, x1, x2, x3, d0, d1), a0);

    if (has_r1) {
      uint4 q2b = euq_dev_ld_cs_u4(p2_1 + (euq_u64)b64 * 16ull);
      uint2 q1b = euq_dev_ld_cs_u2(p1_1 + (euq_u64)b64 * 8ull);
      float sc1 = euq_dev_f16(__ldg(s1 + g));
      a1 = fmaf(sc1, euq_dev_q3h_dot64(q2b, q1b, x0, x1, x2, x3, d0, d1), a1);
    }
  }

  euq_u32 qmask = 0xffu << (tid & 24);
  a0 += __shfl_xor_sync(qmask, a0, 4);
  a0 += __shfl_xor_sync(qmask, a0, 2);
  a0 += __shfl_xor_sync(qmask, a0, 1);
  if (has_r1) {
    a1 += __shfl_xor_sync(qmask, a1, 4);
    a1 += __shfl_xor_sync(qmask, a1, 2);
    a1 += __shfl_xor_sync(qmask, a1, 1);
  }
  if (sl == 0) {
    const float inv = 1.0f / 127.0f;
    euq_u64 base = slot * (euq_u64)N;
    euq_rt_store_elem(y_out, base + (euq_u64)r0, a0 * inv, y_dtype);
    if (has_r1) euq_rt_store_elem(y_out, base + (euq_u64)r1, a1 * inv, y_dtype);
  }
}

// ---- Host C-ABI Entry Points ------------------------------------------------

extern "C" EUQ_RT_EXPORT int euq_rt_linear_forward(
    int fmt,
    const void* p0_dev, const void* p1_dev, const void* p2_dev,
    const float* inv_s_dev, const void* x_dev,
    void* x_q8_scratch, void* y_out_dev,
    int M, int N, int K_orig, int K_pad,
    int group_size, uint32_t rht_seed,
    int x_dtype, int y_dtype,
    void* cuda_stream_ptr) {
  if (M <= 0 || N <= 0 || K_orig <= 0 || K_pad <= 0 || (K_pad & 63) != 0) return -1;
  cudaStream_t stream = (cudaStream_t)cuda_stream_ptr;

  if (fmt == EUQ_FMT_Q8_SPLIT) {
    int n_b32 = K_pad >> 5;
    dim3 g1((unsigned)((n_b32 + 3) / 4), (unsigned)M);
    euq_rt_act_scaled_q8_kernel<<<g1, 128, 0, stream>>>(
        x_dev, inv_s_dev, (EuqDevBlockQ8_1*)x_q8_scratch, M, K_orig, K_pad, x_dtype);
    dim3 g2((unsigned)((N + 63) / 64), (unsigned)M);
    euq_rt_q8_gemv_out_kernel<<<g2, 256, 0, stream>>>(
        (const euq_i8*)p0_dev, (const euq_u16*)p1_dev,
        (const EuqDevBlockQ8_1*)x_q8_scratch, y_out_dev, M, N, K_pad, group_size, y_dtype);
  } else if (fmt == EUQ_FMT_NF4_PRMT) {
    int n_b64 = K_pad >> 6;
    dim3 g1((unsigned)((n_b64 + 3) / 4), (unsigned)M);
    euq_rt_fwht64_scaled_q8_kernel<<<g1, 128, 0, stream>>>(
        x_dev, inv_s_dev, (EuqDevBlockQ8_1*)x_q8_scratch, M, K_orig, K_pad, rht_seed, x_dtype);
    dim3 g2((unsigned)((N + 31) / 32), (unsigned)M);
    euq_rt_lm4_gemv_out_kernel<<<g2, 128, 0, stream>>>(
        (const euq_u8*)p0_dev, (const euq_u16*)p1_dev,
        (const EuqDevBlockQ8_1*)x_q8_scratch, y_out_dev, M, N, K_pad, group_size, y_dtype);
  } else if (fmt == EUQ_FMT_Q3H) {
    int n_b64 = K_pad >> 6;
    dim3 g1((unsigned)((n_b64 + 3) / 4), (unsigned)M);
    euq_rt_fwht64_scaled_q8_kernel<<<g1, 128, 0, stream>>>(
        x_dev, inv_s_dev, (EuqDevBlockQ8_1*)x_q8_scratch, M, K_orig, K_pad, rht_seed, x_dtype);
    dim3 g2((unsigned)((N + 31) / 32), (unsigned)M);
    euq_rt_q3h_gemv_out_kernel<<<g2, 128, 0, stream>>>(
        (const euq_u8*)p0_dev, (const euq_u16*)p1_dev, (const euq_u8*)p2_dev,
        (const EuqDevBlockQ8_1*)x_q8_scratch, y_out_dev, M, N, K_pad, group_size, y_dtype);
  } else {
    return -2;
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

extern "C" EUQ_RT_EXPORT int euq_rt_moe_q3h_topk_forward(
    const void* q2_all_dev, const void* sc_all_dev, const void* q1_all_dev,
    const float* inv_s_all_dev, const int32_t* expert_ids_dev,
    const void* x_dev, void* x_q8_scratch, void* y_out_dev,
    int M, int top_k, int N, int K_orig, int K_pad,
    int group_size, uint32_t rht_seed,
    int x_dtype, int y_dtype, int x_per_expert,
    void* cuda_stream_ptr) {
  if (M <= 0 || top_k <= 0 || N <= 0 || K_orig <= 0 || K_pad <= 0 || (K_pad & 63) != 0) return -1;
  cudaStream_t stream = (cudaStream_t)cuda_stream_ptr;
  int n_b64 = K_pad >> 6;
  dim3 g1((unsigned)((n_b64 + 3) / 4), (unsigned)M, (unsigned)top_k);
  euq_rt_moe_fwht64_q8_kernel<<<g1, 128, 0, stream>>>(
      x_dev, inv_s_all_dev, expert_ids_dev, (EuqDevBlockQ8_1*)x_q8_scratch,
      M, top_k, K_orig, K_pad, rht_seed, x_dtype, x_per_expert);
  dim3 g2((unsigned)((N + 31) / 32), (unsigned)M, (unsigned)top_k);
  euq_rt_moe_q3h_gemv_kernel<<<g2, 128, 0, stream>>>(
      (const euq_u8*)q2_all_dev, (const euq_u16*)sc_all_dev, (const euq_u8*)q1_all_dev,
      expert_ids_dev, (const EuqDevBlockQ8_1*)x_q8_scratch, y_out_dev,
      M, top_k, N, K_pad, group_size, y_dtype);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

// ---- Zero-Copy `.eukc v1` mmap Reader -> Direct Plane Copy to GPU -----------

typedef struct EuqRtCartridge {
  euq_file_t f;
} EuqRtCartridge;

extern "C" EUQ_RT_EXPORT EuqRtCartridge* euq_rt_open_eukc(const char* path, int verify_crc, char* err, size_t err_cap) {
  EuqRtCartridge* c = (EuqRtCartridge*)calloc(1u, sizeof *c);
  if (!c) return NULL;
  uint32_t flags = EUQ_OPEN_ALLOW_DEGRADED;
  if (verify_crc) flags |= EUQ_OPEN_VERIFY_DATA_CRC;
  if (euq_open(&c->f, path, flags, err, err_cap) != 0) {
    free(c);
    return NULL;
  }
  return c;
}

extern "C" EUQ_RT_EXPORT void euq_rt_close_eukc(EuqRtCartridge* c) {
  if (!c) return;
  euq_close(&c->f);
  free(c);
}

extern "C" EUQ_RT_EXPORT uint32_t euq_rt_num_tensors(const EuqRtCartridge* c) {
  return c ? c->f.hdr.n_tensors : 0u;
}

typedef struct EuqRtTensorInfo {
  char     name[64];
  uint64_t N;
  uint64_t K_pad;
  uint32_t fmt;
  uint32_t group_size;
  uint32_t hadamard_blk;
  uint32_t rht_seed;
  uint32_t n_planes;
  uint32_t plane_size[4];
} EuqRtTensorInfo;

extern "C" EUQ_RT_EXPORT int euq_rt_tensor_info_by_name(const EuqRtCartridge* c, const char* name, EuqRtTensorInfo* out) {
  if (!c || !name || !out) return -1;
  const euq_tensor_desc_t* d = euq_find_tensor(&c->f, name);
  if (!d) return -1;
  memset(out, 0, sizeof *out);
  snprintf(out->name, sizeof out->name, "%s", d->name);
  out->N = d->shape[0];
  out->K_pad = d->shape[1];
  out->fmt = d->fmt;
  out->group_size = d->group_size;
  out->hadamard_blk = d->hadamard_blk;
  out->rht_seed = d->rht_seed;
  uint32_t np = 0u;
  for (uint32_t p = 0u; p < 4u; p++) {
    out->plane_size[p] = d->plane_size[p];
    if (d->plane_size[p] > 0u) np = p + 1u;
  }
  out->n_planes = np;
  return 0;
}

extern "C" EUQ_RT_EXPORT int euq_rt_copy_planes_to_gpu(
    const EuqRtCartridge* c, const char* name,
    void* p0_dev, void* p1_dev, void* p2_dev) {
  if (!c || !name) return -1;
  const euq_tensor_desc_t* d = euq_find_tensor(&c->f, name);
  if (!d) return -1;
  void* dsts[3] = { p0_dev, p1_dev, p2_dev };
  for (uint32_t p = 0u; p < 3u; p++) {
    if (d->plane_size[p] == 0u) continue;
    if (!dsts[p]) return -2;
    const void* src = euq_tensor_plane(&c->f, d, p);
    if (!src) return -3;
    if (cudaMemcpy(dsts[p], src, (size_t)d->plane_size[p], cudaMemcpyHostToDevice) != cudaSuccess) {
      return -4;
    }
  }
  return 0;
}
