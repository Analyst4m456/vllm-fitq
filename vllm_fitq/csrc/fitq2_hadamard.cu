// SPDX-License-Identifier: Apache-2.0
// Stage 1 (sign_in + Sylvester FWHT + Block-128 dynamic A8 + S_tok)
// and Stage 4 (Sylvester FWHT + out_signs inverse output rotation).
//
// P1 optimizations:
// - Contiguous 4-elem/lane Kronecker FWHT-128 (H_128 = H_32 x H_4): 0-ULP bit-exact
//   with vectorized 64-bit/128-bit loads, 1-word sign loads, and 128B-coalesced u32 stores.
// - Fused single-kernel rot128 + a8_128 + S_tok for K <= 8192 or M >= sm_count / 2.
// - Multi-warp CTAs for large-M throughput on Stage 1 and Stage 4.
// - Zero FP64 `double` in hot paths: exact FMA TwoProd + Neumaier compensated FP32 S_tok
//   (portable across sm_80/86/89/90/120 with no 1:64 FP64 cliff).
#include "fitq2_ops.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace vllm_fitq {
namespace {

int get_cached_sm_count(int device_idx) {
  static int cache[64] = {0};
  if (device_idx >= 0 && device_idx < 64 && cache[device_idx] > 0) {
    return cache[device_idx];
  }
  int sm_count = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  if (device_idx >= 0 && device_idx < 64) {
    cache[device_idx] = sm_count;
  }
  return sm_count;
}

__device__ __forceinline__ float load_as_fp32(const float* p, int64_t idx) {
  return p[idx];
}
__device__ __forceinline__ float load_as_fp32(const __half* p, int64_t idx) {
  return __half2float(p[idx]);
}
__device__ __forceinline__ float load_as_fp32(const __nv_bfloat16* p, int64_t idx) {
  return __bfloat162float(p[idx]);
}

__device__ __forceinline__ void store_from_fp32(float* p, int64_t idx, float v) {
  p[idx] = v;
}
__device__ __forceinline__ void store_from_fp32(__half* p, int64_t idx, float v) {
  p[idx] = __float2half_rn(v);
}
__device__ __forceinline__ void store_from_fp32(__nv_bfloat16* p, int64_t idx, float v) {
  p[idx] = __float2bfloat16_rn(v);
}

// Vectorized 4-element contiguous loads into 4 FP32 registers.
__device__ __forceinline__ void load4_as_fp32(
    const float* __restrict__ base, float& v0, float& v1, float& v2, float& v3, bool aligned) {
  if (aligned) {
    float4 f = *reinterpret_cast<const float4*>(base);
    v0 = f.x; v1 = f.y; v2 = f.z; v3 = f.w;
  } else {
    v0 = base[0]; v1 = base[1]; v2 = base[2]; v3 = base[3];
  }
}

__device__ __forceinline__ void load4_as_fp32(
    const __nv_bfloat16* __restrict__ base, float& v0, float& v1, float& v2, float& v3, bool aligned) {
  if (aligned) {
    uint2 u = *reinterpret_cast<const uint2*>(base);
    __nv_bfloat162 b01 = *reinterpret_cast<const __nv_bfloat162*>(&u.x);
    __nv_bfloat162 b23 = *reinterpret_cast<const __nv_bfloat162*>(&u.y);
    float2 f01 = __bfloat1622float2(b01);
    float2 f23 = __bfloat1622float2(b23);
    v0 = f01.x; v1 = f01.y; v2 = f23.x; v3 = f23.y;
  } else {
    v0 = __bfloat162float(base[0]);
    v1 = __bfloat162float(base[1]);
    v2 = __bfloat162float(base[2]);
    v3 = __bfloat162float(base[3]);
  }
}

__device__ __forceinline__ void load4_as_fp32(
    const __half* __restrict__ base, float& v0, float& v1, float& v2, float& v3, bool aligned) {
  if (aligned) {
    uint2 u = *reinterpret_cast<const uint2*>(base);
    __half2 h01 = *reinterpret_cast<const __half2*>(&u.x);
    __half2 h23 = *reinterpret_cast<const __half2*>(&u.y);
    float2 f01 = __half22float2(h01);
    float2 f23 = __half22float2(h23);
    v0 = f01.x; v1 = f01.y; v2 = f23.x; v3 = f23.y;
  } else {
    v0 = __half2float(base[0]);
    v1 = __half2float(base[1]);
    v2 = __half2float(base[2]);
    v3 = __half2float(base[3]);
  }
}

// Vectorized 4-element contiguous stores from 4 FP32 registers.
__device__ __forceinline__ void store4_from_fp32(
    float* __restrict__ base, float v0, float v1, float v2, float v3, bool aligned) {
  if (aligned) {
    *reinterpret_cast<float4*>(base) = make_float4(v0, v1, v2, v3);
  } else {
    base[0] = v0; base[1] = v1; base[2] = v2; base[3] = v3;
  }
}

__device__ __forceinline__ void store4_from_fp32(
    __nv_bfloat16* __restrict__ base, float v0, float v1, float v2, float v3, bool aligned) {
  if (aligned) {
    __nv_bfloat162 b01 = __floats2bfloat162_rn(v0, v1);
    __nv_bfloat162 b23 = __floats2bfloat162_rn(v2, v3);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&b01);
    u.y = *reinterpret_cast<const uint32_t*>(&b23);
    *reinterpret_cast<uint2*>(base) = u;
  } else {
    base[0] = __float2bfloat16_rn(v0);
    base[1] = __float2bfloat16_rn(v1);
    base[2] = __float2bfloat16_rn(v2);
    base[3] = __float2bfloat16_rn(v3);
  }
}

__device__ __forceinline__ void store4_from_fp32(
    __half* __restrict__ base, float v0, float v1, float v2, float v3, bool aligned) {
  if (aligned) {
    __half2 h01 = __floats2half2_rn(v0, v1);
    __half2 h23 = __floats2half2_rn(v2, v3);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&h01);
    u.y = *reinterpret_cast<const uint32_t*>(&h23);
    *reinterpret_cast<uint2*>(base) = u;
  } else {
    base[0] = __float2half_rn(v0);
    base[1] = __float2half_rn(v1);
    base[2] = __float2half_rn(v2);
    base[3] = __float2half_rn(v3);
  }
}

template <typename T>
__device__ __forceinline__ bool is_vec4_aligned(const T* ptr) {
  constexpr uintptr_t kMask = (sizeof(T) == 4) ? 15u : 7u;
  return (reinterpret_cast<uintptr_t>(ptr) & kMask) == 0u;
}

__device__ __forceinline__ float apply_sign_bit(float v, const uint32_t* signs, int idx) {
  uint32_t bit = (signs[idx >> 5] >> (idx & 31)) & 1u;
  return bit ? -v : v;
}

__device__ __forceinline__ void apply_sign4_block128(
    const uint32_t* __restrict__ row_signs, int b, int lane,
    float& v0, float& v1, float& v2, float& v3) {
  uint32_t sw = row_signs[(b << 2) + (lane >> 3)];
  uint32_t s4 = sw >> ((lane & 7) << 2);
  v0 = (s4 & 1u) ? -v0 : v0;
  v1 = (s4 & 2u) ? -v1 : v1;
  v2 = (s4 & 4u) ? -v2 : v2;
  v3 = (s4 & 8u) ? -v3 : v3;
}

// Warp-level 32-element Sylvester FWHT in FP32.
__device__ __forceinline__ void fwht32_warp(float& v, int lane) {
#pragma unroll
  for (int h = 1; h < 32; h <<= 1) {
    float other = __shfl_xor_sync(0xFFFFFFFFu, v, h);
    v = (lane & h) ? (other - v) : (v + other);
  }
}

// Bit-exact contiguous 4-elem/lane Kronecker Sylvester FWHT-128 (H_128 = H_32 x H_4).
// Lane `lane` holds elements (4*lane + 0..3). Evaluates stages h=1,2,4,8,16,32,64 in exact order.
__device__ __forceinline__ void fwht128_contig4_warp(
    float& v0, float& v1, float& v2, float& v3, int lane, float inv_sqrt_128) {
  float a0 = v0 + v1;
  float a1 = v0 - v1;
  float a2 = v2 + v3;
  float a3 = v2 - v3;
  v0 = a0 + a2;
  v1 = a1 + a3;
  v2 = a0 - a2;
  v3 = a1 - a3;

  fwht32_warp(v0, lane);
  fwht32_warp(v1, lane);
  fwht32_warp(v2, lane);
  fwht32_warp(v3, lane);

  v0 *= inv_sqrt_128;
  v1 *= inv_sqrt_128;
  v2 *= inv_sqrt_128;
  v3 *= inv_sqrt_128;
}

// Zero-FP64 Neumaier compensated FP32 summation with exact FMA TwoProd for sc * int32_t(bsum).
struct NeumaierSum {
  float sum = 0.0f;
  float comp = 0.0f;

  __device__ __forceinline__ void add(float x) {
    float t = __fadd_rn(sum, x);
    if (fabsf(sum) >= fabsf(x)) {
      comp = __fadd_rn(comp, __fadd_rn(__fsub_rn(sum, t), x));
    } else {
      comp = __fadd_rn(comp, __fadd_rn(__fsub_rn(x, t), sum));
    }
    sum = t;
  }

  __device__ __forceinline__ void add_exact_prod(float sc, int32_t bsum) {
    float bf = static_cast<float>(bsum);
    float hi = __fmul_rn(sc, bf);
    float lo = __fmaf_rn(sc, bf, -hi);
    add(hi);
    comp = __fadd_rn(comp, lo);
  }

  __device__ __forceinline__ void merge(float other_sum, float other_comp) {
    add(other_sum);
    comp = __fadd_rn(comp, other_comp);
  }

  __device__ __forceinline__ float value() const {
    return __fadd_rn(sum, comp);
  }
};

// Shared block-128 rotate + quantize body for one 128-element block `b` by one warp.
// Returns (sc, bsum) valid on lane 0.
template <typename InT>
__device__ __forceinline__ void rot128_a8_block_warp(
    const InT* __restrict__ x_row,
    const uint32_t* __restrict__ row_signs,
    int8_t* __restrict__ a_row,
    float* __restrict__ scale_row,
    int32_t* __restrict__ bsum_row,
    int b,
    int lane,
    float inv_sqrt_128,
    bool x_aligned,
    float& out_sc,
    int32_t& out_bsum) {
  int k_base = b << 7;
  float v0, v1, v2, v3;
  load4_as_fp32(x_row + k_base + (lane << 2), v0, v1, v2, v3, x_aligned);

  if (row_signs != nullptr) {
    apply_sign4_block128(row_signs, b, lane, v0, v1, v2, v3);
  }

  fwht128_contig4_warp(v0, v1, v2, v3, lane, inv_sqrt_128);

  float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, offset));
  }
  amax = fmaxf(amax, 1e-8f);

  float s_inv = __fdiv_rn(127.0f, amax);

  auto quant_one = [s_inv](float v) -> int {
    int q = __float2int_rn(v * s_inv);
    if (q < -127) q = -127;
    if (q > 127) q = 127;
    return q;
  };

  int q0 = quant_one(v0);
  int q1 = quant_one(v1);
  int q2 = quant_one(v2);
  int q3 = quant_one(v3);

  uint32_t packed =
      (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))) |
      (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
      (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
      (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
  reinterpret_cast<uint32_t*>(a_row + k_base)[lane] = packed;

  int bsum = q0 + q1 + q2 + q3;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    bsum += __shfl_xor_sync(0xFFFFFFFFu, bsum, offset);
  }

  if (lane == 0) {
    float sc = __fdiv_rn(amax, 127.0f);
    scale_row[b] = sc;
    bsum_row[b] = bsum;
    out_sc = sc;
    out_bsum = bsum;
  }
}

// General Sylvester FWHT pass (arbitrary power-of-2 rot_block >= 16, up to 4096) in FP32.
// Grid: (M, K / rot_block) so M uses grid.x (up to 2^31 - 1).
template <typename InT>
__global__ void fwht_sign_in_general_kernel(
    const InT* __restrict__ x,
    const uint32_t* __restrict__ sign_in,
    const int32_t* __restrict__ expert_per_row,
    int64_t signs_stride_u32,
    int num_experts,
    float* __restrict__ x_rot,
    int64_t K,
    int rot_block,
    float inv_sqrt_b) {
  extern __shared__ float smem[];
  int m = blockIdx.x;
  int b = blockIdx.y;
  int k_base = b * rot_block;
  int64_t row_off = static_cast<int64_t>(m) * K + k_base;

  const uint32_t* row_signs = sign_in;
  if (expert_per_row != nullptr) {
    int e = expert_per_row[m];
    if (e < 0 || e >= num_experts) {
      for (int i = threadIdx.x; i < rot_block; i += blockDim.x) {
        x_rot[row_off + i] = 0.0f;
      }
      return;
    }
    row_signs = (sign_in != nullptr)
                    ? (sign_in + static_cast<int64_t>(e) * signs_stride_u32)
                    : nullptr;
  }

  for (int i = threadIdx.x; i < rot_block; i += blockDim.x) {
    float v = load_as_fp32(x, row_off + i);
    if (row_signs != nullptr) {
      v = apply_sign_bit(v, row_signs, k_base + i);
    }
    smem[i] = v;
  }
  __syncthreads();

  int shift = 0;
  for (int h = 1; h < rot_block; h <<= 1, ++shift) {
    int half = rot_block >> 1;
    for (int idx = threadIdx.x; idx < half; idx += blockDim.x) {
      int block_id = idx >> shift;
      int offset = idx & (h - 1);
      int i0 = (block_id << (shift + 1)) + offset;
      int i1 = i0 + h;
      float a = smem[i0];
      float c = smem[i1];
      smem[i0] = a + c;
      smem[i1] = a - c;
    }
    __syncthreads();
  }

  for (int i = threadIdx.x; i < rot_block; i += blockDim.x) {
    x_rot[row_off + i] = smem[i] * inv_sqrt_b;
  }
}

// Fast multi-warp vectorized Stage 4 inverse output rotation for rot_out == 128.
// Grid: (M, ceil(num_blocks / num_warps)) so M uses grid.x (up to 2^31 - 1).
// Block: (num_warps * 32), each warp owns one 128-element block.
template <typename OutT>
__global__ void inv_rot128_multiwarp_kernel(
    const float* __restrict__ y_rot,
    const uint32_t* __restrict__ out_signs,
    const int32_t* __restrict__ expert_per_row,
    int64_t signs_stride_u32,
    int num_experts,
    OutT* __restrict__ y_out,
    int64_t N,
    int num_blocks,
    float inv_sqrt_128) {
  int m = blockIdx.x;
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int num_warps = blockDim.x >> 5;
  int b = static_cast<int>(blockIdx.y) * num_warps + warp_id;
  if (b >= num_blocks) return;

  int64_t base_off = static_cast<int64_t>(m) * N + (static_cast<int64_t>(b) << 7) + (lane << 2);
  bool out_aligned = is_vec4_aligned(y_out);

  const uint32_t* row_signs = out_signs;
  if (expert_per_row != nullptr) {
    int e = expert_per_row[m];
    if (e < 0 || e >= num_experts) {
      store4_from_fp32(y_out + base_off, 0.0f, 0.0f, 0.0f, 0.0f, out_aligned);
      return;
    }
    row_signs = (out_signs != nullptr)
                    ? (out_signs + static_cast<int64_t>(e) * signs_stride_u32)
                    : nullptr;
  }

  float v0, v1, v2, v3;
  bool in_aligned = is_vec4_aligned(y_rot);
  load4_as_fp32(y_rot + base_off, v0, v1, v2, v3, in_aligned);

  fwht128_contig4_warp(v0, v1, v2, v3, lane, inv_sqrt_128);

  if (row_signs != nullptr) {
    apply_sign4_block128(row_signs, b, lane, v0, v1, v2, v3);
  }

  store4_from_fp32(y_out + base_off, v0, v1, v2, v3, out_aligned);
}

// General Stage 4 inverse output rotation for arbitrary power-of-2 rot_out >= 16.
// Grid: (M, N / rot_block) so M uses grid.x (up to 2^31 - 1).
template <typename OutT>
__global__ void inv_rot_general_kernel(
    const float* __restrict__ y_rot,
    const uint32_t* __restrict__ out_signs,
    const int32_t* __restrict__ expert_per_row,
    int64_t signs_stride_u32,
    int num_experts,
    OutT* __restrict__ y_out,
    int64_t N,
    int rot_block,
    float inv_sqrt_b) {
  extern __shared__ float smem[];
  int m = blockIdx.x;
  int b = blockIdx.y;
  int n_base = b * rot_block;
  int64_t row_off = static_cast<int64_t>(m) * N + n_base;

  const uint32_t* row_signs = out_signs;
  if (expert_per_row != nullptr) {
    int e = expert_per_row[m];
    if (e < 0 || e >= num_experts) {
      for (int i = threadIdx.x; i < rot_block; i += blockDim.x) {
        store_from_fp32(y_out, row_off + i, 0.0f);
      }
      return;
    }
    row_signs = (out_signs != nullptr)
                    ? (out_signs + static_cast<int64_t>(e) * signs_stride_u32)
                    : nullptr;
  }

  for (int i = threadIdx.x; i < rot_block; i += blockDim.x) {
    smem[i] = y_rot[row_off + i];
  }
  __syncthreads();

  int shift = 0;
  for (int h = 1; h < rot_block; h <<= 1, ++shift) {
    int half = rot_block >> 1;
    for (int idx = threadIdx.x; idx < half; idx += blockDim.x) {
      int block_id = idx >> shift;
      int offset = idx & (h - 1);
      int i0 = (block_id << (shift + 1)) + offset;
      int i1 = i0 + h;
      float a = smem[i0];
      float c = smem[i1];
      smem[i0] = a + c;
      smem[i1] = a - c;
    }
    __syncthreads();
  }

  for (int i = threadIdx.x; i < rot_block; i += blockDim.x) {
    float v = smem[i] * inv_sqrt_b;
    if (row_signs != nullptr) {
      v = apply_sign_bit(v, row_signs, n_base + i);
    }
    store_from_fp32(y_out, row_off + i, v);
  }
}

// Deterministic zero-FP64 compensated FP32 reduction for S_tok from scale [M, nb] and block_sum [M, nb].
__global__ void compute_s_tok_kernel(
    const float* __restrict__ scale,
    const int32_t* __restrict__ block_sum,
    float* __restrict__ s_tok,
    int num_blocks_k) {
  int m = blockIdx.x;
  int tid = threadIdx.x;
  int lane = tid & 31;
  int warp_id = tid >> 5;
  int num_warps = blockDim.x >> 5;

  const float* sc_row = scale + static_cast<int64_t>(m) * num_blocks_k;
  const int32_t* bs_row = block_sum + static_cast<int64_t>(m) * num_blocks_k;

  NeumaierSum acc;
  for (int b = tid; b < num_blocks_k; b += blockDim.x) {
    acc.add_exact_prod(sc_row[b], bs_row[b]);
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    float os = __shfl_down_sync(0xFFFFFFFFu, acc.sum, off);
    float oc = __shfl_down_sync(0xFFFFFFFFu, acc.comp, off);
    acc.merge(os, oc);
  }

  __shared__ float smem_s[8];
  __shared__ float smem_c[8];
  if (lane == 0) {
    smem_s[warp_id] = acc.sum;
    smem_c[warp_id] = acc.comp;
  }
  __syncthreads();

  if (tid == 0) {
    NeumaierSum total;
    for (int w = 0; w < num_warps; ++w) {
      total.merge(smem_s[w], smem_c[w]);
    }
    s_tok[m] = total.value();
  }
}

// Fused single-kernel Stage 1 (rot128 + a8_128 + deterministic S_tok) per token row `m = blockIdx.x`.
// Eliminates the second kernel launch and global readback of scale/block_sum.
// Grid: (M), Block: (num_warps * 32) where num_warps in {1, 2, 4, 8, 16}.
template <typename InT>
__global__ void rot128_a8_128_fused_stok_kernel(
    const InT* __restrict__ x,
    const uint32_t* __restrict__ sign_in,
    const int32_t* __restrict__ expert_per_row,
    int64_t signs_stride_u32,
    int num_experts,
    int8_t* __restrict__ a_i8,
    float* __restrict__ scale_out,
    int32_t* __restrict__ block_sum_out,
    float* __restrict__ s_tok_out,
    int64_t K,
    int num_blocks_k,
    float inv_sqrt_128) {
  int m = blockIdx.x;
  int tid = threadIdx.x;
  int warp_id = tid >> 5;
  int lane = tid & 31;
  int num_warps = blockDim.x >> 5;

  int8_t* a_row = a_i8 + static_cast<int64_t>(m) * K;
  float* sc_row = scale_out + static_cast<int64_t>(m) * num_blocks_k;
  int32_t* bs_row = block_sum_out + static_cast<int64_t>(m) * num_blocks_k;

  const uint32_t* row_signs = sign_in;
  if (expert_per_row != nullptr) {
    int e = expert_per_row[m];
    if (e < 0 || e >= num_experts) {
      for (int b = warp_id; b < num_blocks_k; b += num_warps) {
        reinterpret_cast<uint32_t*>(a_row + (static_cast<int64_t>(b) << 7))[lane] = 0u;
        if (lane == 0) {
          sc_row[b] = 0.0f;
          bs_row[b] = 0;
        }
      }
      if (tid == 0) {
        s_tok_out[m] = 0.0f;
      }
      return;
    }
    row_signs = (sign_in != nullptr)
                    ? (sign_in + static_cast<int64_t>(e) * signs_stride_u32)
                    : nullptr;
  }

  const InT* x_row = x + static_cast<int64_t>(m) * K;
  bool x_aligned = is_vec4_aligned(x);

  NeumaierSum warp_acc;
  for (int b = warp_id; b < num_blocks_k; b += num_warps) {
    float sc = 0.0f;
    int32_t bsum = 0;
    rot128_a8_block_warp(
        x_row, row_signs, a_row, sc_row, bs_row,
        b, lane, inv_sqrt_128, x_aligned, sc, bsum);
    if (lane == 0) {
      warp_acc.add_exact_prod(sc, bsum);
    }
  }

  // Parallel warp-0 Neumaier tree reduction (zero serial 16-iter loop on thread 0!).
  __shared__ float smem_s[32];
  __shared__ float smem_c[32];
  if (lane == 0) {
    smem_s[warp_id] = warp_acc.sum;
    smem_c[warp_id] = warp_acc.comp;
  }
  __syncthreads();

  if (warp_id == 0) {
    NeumaierSum total;
    if (lane < num_warps) {
      total.sum = smem_s[lane];
      total.comp = smem_c[lane];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float os = __shfl_down_sync(0xFFFFFFFFu, total.sum, off);
      float oc = __shfl_down_sync(0xFFFFFFFFu, total.comp, off);
      total.merge(os, oc);
    }
    if (lane == 0) {
      s_tok_out[m] = total.value();
    }
  }
}

// Multi-warp Stage 1 (rot128 + a8_128) for tiny M with very wide K (> 8192) where
// spreading blocks across SMs beats fusing S_tok into 1 CTA/row.
// Grid: (M, ceil(num_blocks_k / num_warps)), Block: (num_warps * 32).
template <typename InT>
__global__ void rot128_a8_128_multiwarp_kernel(
    const InT* __restrict__ x,
    const uint32_t* __restrict__ sign_in,
    const int32_t* __restrict__ expert_per_row,
    int64_t signs_stride_u32,
    int num_experts,
    int8_t* __restrict__ a_i8,
    float* __restrict__ scale_out,
    int32_t* __restrict__ block_sum_out,
    int64_t K,
    int num_blocks_k,
    float inv_sqrt_128) {
  int m = blockIdx.x;
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int num_warps = blockDim.x >> 5;
  int b = static_cast<int>(blockIdx.y) * num_warps + warp_id;
  if (b >= num_blocks_k) return;

  int8_t* a_row = a_i8 + static_cast<int64_t>(m) * K;
  float* sc_row = scale_out + static_cast<int64_t>(m) * num_blocks_k;
  int32_t* bs_row = block_sum_out + static_cast<int64_t>(m) * num_blocks_k;

  const uint32_t* row_signs = sign_in;
  if (expert_per_row != nullptr) {
    int e = expert_per_row[m];
    if (e < 0 || e >= num_experts) {
      reinterpret_cast<uint32_t*>(a_row + (static_cast<int64_t>(b) << 7))[lane] = 0u;
      if (lane == 0) {
        sc_row[b] = 0.0f;
        bs_row[b] = 0;
      }
      return;
    }
    row_signs = (sign_in != nullptr)
                    ? (sign_in + static_cast<int64_t>(e) * signs_stride_u32)
                    : nullptr;
  }

  const InT* x_row = x + static_cast<int64_t>(m) * K;
  bool x_aligned = is_vec4_aligned(x);
  float sc = 0.0f;
  int32_t bsum = 0;
  rot128_a8_block_warp(
      x_row, row_signs, a_row, sc_row, bs_row,
      b, lane, inv_sqrt_128, x_aligned, sc, bsum);
}

// Grid: (M, num_blocks_k) so M uses grid.x (up to 2^31 - 1).
__global__ void a8_quant_general_noatomic_kernel(
    const float* __restrict__ x_rot,
    const int32_t* __restrict__ expert_per_row,
    int num_experts,
    int8_t* __restrict__ a_i8,
    float* __restrict__ scale_out,
    int32_t* __restrict__ block_sum_out,
    int64_t K,
    int a8_block,
    int num_blocks_k) {
  __shared__ float s_max[256];
  __shared__ int32_t s_sum[256];

  int m = blockIdx.x;
  int b = blockIdx.y;
  int tid = threadIdx.x;
  int64_t base = static_cast<int64_t>(m) * K + static_cast<int64_t>(b) * a8_block;

  if (expert_per_row != nullptr) {
    int e = expert_per_row[m];
    if (e < 0 || e >= num_experts) {
      for (int i = tid; i < a8_block; i += blockDim.x) {
        a_i8[base + i] = 0;
      }
      if (tid == 0) {
        int64_t b_idx = static_cast<int64_t>(m) * num_blocks_k + b;
        scale_out[b_idx] = 0.0f;
        block_sum_out[b_idx] = 0;
      }
      return;
    }
  }

  float local_max = 0.0f;
  for (int i = tid; i < a8_block; i += blockDim.x) {
    local_max = fmaxf(local_max, fabsf(x_rot[base + i]));
  }
  s_max[tid] = local_max;
  __syncthreads();

  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (tid < s) s_max[tid] = fmaxf(s_max[tid], s_max[tid + s]);
    __syncthreads();
  }

  float amax = fmaxf(s_max[0], 1e-8f);
  float s_inv = __fdiv_rn(127.0f, amax);
  float sc = __fdiv_rn(amax, 127.0f);

  int32_t local_sum = 0;
  for (int i = tid; i < a8_block; i += blockDim.x) {
    int q = __float2int_rn(x_rot[base + i] * s_inv);
    if (q < -127) q = -127;
    if (q > 127) q = 127;
    a_i8[base + i] = static_cast<int8_t>(q);
    local_sum += q;
  }
  s_sum[tid] = local_sum;
  __syncthreads();

  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (tid < s) s_sum[tid] += s_sum[tid + s];
    __syncthreads();
  }

  if (tid == 0) {
    int64_t b_idx = static_cast<int64_t>(m) * num_blocks_k + b;
    scale_out[b_idx] = sc;
    block_sum_out[b_idx] = s_sum[0];
  }
}

void launch_inv_rot_impl(
    const torch::Tensor& y_rot,
    const uint32_t* sign_ptr,
    const int32_t* expert_ptr,
    int64_t signs_stride_u32,
    int num_experts,
    torch::Tensor& y_out,
    int64_t rot_out,
    cudaStream_t stream) {
  int64_t M = y_rot.size(0);
  int64_t N = y_rot.size(1);
  if (M == 0) return;

  float inv_sqrt_b = static_cast<float>(1.0 / std::sqrt(static_cast<double>(rot_out)));
  int num_blocks = static_cast<int>(N / rot_out);

  auto launch_typed = [&](auto* out_ptr) {
    using OutT = std::remove_pointer_t<decltype(out_ptr)>;
    if (rot_out == 128) {
      int num_warps = (num_blocks >= 4) ? 4 : ((num_blocks >= 2) ? 2 : 1);
      int grid_y = (num_blocks + num_warps - 1) / num_warps;
      dim3 grid(static_cast<unsigned int>(M), static_cast<unsigned int>(grid_y));
      inv_rot128_multiwarp_kernel<OutT><<<grid, num_warps * 32, 0, stream>>>(
          y_rot.data_ptr<float>(),
          sign_ptr,
          expert_ptr,
          signs_stride_u32,
          num_experts,
          out_ptr,
          N,
          num_blocks,
          inv_sqrt_b);
    } else {
      dim3 grid(static_cast<unsigned int>(M), static_cast<unsigned int>(num_blocks));
      int threads = static_cast<int>(std::min<int64_t>(rot_out, 512));
      size_t smem = static_cast<size_t>(rot_out) * sizeof(float);
      inv_rot_general_kernel<OutT><<<grid, threads, smem, stream>>>(
          y_rot.data_ptr<float>(),
          sign_ptr,
          expert_ptr,
          signs_stride_u32,
          num_experts,
          out_ptr,
          N,
          static_cast<int>(rot_out),
          inv_sqrt_b);
    }
  };

  if (y_out.scalar_type() == torch::kFloat32) {
    launch_typed(y_out.data_ptr<float>());
  } else if (y_out.scalar_type() == torch::kBFloat16) {
    launch_typed(reinterpret_cast<__nv_bfloat16*>(y_out.data_ptr<at::BFloat16>()));
  } else if (y_out.scalar_type() == torch::kFloat16) {
    launch_typed(reinterpret_cast<__half*>(y_out.data_ptr<at::Half>()));
  } else {
    TORCH_CHECK(false, "inv_rot_out: unsupported out_dtype ", y_out.scalar_type());
  }
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
rot_a8_quant_impl(
    const torch::Tensor& x_contig,
    const uint32_t* sign_ptr,
    const int32_t* expert_ptr,
    int64_t signs_stride_u32,
    int num_experts,
    int64_t rot_in,
    int64_t a8_block_size) {
  int64_t M = x_contig.size(0);
  int64_t K = x_contig.size(1);

  TORCH_CHECK(rot_in >= 1 && (rot_in & (rot_in - 1)) == 0 && (K % rot_in) == 0,
              "rot_a8_quant: invalid rot_in=", rot_in, " for K=", K);
  int64_t eff_a8 = (a8_block_size <= 0) ? K : a8_block_size;
  TORCH_CHECK((K % eff_a8) == 0, "rot_a8_quant: K=", K, " not divisible by a8_block=", eff_a8);

  int64_t num_blocks_k = K / eff_a8;
  auto opts = x_contig.options();
  auto a_i8 = torch::empty({M, K}, opts.dtype(torch::kInt8));
  auto scale = torch::empty({M, num_blocks_k}, opts.dtype(torch::kFloat32));
  auto block_sum = torch::empty({M, num_blocks_k}, opts.dtype(torch::kInt32));
  auto s_tok = torch::empty({M}, opts.dtype(torch::kFloat32));

  if (M == 0) {
    return {a_i8, scale, s_tok, block_sum};
  }

  c10::cuda::CUDAGuard device_guard(x_contig.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  int sm_count = get_cached_sm_count(x_contig.device().index());

  bool s_tok_done = false;
  if (rot_in == 128 && eff_a8 == 128) {
    float inv_sqrt_128 = static_cast<float>(1.0 / std::sqrt(128.0));
    bool use_fused = (M >= sm_count / 2) || (num_blocks_k <= 64);

    if (use_fused) {
      int max_warps = (M <= 4) ? 32 : ((M < sm_count / 2) ? 16 : 8);
      int num_warps = 1;
      while ((num_warps << 1) <= num_blocks_k && num_warps < max_warps) {
        num_warps <<= 1;
      }
      dim3 grid(static_cast<unsigned int>(M));
      dim3 block(static_cast<unsigned int>(num_warps * 32));

      auto launch_fused = [&](auto* x_ptr) {
        using InT = std::remove_const_t<std::remove_pointer_t<decltype(x_ptr)>>;
        rot128_a8_128_fused_stok_kernel<InT><<<grid, block, 0, stream>>>(
            x_ptr, sign_ptr, expert_ptr, signs_stride_u32, num_experts,
            a_i8.data_ptr<int8_t>(), scale.data_ptr<float>(), block_sum.data_ptr<int32_t>(),
            s_tok.data_ptr<float>(), K, static_cast<int>(num_blocks_k), inv_sqrt_128);
      };

      if (x_contig.scalar_type() == torch::kFloat32) {
        launch_fused(x_contig.data_ptr<float>());
      } else if (x_contig.scalar_type() == torch::kBFloat16) {
        launch_fused(reinterpret_cast<const __nv_bfloat16*>(x_contig.data_ptr<at::BFloat16>()));
      } else if (x_contig.scalar_type() == torch::kFloat16) {
        launch_fused(reinterpret_cast<const __half*>(x_contig.data_ptr<at::Half>()));
      } else {
        TORCH_CHECK(false, "rot_a8_quant: unsupported x dtype ", x_contig.scalar_type());
      }
      s_tok_done = true;
    } else {
      constexpr int kWarps = 4;
      int grid_y = static_cast<int>((num_blocks_k + kWarps - 1) / kWarps);
      dim3 grid(static_cast<unsigned int>(M), static_cast<unsigned int>(grid_y));
      dim3 block(kWarps * 32);

      auto launch_mw = [&](auto* x_ptr) {
        using InT = std::remove_const_t<std::remove_pointer_t<decltype(x_ptr)>>;
        rot128_a8_128_multiwarp_kernel<InT><<<grid, block, 0, stream>>>(
            x_ptr, sign_ptr, expert_ptr, signs_stride_u32, num_experts,
            a_i8.data_ptr<int8_t>(), scale.data_ptr<float>(), block_sum.data_ptr<int32_t>(),
            K, static_cast<int>(num_blocks_k), inv_sqrt_128);
      };

      if (x_contig.scalar_type() == torch::kFloat32) {
        launch_mw(x_contig.data_ptr<float>());
      } else if (x_contig.scalar_type() == torch::kBFloat16) {
        launch_mw(reinterpret_cast<const __nv_bfloat16*>(x_contig.data_ptr<at::BFloat16>()));
      } else if (x_contig.scalar_type() == torch::kFloat16) {
        launch_mw(reinterpret_cast<const __half*>(x_contig.data_ptr<at::Half>()));
      } else {
        TORCH_CHECK(false, "rot_a8_quant: unsupported x dtype ", x_contig.scalar_type());
      }
    }
  } else {
    torch::Tensor x_rot;
    if (rot_in == 1) {
      x_rot = (x_contig.scalar_type() == torch::kFloat32)
                  ? x_contig
                  : x_contig.to(torch::kFloat32);
    } else {
      x_rot = torch::empty({M, K}, opts.dtype(torch::kFloat32));
      float inv_sqrt_b = static_cast<float>(1.0 / std::sqrt(static_cast<double>(rot_in)));
      dim3 grid(static_cast<unsigned int>(M), static_cast<unsigned int>(K / rot_in));
      int threads = static_cast<int>(std::min<int64_t>(rot_in, 512));
      size_t smem = static_cast<size_t>(rot_in) * sizeof(float);
      if (x_contig.scalar_type() == torch::kFloat32) {
        fwht_sign_in_general_kernel<float><<<grid, threads, smem, stream>>>(
            x_contig.data_ptr<float>(), sign_ptr, expert_ptr, signs_stride_u32, num_experts,
            x_rot.data_ptr<float>(), K, static_cast<int>(rot_in), inv_sqrt_b);
      } else if (x_contig.scalar_type() == torch::kBFloat16) {
        fwht_sign_in_general_kernel<__nv_bfloat16><<<grid, threads, smem, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_contig.data_ptr<at::BFloat16>()),
            sign_ptr, expert_ptr, signs_stride_u32, num_experts,
            x_rot.data_ptr<float>(), K, static_cast<int>(rot_in), inv_sqrt_b);
      } else if (x_contig.scalar_type() == torch::kFloat16) {
        fwht_sign_in_general_kernel<__half><<<grid, threads, smem, stream>>>(
            reinterpret_cast<const __half*>(x_contig.data_ptr<at::Half>()),
            sign_ptr, expert_ptr, signs_stride_u32, num_experts,
            x_rot.data_ptr<float>(), K, static_cast<int>(rot_in), inv_sqrt_b);
      } else {
        TORCH_CHECK(false, "rot_a8_quant: unsupported x dtype ", x_contig.scalar_type());
      }
    }

    dim3 qgrid(static_cast<unsigned int>(M), static_cast<unsigned int>(num_blocks_k));
    int qthreads = static_cast<int>(std::min<int64_t>(eff_a8, 256));
    int p2 = 1;
    while ((p2 << 1) <= qthreads) p2 <<= 1;
    a8_quant_general_noatomic_kernel<<<qgrid, p2, 0, stream>>>(
        x_rot.data_ptr<float>(),
        expert_ptr,
        num_experts,
        a_i8.data_ptr<int8_t>(),
        scale.data_ptr<float>(),
        block_sum.data_ptr<int32_t>(),
        K,
        static_cast<int>(eff_a8),
        static_cast<int>(num_blocks_k));
  }

  if (!s_tok_done) {
    int rthreads = 32;
    while (rthreads < num_blocks_k && rthreads < 256) rthreads <<= 1;
    compute_s_tok_kernel<<<static_cast<unsigned int>(M), rthreads, 0, stream>>>(
        scale.data_ptr<float>(),
        block_sum.data_ptr<int32_t>(),
        s_tok.data_ptr<float>(),
        static_cast<int>(num_blocks_k));
  }

  return {a_i8, scale, s_tok, block_sum};
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
rot_a8_quant(
    const torch::Tensor& x,
    const std::optional<torch::Tensor>& sign_in,
    int64_t rot_in,
    int64_t a8_block_size) {
  TORCH_CHECK(x.is_cuda(), "rot_a8_quant: x must be CUDA");
  TORCH_CHECK(x.dim() == 2, "rot_a8_quant: x must be 2D [M, K]");
  auto x_contig = x.contiguous();

  const uint32_t* sign_ptr = nullptr;
  torch::Tensor sign_contig;
  if (sign_in.has_value()) {
    TORCH_CHECK(sign_in->is_cuda(), "rot_a8_quant: sign_in must be CUDA");
    TORCH_CHECK(sign_in->element_size() == 4, "rot_a8_quant: sign_in must be 32-bit (u32/i32)");
    sign_contig = sign_in->contiguous();
    sign_ptr = reinterpret_cast<const uint32_t*>(sign_contig.data_ptr());
  }

  return rot_a8_quant_impl(x_contig, sign_ptr, nullptr, 0, 0, rot_in, a8_block_size);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
moe_rot_a8_quant(
    const torch::Tensor& x,
    const torch::Tensor& sign_in,
    const torch::Tensor& expert_per_row,
    int64_t rot_in,
    int64_t a8_block_size) {
  TORCH_CHECK(x.is_cuda() && sign_in.is_cuda() && expert_per_row.is_cuda(),
              "moe_rot_a8_quant: inputs must be CUDA");
  TORCH_CHECK(x.dim() == 2, "moe_rot_a8_quant: x must be 2D [M, K]");
  auto x_contig = x.contiguous();
  auto signs_c = sign_in.contiguous();
  auto exp_c = expert_per_row.to(torch::kInt32).contiguous();

  TORCH_CHECK(signs_c.dim() == 2, "moe_rot_a8_quant: sign_in must be 2D [E_local, ceil(K/32)]");
  TORCH_CHECK(signs_c.element_size() == 4, "moe_rot_a8_quant: sign_in must be 32-bit (u32/i32)");
  TORCH_CHECK(exp_c.numel() == x_contig.size(0),
              "moe_rot_a8_quant: expert_per_row size must match x.size(0)");
  if (rot_in > 1) {
    TORCH_CHECK(signs_c.size(1) * 32 >= x_contig.size(1),
                "moe_rot_a8_quant: sign_in row width too small for K=", x_contig.size(1));
  }

  return rot_a8_quant_impl(
      x_contig,
      reinterpret_cast<const uint32_t*>(signs_c.data_ptr()),
      exp_c.data_ptr<int32_t>(),
      signs_c.size(1),
      static_cast<int>(signs_c.size(0)),
      rot_in,
      a8_block_size);
}

torch::Tensor inv_rot_out(
    const torch::Tensor& y_rot,
    const std::optional<torch::Tensor>& out_signs,
    int64_t rot_out,
    c10::ScalarType out_dtype) {
  TORCH_CHECK(y_rot.is_cuda() && y_rot.dim() == 2, "inv_rot_out: y_rot must be 2D CUDA");
  auto y_f32 = (y_rot.scalar_type() == torch::kFloat32)
                   ? y_rot.contiguous()
                   : y_rot.to(torch::kFloat32).contiguous();
  int64_t M = y_f32.size(0);
  int64_t N = y_f32.size(1);

  if (rot_out <= 1) {
    return (out_dtype == torch::kFloat32) ? y_f32 : y_f32.to(out_dtype);
  }
  TORCH_CHECK((rot_out & (rot_out - 1)) == 0 && (N % rot_out) == 0,
              "inv_rot_out: invalid rot_out=", rot_out, " for N=", N);

  const uint32_t* sign_ptr = nullptr;
  torch::Tensor sign_contig;
  if (out_signs.has_value()) {
    TORCH_CHECK(out_signs->is_cuda(), "inv_rot_out: out_signs must be CUDA");
    TORCH_CHECK(out_signs->element_size() == 4, "inv_rot_out: out_signs must be 32-bit (u32/i32)");
    sign_contig = out_signs->contiguous();
    sign_ptr = reinterpret_cast<const uint32_t*>(sign_contig.data_ptr());
  }

  c10::cuda::CUDAGuard device_guard(y_f32.device());
  auto y_out = torch::empty({M, N}, y_f32.options().dtype(out_dtype));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  launch_inv_rot_impl(y_f32, sign_ptr, nullptr, 0, 0, y_out, rot_out, stream);
  return y_out;
}

torch::Tensor moe_inv_rot_out(
    const torch::Tensor& y_rot,
    const torch::Tensor& out_signs,
    const torch::Tensor& expert_per_row,
    int64_t rot_out,
    c10::ScalarType out_dtype) {
  TORCH_CHECK(y_rot.is_cuda() && y_rot.dim() == 2, "moe_inv_rot_out: y_rot must be 2D CUDA");
  TORCH_CHECK(out_signs.is_cuda() && expert_per_row.is_cuda(),
              "moe_inv_rot_out: out_signs and expert_per_row must be CUDA");
  auto y_f32 = (y_rot.scalar_type() == torch::kFloat32)
                   ? y_rot.contiguous()
                   : y_rot.to(torch::kFloat32).contiguous();
  int64_t M = y_f32.size(0);
  int64_t N = y_f32.size(1);
  auto signs_c = out_signs.contiguous();
  auto exp_c = expert_per_row.to(torch::kInt32).contiguous();
  TORCH_CHECK(signs_c.dim() == 2, "moe_inv_rot_out: out_signs must be 2D [E, ceil(N/32)]");
  TORCH_CHECK(signs_c.element_size() == 4, "moe_inv_rot_out: out_signs must be 32-bit (u32/i32)");
  TORCH_CHECK(exp_c.numel() == M, "moe_inv_rot_out: expert_per_row size must match y_rot.size(0)");

  if (rot_out <= 1) {
    auto y_out = (out_dtype == torch::kFloat32) ? y_f32 : y_f32.to(out_dtype);
    if (M > 0) {
      auto valid = exp_c.ge(0).bitwise_and(exp_c.lt(signs_c.size(0))).unsqueeze(1);
      y_out = torch::where(valid, y_out, torch::zeros_like(y_out));
    }
    return y_out;
  }
  TORCH_CHECK((rot_out & (rot_out - 1)) == 0 && (N % rot_out) == 0,
              "moe_inv_rot_out: invalid rot_out=", rot_out, " for N=", N);

  c10::cuda::CUDAGuard device_guard(y_f32.device());
  auto y_out = torch::empty({M, N}, y_f32.options().dtype(out_dtype));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  launch_inv_rot_impl(
      y_f32,
      reinterpret_cast<const uint32_t*>(signs_c.data_ptr()),
      exp_c.data_ptr<int32_t>(),
      signs_c.size(1),
      static_cast<int>(signs_c.size(0)),
      y_out,
      rot_out,
      stream);
  return y_out;
}

}  // namespace vllm_fitq
