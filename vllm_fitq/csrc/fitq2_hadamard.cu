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

// Vectorized 4-element contiguous raw loads and FP32 unpacking.
template <typename T>
struct RawVec4;

template <>
struct RawVec4<float> {
  float4 data;
};

template <>
struct RawVec4<__nv_bfloat16> {
  uint2 data;
};

__device__ __forceinline__ RawVec4<float> load4_raw(
    const float* __restrict__ base, bool aligned) {
  RawVec4<float> r;
  if (aligned) {
    r.data = *reinterpret_cast<const float4*>(base);
  } else {
    r.data = make_float4(base[0], base[1], base[2], base[3]);
  }
  return r;
}

__device__ __forceinline__ RawVec4<__nv_bfloat16> load4_raw(
    const __nv_bfloat16* __restrict__ base, bool aligned) {
  RawVec4<__nv_bfloat16> r;
  if (aligned) {
    r.data = *reinterpret_cast<const uint2*>(base);
  } else {
    const uint16_t* p = reinterpret_cast<const uint16_t*>(base);
    r.data.x = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 16);
    r.data.y = static_cast<uint32_t>(p[2]) | (static_cast<uint32_t>(p[3]) << 16);
  }
  return r;
}

__device__ __forceinline__ void unpack4_as_fp32(
    const RawVec4<float>& r, float& v0, float& v1, float& v2, float& v3) {
  v0 = r.data.x;
  v1 = r.data.y;
  v2 = r.data.z;
  v3 = r.data.w;
}

__device__ __forceinline__ void unpack4_as_fp32(
    const RawVec4<__nv_bfloat16>& r, float& v0, float& v1, float& v2, float& v3) {
  __nv_bfloat162 b01 = *reinterpret_cast<const __nv_bfloat162*>(&r.data.x);
  __nv_bfloat162 b23 = *reinterpret_cast<const __nv_bfloat162*>(&r.data.y);
  float2 f01 = __bfloat1622float2(b01);
  float2 f23 = __bfloat1622float2(b23);
  v0 = f01.x;
  v1 = f01.y;
  v2 = f23.x;
  v3 = f23.y;
}

// Vectorized 4-element contiguous loads into 4 FP32 registers.
__device__ __forceinline__ void load4_as_fp32(
    const float* __restrict__ base, float& v0, float& v1, float& v2, float& v3, bool aligned) {
  unpack4_as_fp32(load4_raw(base, aligned), v0, v1, v2, v3);
}

__device__ __forceinline__ void load4_as_fp32(
    const __nv_bfloat16* __restrict__ base, float& v0, float& v1, float& v2, float& v3, bool aligned) {
  unpack4_as_fp32(load4_raw(base, aligned), v0, v1, v2, v3);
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

// Bit-exact contiguous 4-elem/lane Kronecker Sylvester FWHT-128 (H_128 = H_32 x H_4).
// Stage-interleaved across v0..v3 with 0-ULP IEEE-754 XOR-sign butterfly (halves FADD 40->20,
// offloads sign-flip to SM80 ALU pipe, hides ~22-cycle SHFL latency at low occupancy).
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

#pragma unroll
  for (int h = 1; h < 32; h <<= 1) {
    uint32_t sm = (lane & h) ? 0x80000000u : 0u;
    float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, h);
    float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, h);
    float o2 = __shfl_xor_sync(0xFFFFFFFFu, v2, h);
    float o3 = __shfl_xor_sync(0xFFFFFFFFu, v3, h);
    v0 = __fadd_rn(o0, __uint_as_float(__float_as_uint(v0) ^ sm));
    v1 = __fadd_rn(o1, __uint_as_float(__float_as_uint(v1) ^ sm));
    v2 = __fadd_rn(o2, __uint_as_float(__float_as_uint(v2) ^ sm));
    v3 = __fadd_rn(o3, __uint_as_float(__float_as_uint(v3) ^ sm));
  }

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
    if (bsum_row != nullptr) {
      bsum_row[b] = bsum;
    }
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
// Grid: (M), Block: (num_warps * 32) where num_warps in 1..32.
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
  int32_t* bs_row = (block_sum_out != nullptr) ? (block_sum_out + static_cast<int64_t>(m) * num_blocks_k) : nullptr;

  const uint32_t* row_signs = sign_in;
  if (expert_per_row != nullptr) {
    int e = expert_per_row[m];
    if (e < 0 || e >= num_experts) {
      for (int b = warp_id; b < num_blocks_k; b += num_warps) {
        reinterpret_cast<uint32_t*>(a_row + (static_cast<int64_t>(b) << 7))[lane] = 0u;
        if (lane == 0) {
          sc_row[b] = 0.0f;
          if (bs_row != nullptr) bs_row[b] = 0;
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
      // Keep >=20 warps (exact divisor of D=5120 -> 40 blocks) across M <= sm_count
      // so small-M decode (M=6..48) halves per-warp serial FWHT blocks (4 -> 2).
      int max_warps = (M <= 4) ? 32 : ((M <= sm_count) ? 24 : 8);
      int cap_warps = static_cast<int>(std::min<int64_t>(num_blocks_k, max_warps));
      int num_warps = 0;
      for (int w = cap_warps; w >= 4; --w) {
        if ((num_blocks_k % w) == 0) {
          num_warps = w;
          break;
        }
      }
      if (num_warps == 0) {
        num_warps = cap_warps;
      }
      if (num_warps < 1) num_warps = 1;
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

namespace {

// Fused w2 Stage 4 inverse rotation (rot_out == 128) + topk_weights + FP32-accumulated combine.
// Warp-ballot pre-compaction for top_k <= 32 eliminates serial metadata scans & weight stalls.
// Grid: (M, ceil(num_blocks / num_warps)); each warp owns one 128-element D-block across top_k slots.
template <typename InT, typename OutT, typename WeightT>
__global__ void moe_inv_rot128_combine_kernel(
    const InT* __restrict__ y_rot,
    const uint32_t* __restrict__ out_signs,
    const int32_t* __restrict__ expert_per_row,
    const WeightT* __restrict__ topk_weights,
    int64_t signs_stride_u32,
    int num_experts,
    int expert_id_offset,
    OutT* __restrict__ out,
    int64_t D,
    int top_k,
    int num_blocks,
    float inv_sqrt_128) {
  int m = blockIdx.x;
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int num_warps = blockDim.x >> 5;
  int b = static_cast<int>(blockIdx.y) * num_warps + warp_id;
  if (b >= num_blocks) return;

  bool in_aligned = is_vec4_aligned(y_rot);
  bool out_aligned = is_vec4_aligned(out);
  int64_t col_off = (static_cast<int64_t>(b) << 7) + (lane << 2);
  int64_t sign_word_off = (static_cast<int64_t>(b) << 2) + (lane >> 3);
  int sign_shift = (lane & 7) << 2;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  int64_t row_base = static_cast<int64_t>(m) * top_k;

  if (top_k <= 32) {
    // Coalesced 1-transaction warp load of all top_k expert IDs & routing weights.
    int my_e = -1;
    float my_w = 0.0f;
    if (lane < top_k) {
      int e = expert_per_row[row_base + lane] - expert_id_offset;
      if (e >= 0 && e < num_experts) {
        my_e = e;
        my_w = load_as_fp32(topk_weights, row_base + lane);
      }
    }
    unsigned valid_mask = __ballot_sync(0xFFFFFFFFu, my_e >= 0);
    if (valid_mask != 0u) {
      int cur_k = __ffs(valid_mask) - 1;
      valid_mask &= (valid_mask - 1u);
      int cur_e = __shfl_sync(0xFFFFFFFFu, my_e, cur_k);
      float cur_w = __shfl_sync(0xFFFFFFFFu, my_w, cur_k);

      RawVec4<InT> cur_raw = load4_raw(y_rot + (row_base + cur_k) * D + col_off, in_aligned);
      uint32_t cur_sw = out_signs[static_cast<int64_t>(cur_e) * signs_stride_u32 + sign_word_off];

      while (true) {
        bool has_next = (valid_mask != 0u);
        int next_k = 0;
        float next_w = 0.0f;
        RawVec4<InT> next_raw{};
        uint32_t next_sw = 0u;
        if (has_next) {
          next_k = __ffs(valid_mask) - 1;
          valid_mask &= (valid_mask - 1u);
          int next_e = __shfl_sync(0xFFFFFFFFu, my_e, next_k);
          next_w = __shfl_sync(0xFFFFFFFFu, my_w, next_k);
          next_raw = load4_raw(y_rot + (row_base + next_k) * D + col_off, in_aligned);
          next_sw = out_signs[static_cast<int64_t>(next_e) * signs_stride_u32 + sign_word_off];
        }

        float v0, v1, v2, v3;
        unpack4_as_fp32(cur_raw, v0, v1, v2, v3);
        fwht128_contig4_warp(v0, v1, v2, v3, lane, 1.0f);

        uint32_t s4 = cur_sw >> sign_shift;
        v0 = (s4 & 1u) ? -v0 : v0;
        v1 = (s4 & 2u) ? -v1 : v1;
        v2 = (s4 & 4u) ? -v2 : v2;
        v3 = (s4 & 8u) ? -v3 : v3;

        float w_scaled = cur_w * inv_sqrt_128;
        acc0 = fmaf(v0, w_scaled, acc0);
        acc1 = fmaf(v1, w_scaled, acc1);
        acc2 = fmaf(v2, w_scaled, acc2);
        acc3 = fmaf(v3, w_scaled, acc3);

        if (!has_next) break;
        cur_w = next_w;
        cur_raw = next_raw;
        cur_sw = next_sw;
      }
    }
  } else {
    auto find_next_valid = [&](int start_k, int& out_e) -> int {
      for (int kk = start_k; kk < top_k; ++kk) {
        int e = expert_per_row[row_base + kk] - expert_id_offset;
        if (e >= 0 && e < num_experts) {
          out_e = e;
          return kk;
        }
      }
      return top_k;
    };

    int cur_e = -1;
    int cur_k = find_next_valid(0, cur_e);
    if (cur_k < top_k) {
      int64_t cur_row = row_base + cur_k;
      RawVec4<InT> cur_raw = load4_raw(y_rot + cur_row * D + col_off, in_aligned);
      uint32_t cur_sw = out_signs[static_cast<int64_t>(cur_e) * signs_stride_u32 + sign_word_off];

      while (true) {
        int next_e = -1;
        int next_k = find_next_valid(cur_k + 1, next_e);
        RawVec4<InT> next_raw{};
        uint32_t next_sw = 0u;
        bool has_next = (next_k < top_k);
        if (has_next) {
          int64_t next_row = row_base + next_k;
          next_raw = load4_raw(y_rot + next_row * D + col_off, in_aligned);
          next_sw = out_signs[static_cast<int64_t>(next_e) * signs_stride_u32 + sign_word_off];
        }

        float v0, v1, v2, v3;
        unpack4_as_fp32(cur_raw, v0, v1, v2, v3);
        fwht128_contig4_warp(v0, v1, v2, v3, lane, 1.0f);

        uint32_t s4 = cur_sw >> sign_shift;
        v0 = (s4 & 1u) ? -v0 : v0;
        v1 = (s4 & 2u) ? -v1 : v1;
        v2 = (s4 & 4u) ? -v2 : v2;
        v3 = (s4 & 8u) ? -v3 : v3;

        float w_scaled = load_as_fp32(topk_weights, row_base + cur_k) * inv_sqrt_128;
        acc0 = fmaf(v0, w_scaled, acc0);
        acc1 = fmaf(v1, w_scaled, acc1);
        acc2 = fmaf(v2, w_scaled, acc2);
        acc3 = fmaf(v3, w_scaled, acc3);

        if (!has_next) break;
        cur_k = next_k;
        cur_raw = next_raw;
        cur_sw = next_sw;
      }
    }
  }

  store4_from_fp32(out + static_cast<int64_t>(m) * D + col_off, acc0, acc1, acc2, acc3, out_aligned);
}

// Fused mid-MoE transition: w13 inv_rot_out(128) + SiLU-and-mul (+ optional clamp) + w2 rot_a8_quant(128) + S_tok.
// Grid: (R,) where R = M * top_k; Block: (num_warps * 32), each warp processes block(s) of 128 elements.
template <typename InT>
__global__ void moe_inv_rot128_silu_rot128_a8_kernel(
    const InT* __restrict__ w13_rot,
    const uint32_t* __restrict__ w13_out_signs,
    const uint32_t* __restrict__ w2_sign_in,
    const int32_t* __restrict__ expert_per_row,
    int64_t w13_signs_stride_u32,
    int64_t w2_signs_stride_u32,
    int num_experts,
    int expert_id_offset,
    bool w2_shared_sign,
    int8_t* __restrict__ a_i8,
    float* __restrict__ scale_out,
    int32_t* __restrict__ bsum_out,
    float* __restrict__ s_tok_out,
    int64_t I,
    int num_blocks,
    float inv_sqrt_128,
    float clamp_limit) {
  int row = blockIdx.x;
  int tid = threadIdx.x;
  int warp_id = tid >> 5;
  int lane = tid & 31;
  int num_warps = blockDim.x >> 5;

  int8_t* a_row = a_i8 + static_cast<int64_t>(row) * I;
  float* sc_row = scale_out + static_cast<int64_t>(row) * num_blocks;
  int32_t* bs_row = (bsum_out != nullptr) ? (bsum_out + static_cast<int64_t>(row) * num_blocks) : nullptr;

  int e = expert_per_row[row] - expert_id_offset;
  if (e < 0 || e >= num_experts) {
    for (int b = warp_id; b < num_blocks; b += num_warps) {
      reinterpret_cast<uint32_t*>(a_row + (static_cast<int64_t>(b) << 7))[lane] = 0u;
      if (lane == 0) {
        sc_row[b] = 0.0f;
        if (bs_row != nullptr) bs_row[b] = 0;
      }
    }
    if (tid == 0) s_tok_out[row] = 0.0f;
    return;
  }

  const InT* gate_row = w13_rot + static_cast<int64_t>(row) * (I << 1);
  const InT* up_row = gate_row + I;
  const uint32_t* w13_signs = w13_out_signs + static_cast<int64_t>(e) * w13_signs_stride_u32;
  const uint32_t* w2_signs = w2_shared_sign
                                 ? w2_sign_in
                                 : (w2_sign_in + static_cast<int64_t>(e) * w2_signs_stride_u32);
  bool in_aligned = is_vec4_aligned(w13_rot);

  auto process_block = [&](int b, float& out_sc, int32_t& out_bsum) {
    int k_base = b << 7;
    int col_off = k_base + (lane << 2);

    float g0, g1, g2, g3;
    load4_as_fp32(gate_row + col_off, g0, g1, g2, g3, in_aligned);
    RawVec4<InT> u_raw = load4_raw(up_row + col_off, in_aligned);

    fwht128_contig4_warp(g0, g1, g2, g3, lane, inv_sqrt_128);
    apply_sign4_block128(w13_signs, b, lane, g0, g1, g2, g3);

    float u0, u1, u2, u3;
    unpack4_as_fp32(u_raw, u0, u1, u2, u3);
    fwht128_contig4_warp(u0, u1, u2, u3, lane, inv_sqrt_128);
    apply_sign4_block128(w13_signs, num_blocks + b, lane, u0, u1, u2, u3);

    // __fdividef is <=2 ULP for 1 + __expf(-g) <= 5.54e34 << 2^126 (g >= -80.0f),
    // eliminating 4x full IEEE SW divisions while keeping quantizer s_inv/sc strictly __fdiv_rn.
    auto act_one = [clamp_limit](float g, float u) -> float {
      if (clamp_limit > 0.0f) {
        g = fminf(g, clamp_limit);
        u = fminf(fmaxf(u, -clamp_limit), clamp_limit);
      }
      float silu_g = (g < -80.0f) ? 0.0f : __fdividef(g, 1.0f + __expf(-g));
      return silu_g * u;
    };

    float v0 = act_one(g0, u0);
    float v1 = act_one(g1, u1);
    float v2 = act_one(g2, u2);
    float v3 = act_one(g3, u3);

    apply_sign4_block128(w2_signs, b, lane, v0, v1, v2, v3);
    fwht128_contig4_warp(v0, v1, v2, v3, lane, inv_sqrt_128);

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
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
    for (int off = 16; off > 0; off >>= 1) {
      bsum += __shfl_xor_sync(0xFFFFFFFFu, bsum, off);
    }
    if (lane == 0) {
      float sc = __fdiv_rn(amax, 127.0f);
      sc_row[b] = sc;
      if (bs_row != nullptr) bs_row[b] = bsum;
      out_sc = sc;
      out_bsum = bsum;
    }
  };

  __shared__ float smem_s[32];
  __shared__ float smem_c[32];

  if (num_blocks == num_warps && num_warps <= 16) {
    // 1-block/warp fast path (DeepSeek I_loc=1152 -> num_blocks=num_warps=9):
    // direct exact TwoProd (hi, lo) into smem + skip dead off=16 shuffle.
    float sc = 0.0f;
    int32_t bsum = 0;
    process_block(warp_id, sc, bsum);
    if (lane == 0) {
      float bf = static_cast<float>(bsum);
      float hi = __fmul_rn(sc, bf);
      float lo = __fmaf_rn(sc, bf, -hi);
      smem_s[warp_id] = hi;
      smem_c[warp_id] = lo;
    }
    __syncthreads();

    if (warp_id == 0) {
      NeumaierSum total;
      if (lane < num_warps) {
        total.sum = smem_s[lane];
        total.comp = smem_c[lane];
      }
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) {
        float os = __shfl_down_sync(0xFFFFFFFFu, total.sum, off);
        float oc = __shfl_down_sync(0xFFFFFFFFu, total.comp, off);
        total.merge(os, oc);
      }
      if (lane == 0) {
        s_tok_out[row] = total.value();
      }
    }
    return;
  }

  NeumaierSum warp_acc;
  for (int b = warp_id; b < num_blocks; b += num_warps) {
    float sc = 0.0f;
    int32_t bsum = 0;
    process_block(b, sc, bsum);
    if (lane == 0) {
      warp_acc.add_exact_prod(sc, bsum);
    }
  }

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
      s_tok_out[row] = total.value();
    }
  }
}

// ============================================================================
// Single-launch decode MoE prep co-kernel (block_size=16, R <= 512, E_loc <= 512):
//   blockIdx.x == 0:    1-CTA moe_align_and_classify_16 (inline expert_map,
//                       sorted_token_ids, expert_ids, num_tokens_post_padded,
//                       deterministic Pigeonhole-compacted sparse_bids [cnt==2 then cnt==1]
//                       + dense_bids [cnt>=3] + bucket_counts[2]).
//   blockIdx.x == 1..M: rot128_a8_128_fused_stok (20 warps = 640T, bsum=nullptr).
// Eliminates separate moe_align_block_size + emap[ids.long()] + serial rot_a8_quant,
// reduces CUDA Graph node count by -1/layer, and shrinks mma16 grid 3.0x via Pigeonhole.
// ============================================================================
struct PrepRotAlign16Smem {
  union {
    struct {
      int32_t counts[512];
      int32_t write_pos[512];
      int32_t slot_e[512];
      int32_t blk_cnt[512];
      uint32_t warp_scan[20];
      int32_t n_blocks;
      uint32_t pack_totals;
    } align;
    struct {
      float smem_s[32];
      float smem_c[32];
    } rot;
  } u;
};

template <typename InT>
__global__ void moe_prep_rot_align_16_kernel(
    const InT* __restrict__ x,
    const uint32_t* __restrict__ sign_in,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ expert_map,
    int8_t* __restrict__ a_i8,
    float* __restrict__ scale_out,
    float* __restrict__ s_tok_out,
    int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ num_tokens_post_padded,
    int32_t* __restrict__ sparse_bids,
    int32_t* __restrict__ dense_bids,
    int32_t* __restrict__ bucket_counts,
    int64_t K,
    int num_blocks_k,
    int R,
    int global_e,
    int local_e,
    float inv_sqrt_128) {
  __shared__ PrepRotAlign16Smem smem;
  int tid = threadIdx.x;    // 0..639 (20 warps)
  int warp_id = tid >> 5;   // 0..19
  int lane = tid & 31;      // 0..31

  if (blockIdx.x == 0) {
    auto& s = smem.u.align;
    if (tid < local_e) {
      s.counts[tid] = 0;
    }
    __syncthreads();

    if (tid < R) {
      int32_t ge = topk_ids[tid];
      int32_t le;
      if (expert_map != nullptr) {
        le = (ge >= 0 && ge < global_e) ? expert_map[ge] : -1;
      } else {
        le = (ge >= 0 && ge < local_e) ? ge : -1;
      }
      if (le >= local_e) le = -1;
      s.slot_e[tid] = le;
      if (le >= 0) {
        atomicAdd(&s.counts[le], 1);
      }
    }
    __syncthreads();

    // Parallel exclusive prefix sum of ceil(counts[e] / 16) across e=0..511 (warps 0..15).
    uint32_t e_cnt = 0u;
    uint32_t e_blks = 0u;
    uint32_t e_excl = 0u;
    if (tid < 512) {
      e_cnt = (tid < local_e) ? static_cast<uint32_t>(s.counts[tid]) : 0u;
      e_blks = (e_cnt + 15u) >> 4;
      uint32_t incl = e_blks;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        uint32_t up = __shfl_up_sync(0xFFFFFFFFu, incl, d);
        if (lane >= d) incl += up;
      }
      e_excl = incl - e_blks;
      if (lane == 31) s.warp_scan[warp_id] = incl;
    }
    __syncthreads();

    if (warp_id == 0) {
      uint32_t wv = (lane < 16) ? s.warp_scan[lane] : 0u;
      uint32_t wincl = wv;
#pragma unroll
      for (int d = 1; d < 16; d <<= 1) {
        uint32_t up = __shfl_up_sync(0xFFFFFFFFu, wincl, d);
        if (lane >= d) wincl += up;
      }
      if (lane < 16) s.warp_scan[lane] = wincl - wv;
      if (lane == 15) s.n_blocks = static_cast<int32_t>(wincl);
    }
    __syncthreads();

    int32_t n_blocks = s.n_blocks;
    int32_t total_padded = n_blocks * 16;
    if (tid < local_e && e_blks > 0u) {
      int32_t start_blk = static_cast<int32_t>(s.warp_scan[warp_id] + e_excl);
      s.write_pos[tid] = start_blk * 16;
      for (uint32_t k = 0; k < e_blks; ++k) {
        int32_t blk_id = start_blk + static_cast<int32_t>(k);
        expert_ids[blk_id] = tid;
        uint32_t rem = e_cnt - (k << 4);
        s.blk_cnt[blk_id] = static_cast<int32_t>((rem > 16u) ? 16u : rem);
      }
    }
    for (int i = tid; i < total_padded; i += blockDim.x) {
      sorted_token_ids[i] = R;
    }
    if (tid == 0) {
      num_tokens_post_padded[0] = total_padded;
    }
    __syncthreads();

    // Scatter valid slots into sorted_token_ids + 3-in-1 10-bit packed prefix scan
    // classifying blocks into sparse (cnt==2 before cnt==1) and dense (cnt>=3).
    if (tid < R) {
      int32_t le = s.slot_e[tid];
      if (le >= 0) {
        int32_t pos = atomicAdd(&s.write_pos[le], 1);
        sorted_token_ids[pos] = tid;
      }
    }

    int32_t my_cnt = 0;
    uint32_t p_excl = 0u;
    if (tid < 512) {
      my_cnt = (tid < n_blocks) ? s.blk_cnt[tid] : 0;
      uint32_t pv = (my_cnt == 2)
                        ? 1u
                        : ((my_cnt == 1) ? (1u << 10) : ((my_cnt >= 3) ? (1u << 20) : 0u));
      uint32_t pincl = pv;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        uint32_t up = __shfl_up_sync(0xFFFFFFFFu, pincl, d);
        if (lane >= d) pincl += up;
      }
      p_excl = pincl - pv;
      if (lane == 31) s.warp_scan[warp_id] = pincl;
    }
    __syncthreads();

    if (warp_id == 0) {
      uint32_t wv = (lane < 16) ? s.warp_scan[lane] : 0u;
      uint32_t wincl = wv;
#pragma unroll
      for (int d = 1; d < 16; d <<= 1) {
        uint32_t up = __shfl_up_sync(0xFFFFFFFFu, wincl, d);
        if (lane >= d) wincl += up;
      }
      if (lane < 16) s.warp_scan[lane] = wincl - wv;
      if (lane == 15) s.pack_totals = wincl;
    }
    __syncthreads();

    uint32_t tot = s.pack_totals;
    uint32_t tot_sp2 = tot & 0x3FFu;
    uint32_t tot_sp1 = (tot >> 10) & 0x3FFu;
    uint32_t tot_dn = (tot >> 20) & 0x3FFu;
    if (tid < n_blocks) {
      uint32_t base = s.warp_scan[warp_id] + p_excl;
      if (my_cnt == 2) {
        sparse_bids[base & 0x3FFu] = tid;
      } else if (my_cnt == 1) {
        sparse_bids[tot_sp2 + ((base >> 10) & 0x3FFu)] = tid;
      } else if (my_cnt >= 3) {
        dense_bids[(base >> 20) & 0x3FFu] = tid;
      }
    }
    if (tid == 0) {
      bucket_counts[0] = static_cast<int32_t>(tot_sp2 + tot_sp1);
      bucket_counts[1] = static_cast<int32_t>(tot_dn);
    }
    return;
  }

  // blockIdx.x == 1..M: Stage 1 rot128 + block-128 dynamic A8 + Neumaier S_tok (20 warps).
  int m = static_cast<int>(blockIdx.x) - 1;
  constexpr int num_warps = 20;
  int8_t* a_row = a_i8 + static_cast<int64_t>(m) * K;
  float* sc_row = scale_out + static_cast<int64_t>(m) * num_blocks_k;
  const InT* x_row = x + static_cast<int64_t>(m) * K;
  bool x_aligned = is_vec4_aligned(x);

  NeumaierSum warp_acc;
  for (int b = warp_id; b < num_blocks_k; b += num_warps) {
    float sc = 0.0f;
    int32_t bsum = 0;
    rot128_a8_block_warp(
        x_row, sign_in, a_row, sc_row, nullptr,
        b, lane, inv_sqrt_128, x_aligned, sc, bsum);
    if (lane == 0) {
      warp_acc.add_exact_prod(sc, bsum);
    }
  }

  auto& sr = smem.u.rot;
  if (lane == 0) {
    sr.smem_s[warp_id] = warp_acc.sum;
    sr.smem_c[warp_id] = warp_acc.comp;
  }
  __syncthreads();

  if (warp_id == 0) {
    NeumaierSum total;
    if (lane < num_warps) {
      total.sum = sr.smem_s[lane];
      total.comp = sr.smem_c[lane];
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

}  // namespace

torch::Tensor moe_inv_rot_out_combine(
    const torch::Tensor& y_rot,
    const torch::Tensor& out_signs,
    const torch::Tensor& expert_per_row,
    const torch::Tensor& topk_weights,
    int64_t num_tokens,
    int64_t top_k,
    int64_t rot_out,
    c10::ScalarType out_dtype,
    int64_t expert_id_offset) {
  TORCH_CHECK(y_rot.is_cuda() && out_signs.is_cuda() && expert_per_row.is_cuda() && topk_weights.is_cuda(),
              "moe_inv_rot_out_combine: inputs must be CUDA");
  TORCH_CHECK(rot_out == 128, "moe_inv_rot_out_combine: requires rot_out == 128, got ", rot_out);
  TORCH_CHECK(y_rot.dim() == 2, "moe_inv_rot_out_combine: y_rot must be 2D [M*top_k, D]");
  int64_t R = y_rot.size(0);
  int64_t D = y_rot.size(1);
  TORCH_CHECK(R == num_tokens * top_k, "moe_inv_rot_out_combine: R != num_tokens * top_k");
  TORCH_CHECK((D % 128) == 0, "moe_inv_rot_out_combine: D=", D, " must be multiple of 128");

  torch::Tensor y_in;
  if (y_rot.scalar_type() == torch::kFloat32 || y_rot.scalar_type() == torch::kBFloat16) {
    y_in = y_rot.contiguous();
  } else {
    y_in = y_rot.to(torch::kFloat32).contiguous();
  }
  auto signs_c = out_signs.contiguous();
  auto exp_c = expert_per_row.to(torch::kInt32).contiguous();
  auto tw_c = topk_weights.contiguous();
  TORCH_CHECK(signs_c.dim() == 2 && signs_c.element_size() == 4,
              "moe_inv_rot_out_combine: out_signs must be 2D u32/i32");
  TORCH_CHECK(exp_c.numel() == R && tw_c.numel() == R,
              "moe_inv_rot_out_combine: expert_per_row and topk_weights must have R=", R, " elements");

  c10::cuda::CUDAGuard device_guard(y_in.device());
  auto out = torch::empty({num_tokens, D}, y_in.options().dtype(out_dtype));
  if (num_tokens == 0 || D == 0) return out;

  int num_blocks = static_cast<int>(D / 128);
  int num_warps = (num_tokens <= 4)
                      ? 1
                      : ((num_tokens <= 16 && num_blocks >= 2)
                             ? 2
                             : ((num_blocks >= 4) ? 4 : 1));
  int grid_y = (num_blocks + num_warps - 1) / num_warps;
  dim3 grid(static_cast<unsigned int>(num_tokens), static_cast<unsigned int>(grid_y));
  dim3 block(static_cast<unsigned int>(num_warps * 32));
  float inv_sqrt_128 = static_cast<float>(1.0 / std::sqrt(128.0));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  auto launch_in = [&](const auto* y_ptr) {
    using InT = std::remove_const_t<std::remove_pointer_t<decltype(y_ptr)>>;
    auto launch_w = [&](auto* out_ptr) {
      using OutT = std::remove_pointer_t<decltype(out_ptr)>;
      auto run = [&](const auto* tw_ptr) {
        using WeightT = std::remove_const_t<std::remove_pointer_t<decltype(tw_ptr)>>;
        moe_inv_rot128_combine_kernel<InT, OutT, WeightT><<<grid, block, 0, stream>>>(
            y_ptr,
            reinterpret_cast<const uint32_t*>(signs_c.data_ptr()),
            exp_c.data_ptr<int32_t>(),
            tw_ptr,
            signs_c.size(1),
            static_cast<int>(signs_c.size(0)),
            static_cast<int>(expert_id_offset),
            out_ptr,
            D,
            static_cast<int>(top_k),
            num_blocks,
            inv_sqrt_128);
      };
      if (tw_c.scalar_type() == torch::kFloat32) run(tw_c.data_ptr<float>());
      else if (tw_c.scalar_type() == torch::kBFloat16) run(reinterpret_cast<const __nv_bfloat16*>(tw_c.data_ptr<at::BFloat16>()));
      else if (tw_c.scalar_type() == torch::kHalf) run(reinterpret_cast<const __half*>(tw_c.data_ptr<at::Half>()));
      else TORCH_CHECK(false, "moe_inv_rot_out_combine: unsupported topk_weights dtype ", tw_c.scalar_type());
    };

    if (out_dtype == torch::kFloat32) launch_w(out.data_ptr<float>());
    else if (out_dtype == torch::kBFloat16) launch_w(reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()));
    else if (out_dtype == torch::kFloat16) launch_w(reinterpret_cast<__half*>(out.data_ptr<at::Half>()));
    else TORCH_CHECK(false, "moe_inv_rot_out_combine: unsupported out_dtype ", out_dtype);
  };

  if (y_in.scalar_type() == torch::kFloat32) {
    launch_in(y_in.data_ptr<float>());
  } else {
    launch_in(reinterpret_cast<const __nv_bfloat16*>(y_in.data_ptr<at::BFloat16>()));
  }
  return out;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
moe_inv_rot_silu_rot_a8(
    const torch::Tensor& w13_rot,
    const torch::Tensor& w13_out_signs,
    const torch::Tensor& w2_sign_in,
    const torch::Tensor& expert_per_row,
    bool w2_shared_sign,
    int64_t rot_out,
    int64_t rot_in,
    int64_t a8_block_size,
    double clamp_limit,
    int64_t expert_id_offset,
    bool return_block_sum) {
  TORCH_CHECK(w13_rot.is_cuda() && w13_out_signs.is_cuda() && w2_sign_in.is_cuda() && expert_per_row.is_cuda(),
              "moe_inv_rot_silu_rot_a8: inputs must be CUDA");
  TORCH_CHECK(rot_out == 128 && rot_in == 128 && a8_block_size == 128,
              "moe_inv_rot_silu_rot_a8: requires rot_out=rot_in=a8_block_size=128");
  TORCH_CHECK(w13_rot.dim() == 2 && (w13_rot.size(1) % 256) == 0,
              "moe_inv_rot_silu_rot_a8: w13_rot must be 2D [R, 2*I] with I multiple of 128");

  torch::Tensor w13_in;
  if (w13_rot.scalar_type() == torch::kFloat32 || w13_rot.scalar_type() == torch::kBFloat16) {
    w13_in = w13_rot.contiguous();
  } else {
    w13_in = w13_rot.to(torch::kFloat32).contiguous();
  }
  auto w13_s = w13_out_signs.contiguous();
  auto w2_s = w2_sign_in.contiguous();
  auto exp_c = expert_per_row.to(torch::kInt32).contiguous();

  int64_t R = w13_in.size(0);
  int64_t I = w13_in.size(1) / 2;
  int64_t num_blocks = I / 128;
  TORCH_CHECK(exp_c.numel() == R, "moe_inv_rot_silu_rot_a8: expert_per_row size != R");
  TORCH_CHECK(w13_s.dim() == 2 && w13_s.element_size() == 4, "moe_inv_rot_silu_rot_a8: invalid w13_out_signs");
  TORCH_CHECK(w2_s.element_size() == 4, "moe_inv_rot_silu_rot_a8: invalid w2_sign_in");
  if (!w2_shared_sign) {
    TORCH_CHECK(w2_s.dim() == 2 && w2_s.size(0) == w13_s.size(0),
                "moe_inv_rot_silu_rot_a8: per-expert w2_sign_in shape mismatch");
  }

  c10::cuda::CUDAGuard device_guard(w13_in.device());
  auto opts = w13_in.options();
  auto a_i8 = torch::empty({R, I}, opts.dtype(torch::kInt8));
  auto scale = torch::empty({R, num_blocks}, opts.dtype(torch::kFloat32));
  auto block_sum = return_block_sum
                       ? torch::empty({R, num_blocks}, opts.dtype(torch::kInt32))
                       : torch::empty({0}, opts.dtype(torch::kInt32));
  auto s_tok = torch::empty({R}, opts.dtype(torch::kFloat32));
  if (R == 0 || I == 0) return {a_i8, scale, s_tok, block_sum};

  int num_warps;
  if (num_blocks <= 16) {
    num_warps = static_cast<int>(num_blocks);
  } else {
    int max_w = (R <= 16) ? 16 : 8;
    num_warps = max_w;
    for (int w = max_w; w >= 4; --w) {
      if ((num_blocks % w) == 0) {
        num_warps = w;
        break;
      }
    }
  }
  if (num_warps < 1) num_warps = 1;
  float inv_sqrt_128 = static_cast<float>(1.0 / std::sqrt(128.0));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  int32_t* bsum_ptr = return_block_sum ? block_sum.data_ptr<int32_t>() : nullptr;

  auto launch = [&](const auto* w13_ptr) {
    using InT = std::remove_const_t<std::remove_pointer_t<decltype(w13_ptr)>>;
    moe_inv_rot128_silu_rot128_a8_kernel<InT>
        <<<static_cast<unsigned int>(R), static_cast<unsigned int>(num_warps * 32), 0, stream>>>(
            w13_ptr,
            reinterpret_cast<const uint32_t*>(w13_s.data_ptr()),
            reinterpret_cast<const uint32_t*>(w2_s.data_ptr()),
            exp_c.data_ptr<int32_t>(),
            w13_s.size(1),
            w2_shared_sign ? 0 : w2_s.size(1),
            static_cast<int>(w13_s.size(0)),
            static_cast<int>(expert_id_offset),
            w2_shared_sign,
            a_i8.data_ptr<int8_t>(),
            scale.data_ptr<float>(),
            bsum_ptr,
            s_tok.data_ptr<float>(),
            I,
            static_cast<int>(num_blocks),
            inv_sqrt_128,
            static_cast<float>(clamp_limit));
  };

  if (w13_in.scalar_type() == torch::kFloat32) {
    launch(w13_in.data_ptr<float>());
  } else {
    launch(reinterpret_cast<const __nv_bfloat16*>(w13_in.data_ptr<at::BFloat16>()));
  }
  return {a_i8, scale, s_tok, block_sum};
}

std::tuple<
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor>
moe_prep_rot_align_16(
    const torch::Tensor& x,
    const std::optional<torch::Tensor>& sign_in,
    const torch::Tensor& topk_ids,
    const std::optional<torch::Tensor>& expert_map,
    int64_t global_num_experts,
    int64_t num_local_experts) {
  TORCH_CHECK(x.is_cuda() && topk_ids.is_cuda(), "moe_prep_rot_align_16: inputs must be CUDA");
  TORCH_CHECK(x.dim() == 2 && topk_ids.dim() == 2, "moe_prep_rot_align_16: x and topk_ids must be 2D");
  int64_t M = x.size(0);
  int64_t K = x.size(1);
  int64_t top_k = topk_ids.size(1);
  int64_t R = M * top_k;
  TORCH_CHECK(topk_ids.size(0) == M, "moe_prep_rot_align_16: topk_ids.size(0) != M");
  TORCH_CHECK((K % 128) == 0, "moe_prep_rot_align_16: K must be multiple of 128");
  TORCH_CHECK(R <= 512 && num_local_experts <= 512 && num_local_experts > 0,
              "moe_prep_rot_align_16: requires R<=512 and 1<=num_local_experts<=512, got R=",
              R, " E_loc=", num_local_experts);

  auto x_c = x.contiguous();
  auto ids_c = topk_ids.to(torch::kInt32).contiguous();
  const uint32_t* sign_ptr = nullptr;
  torch::Tensor sign_c;
  if (sign_in.has_value()) {
    TORCH_CHECK(sign_in->is_cuda() && sign_in->element_size() == 4, "moe_prep_rot_align_16: invalid sign_in");
    sign_c = sign_in->contiguous();
    sign_ptr = reinterpret_cast<const uint32_t*>(sign_c.data_ptr());
  }
  const int32_t* emap_ptr = nullptr;
  torch::Tensor emap_c;
  if (expert_map.has_value()) {
    TORCH_CHECK(expert_map->is_cuda(), "moe_prep_rot_align_16: expert_map must be CUDA");
    emap_c = expert_map->to(torch::kInt32).contiguous();
    TORCH_CHECK(emap_c.numel() >= global_num_experts, "moe_prep_rot_align_16: expert_map too small");
    emap_ptr = emap_c.data_ptr<int32_t>();
  }

  c10::cuda::CUDAGuard device_guard(x_c.device());
  auto opts = x_c.options();
  int64_t num_blocks_k = K / 128;
  int64_t max_dense = std::max<int64_t>(1, R / 3);
  int64_t max_blocks = std::max<int64_t>(1, R);

  auto a_i8 = torch::empty({M, K}, opts.dtype(torch::kInt8));
  auto scale = torch::empty({M, num_blocks_k}, opts.dtype(torch::kFloat32));
  auto s_tok = torch::empty({M}, opts.dtype(torch::kFloat32));
  auto sorted_ids = torch::empty({max_blocks * 16}, opts.dtype(torch::kInt32));
  auto expert_ids = torch::empty({max_blocks}, opts.dtype(torch::kInt32));
  auto ntp = torch::zeros({1}, opts.dtype(torch::kInt32));
  auto sparse_bids = torch::empty({max_blocks}, opts.dtype(torch::kInt32));
  auto dense_bids = torch::empty({max_dense}, opts.dtype(torch::kInt32));
  auto bucket_counts = torch::zeros({2}, opts.dtype(torch::kInt32));

  if (M == 0 || R == 0) {
    return {a_i8, scale, s_tok, sorted_ids, expert_ids, ntp, sparse_bids, dense_bids, bucket_counts};
  }

  float inv_sqrt_128 = static_cast<float>(1.0 / std::sqrt(128.0));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  dim3 grid(static_cast<unsigned int>(M + 1));
  dim3 block(640u);  // 20 warps

  auto launch = [&](const auto* x_ptr) {
    using InT = std::remove_const_t<std::remove_pointer_t<decltype(x_ptr)>>;
    moe_prep_rot_align_16_kernel<InT><<<grid, block, 0, stream>>>(
        x_ptr,
        sign_ptr,
        ids_c.data_ptr<int32_t>(),
        emap_ptr,
        a_i8.data_ptr<int8_t>(),
        scale.data_ptr<float>(),
        s_tok.data_ptr<float>(),
        sorted_ids.data_ptr<int32_t>(),
        expert_ids.data_ptr<int32_t>(),
        ntp.data_ptr<int32_t>(),
        sparse_bids.data_ptr<int32_t>(),
        dense_bids.data_ptr<int32_t>(),
        bucket_counts.data_ptr<int32_t>(),
        K,
        static_cast<int>(num_blocks_k),
        static_cast<int>(R),
        static_cast<int>(global_num_experts),
        static_cast<int>(num_local_experts),
        inv_sqrt_128);
  };

  if (x_c.scalar_type() == torch::kBFloat16) {
    launch(reinterpret_cast<const __nv_bfloat16*>(x_c.data_ptr<at::BFloat16>()));
  } else if (x_c.scalar_type() == torch::kFloat32) {
    launch(x_c.data_ptr<float>());
  } else if (x_c.scalar_type() == torch::kHalf) {
    launch(reinterpret_cast<const __half*>(x_c.data_ptr<at::Half>()));
  } else {
    TORCH_CHECK(false, "moe_prep_rot_align_16: unsupported x dtype ", x_c.scalar_type());
  }

  return {a_i8, scale, s_tok, sorted_ids, expert_ids, ntp, sparse_bids, dense_bids, bucket_counts};
}

}  // namespace vllm_fitq
