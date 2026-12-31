// SPDX-License-Identifier: Apache-2.0
// Header-only warp-level FITQ 2.0 Sylvester FWHT-128 and dynamic block-128 A8
// quantization epilogue primitives (pure CUDA/PTX intrinsics, standalone header-only).
//
// Designed for direct inclusion by standalone FITQ rotation kernels as well as
// downstream fused epilogues (e.g., fused RMSNorm/activation -> sign_in -> FWHT-128 -> A8).
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace vllm_fitq {

// IEEE-754 float32 exact representation of 1 / sqrt(128) (0x3db504f3).
inline constexpr float kInvSqrt128 = 0.08838834764831844f;

// Apply a single sign bit from a packed uint32_t bitmask (`bit == 1` negates).
__device__ __forceinline__ float apply_sign_bit(
    float v, const uint32_t* __restrict__ signs, int idx) {
  uint32_t bit = (signs[idx >> 5] >> (idx & 31)) & 1u;
  return bit ? -v : v;
}

// Apply 4 contiguous packed sign bits for lane `lane` (0..31) in 128-element block `b`.
__device__ __forceinline__ void apply_sign4_block128(
    const uint32_t* __restrict__ row_signs,
    int b,
    int lane,
    float& v0,
    float& v1,
    float& v2,
    float& v3) {
  uint32_t sw = row_signs[(b << 2) + (lane >> 3)];
  uint32_t s4 = sw >> ((lane & 7) << 2);
  v0 = (s4 & 1u) ? -v0 : v0;
  v1 = (s4 & 2u) ? -v1 : v1;
  v2 = (s4 & 4u) ? -v2 : v2;
  v3 = (s4 & 8u) ? -v3 : v3;
}

// Bit-exact contiguous 4-elem/lane Kronecker Sylvester FWHT-128 (H_128 = H_32 x H_4).
// Stage-interleaved across v0..v3 with 0-ULP IEEE-754 XOR-sign butterfly: halves FADD
// count (40 -> 20), offloads sign flip to ALU pipe, and hides SHFL latency at low occupancy.
__device__ __forceinline__ void fwht128_contig4_warp(
    float& v0,
    float& v1,
    float& v2,
    float& v3,
    int lane,
    float inv_sqrt_128 = kInvSqrt128) {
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

// Symmetric round-to-nearest-even INT8 quantization clamped to [-127, 127].
__device__ __forceinline__ int fitq_quant_sym_i8(float v, float s_inv) {
  int q = __float2int_rn(v * s_inv);
  if (q < -127) q = -127;
  if (q > 127) q = 127;
  return q;
}

// Zero-FP64 Neumaier compensated FP32 summation with exact FMA TwoProd for `sc * bsum`.
// Portable across sm_80/86/89/90/120 with zero 1:64 FP64 throughput cliff.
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

// Warp-level tree reduction for `NeumaierSum` into lane 0 (start_off in {16, 8, 4, 2, 1}).
template <int kStartOff = 16>
__device__ __forceinline__ void neumaier_warp_reduce(NeumaierSum& acc) {
#pragma unroll
  for (int off = kStartOff; off > 0; off >>= 1) {
    float os = __shfl_down_sync(0xFFFFFFFFu, acc.sum, off);
    float oc = __shfl_down_sync(0xFFFFFFFFu, acc.comp, off);
    acc.merge(os, oc);
  }
}

// Warp-level dynamic block-128 symmetric INT8 quantization epilogue.
// Each lane supplies 4 contiguous FP32 values `(v0..v3)` of one 128-element block.
// Stores coalesced 128B INT8 output to `a_block_out` and writes `scale` (and optional
// `bsum`) on lane 0; returns `(out_sc, out_bsum)` valid on lane 0.
__device__ __forceinline__ void a8_quant128_block_warp(
    float v0,
    float v1,
    float v2,
    float v3,
    int8_t* __restrict__ a_block_out,
    float* __restrict__ scale_out,
    int32_t* __restrict__ bsum_out,
    int lane,
    float& out_sc,
    int32_t& out_bsum) {
  float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, offset));
  }
  amax = fmaxf(amax, 1e-8f);

  float s_inv = __fdiv_rn(127.0f, amax);
  int q0 = fitq_quant_sym_i8(v0, s_inv);
  int q1 = fitq_quant_sym_i8(v1, s_inv);
  int q2 = fitq_quant_sym_i8(v2, s_inv);
  int q3 = fitq_quant_sym_i8(v3, s_inv);

  uint32_t packed =
      (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))) |
      (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
      (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
      (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
  reinterpret_cast<uint32_t*>(a_block_out)[lane] = packed;

  int bsum = q0 + q1 + q2 + q3;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    bsum += __shfl_xor_sync(0xFFFFFFFFu, bsum, offset);
  }

  if (lane == 0) {
    float sc = __fdiv_rn(amax, 127.0f);
    if (scale_out != nullptr) {
      *scale_out = sc;
    }
    if (bsum_out != nullptr) {
      *bsum_out = bsum;
    }
    out_sc = sc;
    out_bsum = bsum;
  }
}

// Warp-level Stage 1 epilogue: optional sign_in flip -> FWHT-128 -> block-128 dynamic A8.
// Consumes 4 contiguous FP32 values in registers `(v0..v3)` per lane for block `b`.
__device__ __forceinline__ void rot128_a8_epilogue_warp(
    float v0,
    float v1,
    float v2,
    float v3,
    const uint32_t* __restrict__ row_signs,
    int b,
    int8_t* __restrict__ a_row,
    float* __restrict__ scale_row,
    int32_t* __restrict__ bsum_row,
    int lane,
    float inv_sqrt_128,
    float& out_sc,
    int32_t& out_bsum) {
  if (row_signs != nullptr) {
    apply_sign4_block128(row_signs, b, lane, v0, v1, v2, v3);
  }
  fwht128_contig4_warp(v0, v1, v2, v3, lane, inv_sqrt_128);
  a8_quant128_block_warp(
      v0,
      v1,
      v2,
      v3,
      a_row + (static_cast<int64_t>(b) << 7),
      (scale_row != nullptr) ? (scale_row + b) : nullptr,
      (bsum_row != nullptr) ? (bsum_row + b) : nullptr,
      lane,
      out_sc,
      out_bsum);
}

// Warp-level Stage 4 inverse output rotation epilogue: FWHT-128 -> optional out_signs flip.
__device__ __forceinline__ void inv_rot128_epilogue_warp(
    float& v0,
    float& v1,
    float& v2,
    float& v3,
    const uint32_t* __restrict__ row_signs,
    int b,
    int lane,
    float inv_sqrt_128 = kInvSqrt128) {
  fwht128_contig4_warp(v0, v1, v2, v3, lane, inv_sqrt_128);
  if (row_signs != nullptr) {
    apply_sign4_block128(row_signs, b, lane, v0, v1, v2, v3);
  }
}

}  // namespace vllm_fitq
