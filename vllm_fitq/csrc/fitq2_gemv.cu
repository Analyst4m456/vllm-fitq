// SPDX-License-Identifier: Apache-2.0
// Clean-room FITQ 2.0 Regime A (decode, M <= 8) dp4a GEMV, block-dot conformance kernel,
// unrotated A16 matmul, plain8, packed dequant, and int8row/packedrow table kernels.
#include "fitq2_decode.cuh"
#include "fitq2_ops.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace vllm_fitq {
namespace {

__device__ __forceinline__ float load_f32(const float* p, int64_t i) { return p[i]; }
__device__ __forceinline__ float load_f32(const __half* p, int64_t i) { return __half2float(p[i]); }
__device__ __forceinline__ float load_f32(const __nv_bfloat16* p, int64_t i) { return __bfloat162float(p[i]); }

__device__ __forceinline__ void store_f32(float* p, int64_t i, float v) { p[i] = v; }
__device__ __forceinline__ void store_f32(__half* p, int64_t i, float v) { p[i] = __float2half_rn(v); }
__device__ __forceinline__ void store_f32(__nv_bfloat16* p, int64_t i, float v) { p[i] = __float2bfloat16_rn(v); }

__device__ __forceinline__ float load_f32_dyn(const void* p, int dtype_code, int64_t i) {
  if (dtype_code == 1) return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(p)[i]);
  if (dtype_code == 2) return __half2float(reinterpret_cast<const __half*>(p)[i]);
  return reinterpret_cast<const float*>(p)[i];
}

__device__ __forceinline__ void store_f32_dyn(void* p, int dtype_code, int64_t i, float v) {
  if (dtype_code == 1) {
    reinterpret_cast<__nv_bfloat16*>(p)[i] = __float2bfloat16_rn(v);
  } else if (dtype_code == 2) {
    reinterpret_cast<__half*>(p)[i] = __float2half_rn(v);
  } else {
    reinterpret_cast<float*>(p)[i] = v;
  }
}

int scalar_type_to_code(c10::ScalarType dt) {
  if (dt == torch::kFloat32) return 0;
  if (dt == torch::kBFloat16) return 1;
  if (dt == torch::kFloat16) return 2;
  TORCH_CHECK(false, "Unsupported float dtype: ", dt);
}

constexpr int kGemvMaxM = 8;
constexpr int kGemvSplits = 8;  // 8 half-warps = 128 threads per CTA, CTA-internal split-K (single launch!)

// Regime A: single-launch CTA-internal split-K dp4a GEMV over input-major [K/16, N/16, W] tiles.
// Grid: (num_nt, 1), Block: (128) -> 8 half-warps split kb across K, reduce in smem, direct OutT store.
template <int CodeId, int MStatic, typename OutT>
__global__ void packed_gemv_cta_splitk_kernel(
    const int8_t* __restrict__ a_i8,      // [M, K]
    const float* __restrict__ scale,      // [M, num_kb]
    const float* __restrict__ s_tok,      // [M]
    const uint32_t* __restrict__ streams, // [num_kt, num_nt, W]
    const float* __restrict__ s_row,      // [N]
    OutT* __restrict__ out,               // [M, N]
    int M_dyn,
    int N,
    int K,
    int num_kb,
    int kt_per_kb,
    float unit) {
  using T = FitqCodeTraits<CodeId>;
  constexpr int M = MStatic;

  int tid = threadIdx.x;       // 0..127
  int split_id = tid >> 4;     // 0..7
  int r = tid & 15;            // 0..15 (row within 16x16 tile)
  unsigned half_mask = (split_id & 1) ? 0xFFFF0000u : 0x0000FFFFu;

  int nt = blockIdx.x;
  int num_nt = N >> 4;
  if (nt >= num_nt) return;
  int n_row = (nt << 4) + r;

  __shared__ uint32_t smem_tile[kGemvSplits][48];
  __shared__ float smem_red[kGemvSplits][M][16];
  uint32_t* my_tile = smem_tile[split_id];

  float acc_f[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc_f[m] = 0.0f;

  const uint32_t* a_u32 = reinterpret_cast<const uint32_t*>(a_i8);
  int k_u32_stride = K >> 2;
  int64_t kt_stride = static_cast<int64_t>(num_nt) * T::kW;

  for (int kb = split_id; kb < num_kb; kb += kGemvSplits) {
    int32_t blk_acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) blk_acc[m] = 0;

    int kt_base = kb * kt_per_kb;
    for (int sub = 0; sub < kt_per_kb; ++sub) {
      int kt = kt_base + sub;
      const uint32_t* tile_src =
          streams + static_cast<int64_t>(kt) * kt_stride + static_cast<int64_t>(nt) * T::kW;

#pragma unroll
      for (int i = r; i < T::kW; i += 16) {
        my_tile[i] = tile_src[i];
      }
      __syncwarp(half_mask);

      uint32_t q4[4];
      decode_tile_row<CodeId, true>(my_tile, r, q4);

      int a_k_off = kt << 2;
#pragma unroll
      for (int m = 0; m < M; ++m) {
        if (m < M_dyn) {
          const uint32_t* a_ptr = a_u32 + static_cast<int64_t>(m) * k_u32_stride + a_k_off;
          int32_t d = blk_acc[m];
          d = __dp4a(static_cast<int>(q4[0]), static_cast<int>(a_ptr[0]), d);
          d = __dp4a(static_cast<int>(q4[1]), static_cast<int>(a_ptr[1]), d);
          d = __dp4a(static_cast<int>(q4[2]), static_cast<int>(a_ptr[2]), d);
          d = __dp4a(static_cast<int>(q4[3]), static_cast<int>(a_ptr[3]), d);
          blk_acc[m] = d;
        }
      }
      __syncwarp(half_mask);
    }

#pragma unroll
    for (int m = 0; m < M; ++m) {
      if (m < M_dyn) {
        float sc = scale[static_cast<int64_t>(m) * num_kb + kb];
        acc_f[m] = fmaf(static_cast<float>(blk_acc[m]), sc, acc_f[m]);
      }
    }
  }

#pragma unroll
  for (int m = 0; m < M; ++m) {
    smem_red[split_id][m][r] = acc_f[m];
  }
  __syncthreads();

  if (split_id == 0) {
    float row_scale = s_row[n_row] * unit;
#pragma unroll
    for (int m = 0; m < M; ++m) {
      if (m < M_dyn) {
        float sum = smem_red[0][m][r] + smem_red[1][m][r] + smem_red[2][m][r] + smem_red[3][m][r]
                  + smem_red[4][m][r] + smem_red[5][m][r] + smem_red[6][m][r] + smem_red[7][m][r];
        float val = row_scale * fmaf(-T::kCentreEff, s_tok[m], sum);
        store_f32(out, static_cast<int64_t>(m) * N + n_row, val);
      }
    }
  }
}

// Conformance helper: exact int32 block dot products [M, N, num_kb].
// Grid: (M, num_nt, num_kb) so M uses grid.x (up to 2^31 - 1).
template <int CodeId>
__global__ void packed_block_dots_kernel(
    const int8_t* __restrict__ a_i8,
    const uint32_t* __restrict__ streams,
    int32_t* __restrict__ dots_out,  // [M, N, num_kb]
    int M,
    int N,
    int K,
    int num_kb,
    int kt_per_kb) {
  using T = FitqCodeTraits<CodeId>;
  int m = blockIdx.x;
  int nt = blockIdx.y;
  int kb = blockIdx.z;
  int r = threadIdx.x;  // 0..15
  int num_nt = N >> 4;

  __shared__ uint32_t smem_tile[48];
  const uint32_t* a_u32 = reinterpret_cast<const uint32_t*>(a_i8) + static_cast<int64_t>(m) * (K >> 2);
  int64_t kt_stride = static_cast<int64_t>(num_nt) * T::kW;

  int32_t acc = 0;
  int kt_base = kb * kt_per_kb;
  for (int sub = 0; sub < kt_per_kb; ++sub) {
    int kt = kt_base + sub;
    const uint32_t* src =
        streams + static_cast<int64_t>(kt) * kt_stride + static_cast<int64_t>(nt) * T::kW;
    for (int i = r; i < T::kW; i += 16) smem_tile[i] = src[i];
    __syncwarp(0x0000FFFFu);

    uint32_t q4[4];
    decode_tile_row<CodeId, true>(smem_tile, r, q4);
    int a_off = kt << 2;
    acc = __dp4a(static_cast<int>(q4[0]), static_cast<int>(a_u32[a_off + 0]), acc);
    acc = __dp4a(static_cast<int>(q4[1]), static_cast<int>(a_u32[a_off + 1]), acc);
    acc = __dp4a(static_cast<int>(q4[2]), static_cast<int>(a_u32[a_off + 2]), acc);
    acc = __dp4a(static_cast<int>(q4[3]), static_cast<int>(a_u32[a_off + 3]), acc);
    __syncwarp(0x0000FFFFu);
  }

  int n_row = (nt << 4) + r;
  dots_out[(static_cast<int64_t>(m) * N + n_row) * num_kb + kb] = acc;
}

// Dequantize full input-major [K/16, N/16, W] packed weight -> rotated FP32 [N, K].
template <int CodeId>
__global__ void dequant_packed_weight_u_kernel(
    const uint32_t* __restrict__ streams,
    const float* __restrict__ s_row,
    float* __restrict__ w_out,  // [N, K]
    int N,
    int K,
    float unit) {
  using T = FitqCodeTraits<CodeId>;
  int nt = blockIdx.x;
  int kt = blockIdx.y;
  int r = threadIdx.x;  // 0..15
  int num_nt = N >> 4;

  __shared__ uint32_t smem_tile[48];
  const uint32_t* src =
      streams + (static_cast<int64_t>(kt) * num_nt + nt) * T::kW;
  for (int i = r; i < T::kW; i += 16) smem_tile[i] = src[i];
  __syncwarp(0x0000FFFFu);

  uint32_t q4[4];
  decode_tile_row<CodeId, false>(smem_tile, r, q4);

  int n_row = (nt << 4) + r;
  float sr = s_row[n_row];
  int k_base = kt << 4;
  float* dst = w_out + static_cast<int64_t>(n_row) * K + k_base;

#pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint32_t qw = q4[j];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      float qv = static_cast<float>((qw >> (8 * e)) & 0xFFu);
      // Exact FORMAT.md §2 FP32 chain: ((fp32(q) - fp32(centre)) * fp32(unit)) * fp32(s_row)
      dst[4 * j + e] = ((qv - T::kCentre) * unit) * sr;
    }
  }
}

// Plain8 A8 GEMV/GEMM: q_u8 [N, K] unsigned, q_s8 = q_u8 ^ 0x80 (exact zero centre!).
// Grid: (M, ceil(N / kWarpsPerBlock)) so M uses grid.x (up to 2^31 - 1).
template <typename OutT>
__global__ void plain8_a8_kernel(
    const int8_t* __restrict__ a_i8,   // [M, K]
    const float* __restrict__ scale,   // [M, num_kb]
    const uint8_t* __restrict__ q_u8,  // [N, K]
    const float* __restrict__ s_row,   // [N]
    OutT* __restrict__ out,            // [M, N]
    int M,
    int N,
    int K,
    int num_kb,
    int b_a8) {
  // 1 warp computes 1 (m, n) output element via coalesced vectorized int8x4 dp4a.
  int m = blockIdx.x;
  int n = blockIdx.y * (blockDim.x >> 5) + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31;
  if (n >= N || m >= M) return;

  const uint32_t* a_u32 = reinterpret_cast<const uint32_t*>(a_i8) + static_cast<int64_t>(m) * (K >> 2);
  const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(q_u8) + static_cast<int64_t>(n) * (K >> 2);
  int u32_per_kb = b_a8 >> 2;

  float acc_f = 0.0f;
  for (int kb = 0; kb < num_kb; ++kb) {
    int32_t acc = 0;
    int base = kb * u32_per_kb;
    for (int i = lane; i < u32_per_kb; i += 32) {
      uint32_t qw = w_u32[base + i] ^ 0x80808080u;
      uint32_t aw = a_u32[base + i];
      acc = __dp4a(static_cast<int>(qw), static_cast<int>(aw), acc);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0) {
      acc_f = fmaf(static_cast<float>(acc), scale[static_cast<int64_t>(m) * num_kb + kb], acc_f);
    }
  }
  if (lane == 0) {
    store_f32(out, static_cast<int64_t>(m) * N + n, s_row[n] * acc_f);
  }
}

// Plain8 A16 (unrotated): x [M, K], q_u8 [N, K], s_row [N].
// Grid: (M, ceil(N / kWarpsPerBlock)) so M uses grid.x (up to 2^31 - 1).
template <typename InT, typename OutT>
__global__ void plain8_a16_kernel(
    const InT* __restrict__ x,
    const uint8_t* __restrict__ q_u8,
    const float* __restrict__ s_row,
    OutT* __restrict__ out,
    int M,
    int N,
    int K) {
  int m = blockIdx.x;
  int n = blockIdx.y * (blockDim.x >> 5) + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31;
  if (n >= N || m >= M) return;

  const InT* x_row = x + static_cast<int64_t>(m) * K;
  const uint8_t* w_row = q_u8 + static_cast<int64_t>(n) * K;

  float acc = 0.0f;
  for (int k = lane; k < K; k += 32) {
    float wv = static_cast<float>(static_cast<int>(w_row[k]) - 128);
    acc = fmaf(wv, load_f32(x_row, k), acc);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
  }
  if (lane == 0) {
    store_f32(out, static_cast<int64_t>(m) * N + n, s_row[n] * acc);
  }
}

// int8row embedding lookup: indices [T], q_u8 [R, d], scales [R] (fp16) -> out [T, d].
// Grid: (num_tokens, ceil(d / 256)) so num_tokens uses grid.x (up to 2^31 - 1).
template <typename OutT>
__global__ void embedding_int8row_kernel(
    const int64_t* __restrict__ indices,
    const uint8_t* __restrict__ q_u8,
    const __half* __restrict__ scales,
    OutT* __restrict__ out,
    int64_t num_tokens,
    int64_t R,
    int64_t d) {
  int64_t tok = blockIdx.x;
  int64_t col = static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
  if (tok >= num_tokens || col >= d) return;

  int64_t row = indices[tok];
  if (row < 0 || row >= R) {
    store_f32(out, tok * d + col, 0.0f);
    return;
  }
  float sc = __half2float(scales[row]);
  float qv = static_cast<float>(static_cast<int>(q_u8[row * d + col]) - 128);
  store_f32(out, tok * d + col, sc * qv);
}

// packedrow decode/embedding lookup (supports full 256-value pieces + arbitrary tail ring).
template <int CodeId, typename OutT>
__global__ void packedrow_rows_kernel(
    const int64_t* __restrict__ indices,  // nullptr => decode all rows 0..num_rows-1
    const uint32_t* __restrict__ streams, // [R, row_words]
    const __half* __restrict__ scales,    // [R]
    OutT* __restrict__ out,               // [num_out_rows, d]
    int64_t num_out_rows,
    int64_t R,
    int64_t d,
    int64_t row_words,
    float unit) {
  using T = FitqCodeTraits<CodeId>;
  int64_t out_r = blockIdx.x;
  if (out_r >= num_out_rows) return;
  int64_t src_r = (indices != nullptr) ? indices[out_r] : out_r;
  if (src_r < 0 || src_r >= R) {
    for (int64_t c = threadIdx.x; c < d; c += blockDim.x) {
      store_f32(out, out_r * d + c, 0.0f);
    }
    return;
  }

  float sc = __half2float(scales[src_r]);
  const uint32_t* w_row = streams + src_r * row_words;
  OutT* dst_row = out + out_r * d;

  int64_t n_full = d / 256;
  int rem = static_cast<int>(d % 256);

  // Full 256-value pieces: step t in 0..kSteps-1
  for (int64_t p = 0; p < n_full; ++p) {
    const uint32_t* pw = w_row + p * T::kW;
    for (int t = threadIdx.x; t < T::kSteps; t += blockDim.x) {
      uint8_t qv[16];
      decode_ring_step_general<CodeId>(pw, T::kSteps, t, qv);
      int64_t base_c = p * 256 + t * T::kV;
#pragma unroll
      for (int v = 0; v < T::kV; ++v) {
        float val = ((static_cast<float>(qv[v]) - T::kCentre) * unit) * sc;
        store_f32(dst_row, base_c + v, val);
      }
    }
  }

  // Optional tail ring
  if (rem > 0) {
    const uint32_t* tw = w_row + n_full * T::kW;
    int tail_steps = rem / T::kV;
    for (int t = threadIdx.x; t < tail_steps; t += blockDim.x) {
      uint8_t qv[16];
      decode_ring_step_general<CodeId>(tw, tail_steps, t, qv);
      int64_t base_c = n_full * 256 + t * T::kV;
#pragma unroll
      for (int v = 0; v < T::kV; ++v) {
        float val = ((static_cast<float>(qv[v]) - T::kCentre) * unit) * sc;
        store_f32(dst_row, base_c + v, val);
      }
    }
  }
}

// On-the-fly int8row LM-head GEMV (M <= 8, 0 temp VRAM):
// 1 warp per output vocab row r, accumulating all M tokens in registers across d.
// Grid: (ceil(R / kWarpsPerBlock)), Block: (kWarpsPerBlock * 32).
template <typename InT, typename OutT, int MStatic>
__global__ void int8row_gemv_kernel(
    const InT* __restrict__ x,          // [M, d]
    const uint8_t* __restrict__ q_u8,   // [R, d]
    const __half* __restrict__ scales,  // [R]
    OutT* __restrict__ out,             // [M, R]
    int M_dyn,
    int64_t R,
    int64_t d) {
  int64_t r = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31;
  if (r >= R) return;

  const uint8_t* w_row = q_u8 + r * d;
  float acc[MStatic];
#pragma unroll
  for (int m = 0; m < MStatic; ++m) acc[m] = 0.0f;

  if ((d & 3) == 0 && (reinterpret_cast<uintptr_t>(w_row) & 3) == 0) {
    const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(w_row);
    int64_t d4 = d >> 2;
    for (int64_t k4 = lane; k4 < d4; k4 += 32) {
      uint32_t pack = w_u32[k4];
      float w0 = static_cast<float>(static_cast<int>((pack >> 0) & 0xFFu) - 128);
      float w1 = static_cast<float>(static_cast<int>((pack >> 8) & 0xFFu) - 128);
      float w2 = static_cast<float>(static_cast<int>((pack >> 16) & 0xFFu) - 128);
      float w3 = static_cast<float>(static_cast<int>((pack >> 24) & 0xFFu) - 128);
      int64_t k = k4 << 2;
#pragma unroll
      for (int m = 0; m < MStatic; ++m) {
        if (m < M_dyn) {
          const InT* xr = x + static_cast<int64_t>(m) * d + k;
          float a = acc[m];
          a = fmaf(w0, load_f32(xr, 0), a);
          a = fmaf(w1, load_f32(xr, 1), a);
          a = fmaf(w2, load_f32(xr, 2), a);
          a = fmaf(w3, load_f32(xr, 3), a);
          acc[m] = a;
        }
      }
    }
  } else {
    for (int64_t k = lane; k < d; k += 32) {
      float wv = static_cast<float>(static_cast<int>(w_row[k]) - 128);
#pragma unroll
      for (int m = 0; m < MStatic; ++m) {
        if (m < M_dyn) {
          acc[m] = fmaf(wv, load_f32(x, static_cast<int64_t>(m) * d + k), acc[m]);
        }
      }
    }
  }

  float sc = (lane == 0) ? __half2float(scales[r]) : 0.0f;
#pragma unroll
  for (int m = 0; m < MStatic; ++m) {
    if (m < M_dyn) {
      float a = acc[m];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        a += __shfl_xor_sync(0xFFFFFFFFu, a, off);
      }
      if (lane == 0) {
        store_f32(out, static_cast<int64_t>(m) * R + r, sc * a);
      }
    }
  }
}

// Small chunked dequant kernel for int8row_matmul when M > 8.
// Grid: (chunk_rows, ceil(d / 256)), Block: (256).
template <typename OutT>
__global__ void dequant_int8row_slice_kernel(
    const uint8_t* __restrict__ q_u8_slice,   // [chunk_rows, d]
    const __half* __restrict__ scales_slice,  // [chunk_rows]
    OutT* __restrict__ w_out,                 // [chunk_rows, d]
    int64_t chunk_rows,
    int64_t d) {
  int64_t r = blockIdx.x;
  int64_t col = static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
  if (r >= chunk_rows || col >= d) return;
  float sc = __half2float(scales_slice[r]);
  float qv = static_cast<float>(static_cast<int>(q_u8_slice[r * d + col]) - 128);
  store_f32(w_out, r * d + col, sc * qv);
}

// On-the-fly packedrow LM-head GEMV (M <= 8, 0 temp VRAM):
// 1 CTA (64 threads = 2 warps) per output vocab row r, processing full 256-value pieces
// and optional tail ring via decode_ring_step_general<CodeId>.
// Grid: (R), Block: (64).
template <int CodeId, int MStatic>
__global__ void packedrow_gemv_kernel(
    const void* __restrict__ x_ptr,       // [M, d] (f32/bf16/f16)
    int in_dtype_code,
    const uint32_t* __restrict__ streams, // [R, row_words]
    const __half* __restrict__ scales,    // [R]
    void* __restrict__ out_ptr,           // [M, R] (f32/bf16/f16)
    int out_dtype_code,
    int M_dyn,
    int64_t R,
    int64_t d,
    int64_t row_words,
    float unit) {
  using T = FitqCodeTraits<CodeId>;
  int64_t r = blockIdx.x;
  if (r >= R) return;

  int tid = threadIdx.x;  // 0..63
  const uint32_t* w_row = streams + r * row_words;

  float acc[MStatic];
#pragma unroll
  for (int m = 0; m < MStatic; ++m) acc[m] = 0.0f;

  int64_t n_full = d / 256;
  int rem = static_cast<int>(d % 256);

  // Full 256-value pieces: flatten across all (piece, step) so all 64 threads stay utilized
  // even for V=8 (kSteps=32) and V=16 (kSteps=16).
  int64_t total_full_steps = n_full * T::kSteps;
  for (int64_t step = tid; step < total_full_steps; step += 64) {
    int64_t p = step / T::kSteps;
    int t = static_cast<int>(step & (T::kSteps - 1));
    const uint32_t* pw = w_row + p * T::kW;
    uint8_t qv[16];
    decode_ring_step_general<CodeId>(pw, T::kSteps, t, qv);
    int64_t base_c = p * 256 + static_cast<int64_t>(t) * T::kV;
#pragma unroll
    for (int v = 0; v < T::kV; ++v) {
      float q_centered = static_cast<float>(qv[v]) - T::kCentre;
      int64_t col = base_c + v;
#pragma unroll
      for (int m = 0; m < MStatic; ++m) {
        if (m < M_dyn) {
          acc[m] = fmaf(q_centered,
                        load_f32_dyn(x_ptr, in_dtype_code, static_cast<int64_t>(m) * d + col),
                        acc[m]);
        }
      }
    }
  }

  // Optional tail ring
  if (rem > 0) {
    const uint32_t* tw = w_row + n_full * T::kW;
    int tail_steps = rem / T::kV;
    for (int t = tid; t < tail_steps; t += 64) {
      uint8_t qv[16];
      decode_ring_step_general<CodeId>(tw, tail_steps, t, qv);
      int64_t base_c = n_full * 256 + static_cast<int64_t>(t) * T::kV;
#pragma unroll
      for (int v = 0; v < T::kV; ++v) {
        float q_centered = static_cast<float>(qv[v]) - T::kCentre;
        int64_t col = base_c + v;
#pragma unroll
        for (int m = 0; m < MStatic; ++m) {
          if (m < M_dyn) {
            acc[m] = fmaf(q_centered,
                          load_f32_dyn(x_ptr, in_dtype_code, static_cast<int64_t>(m) * d + col),
                          acc[m]);
          }
        }
      }
    }
  }

  __shared__ float smem_w1[MStatic];
#pragma unroll
  for (int m = 0; m < MStatic; ++m) {
    float a = acc[m];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      a += __shfl_xor_sync(0xFFFFFFFFu, a, off);
    }
    acc[m] = a;
    if (tid == 32) {
      smem_w1[m] = a;
    }
  }
  __syncthreads();

  if (tid == 0) {
    float sc = __half2float(scales[r]);
#pragma unroll
    for (int m = 0; m < MStatic; ++m) {
      if (m < M_dyn) {
        float total = acc[m] + smem_w1[m];
        float val = (total * unit) * sc;
        store_f32_dyn(out_ptr, out_dtype_code, static_cast<int64_t>(m) * R + r, val);
      }
    }
  }
}

}  // namespace

torch::Tensor packed_gemv(
    const torch::Tensor& a_i8,
    const torch::Tensor& scale,
    const torch::Tensor& s_tok,
    const torch::Tensor& streams,
    const torch::Tensor& s_row,
    int64_t code_id,
    double unit,
    int64_t a8_block_size,
    c10::ScalarType out_dtype) {
  TORCH_CHECK(a_i8.is_cuda() && streams.is_cuda() && s_row.is_cuda(),
              "packed_gemv: inputs must be CUDA");
  auto a_c = a_i8.contiguous();
  auto sc_c = scale.contiguous();
  auto st_c = s_tok.contiguous();
  auto w_c = streams.contiguous();
  auto sr_c = s_row.contiguous();

  int64_t M = a_c.size(0);
  int64_t K = a_c.size(1);
  int64_t num_kt = w_c.size(0);
  int64_t num_nt = w_c.size(1);
  int64_t N = num_nt * 16;
  TORCH_CHECK(num_kt * 16 == K, "packed_gemv: K mismatch between a_i8 and streams");

  int64_t eff_a8 = (a8_block_size <= 0) ? K : a8_block_size;
  TORCH_CHECK((eff_a8 % 16) == 0 && (K % eff_a8) == 0,
              "packed_gemv: a8_block_size=", eff_a8, " must be multiple of 16 dividing K=", K);
  int num_kb = static_cast<int>(K / eff_a8);
  int kt_per_kb = static_cast<int>(eff_a8 / 16);

  auto opts = s_row.options();
  if (M == 0) {
    return torch::empty({0, N}, opts.dtype(out_dtype));
  }

  // If M > 8, process in chunks of 8 cleanly (Regime B MMA handles M > 8 in normal dispatch).
  if (M > kGemvMaxM) {
    auto out = torch::empty({M, N}, opts.dtype(out_dtype));
    for (int64_t m0 = 0; m0 < M; m0 += kGemvMaxM) {
      int64_t m1 = std::min<int64_t>(M, m0 + kGemvMaxM);
      auto sub = packed_gemv(
          a_c.slice(0, m0, m1),
          sc_c.slice(0, m0, m1),
          st_c.slice(0, m0, m1),
          w_c,
          sr_c,
          code_id,
          unit,
          a8_block_size,
          out_dtype);
      out.slice(0, m0, m1).copy_(sub);
    }
    return out;
  }

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  auto out = torch::empty({M, N}, opts.dtype(out_dtype));
  dim3 grid(static_cast<unsigned int>(num_nt), 1);
  dim3 block(128);
  float unit_f = static_cast<float>(unit);

  auto launch = [&](auto m_tag) {
    constexpr int kM = decltype(m_tag)::value;
    FITQ_DISPATCH_CODE(code_id, {
      if (out_dtype == torch::kFloat32) {
        packed_gemv_cta_splitk_kernel<kCode, kM, float><<<grid, block, 0, stream>>>(
            a_c.data_ptr<int8_t>(), sc_c.data_ptr<float>(), st_c.data_ptr<float>(),
            reinterpret_cast<const uint32_t*>(w_c.data_ptr()), sr_c.data_ptr<float>(),
            out.data_ptr<float>(),
            static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
            num_kb, kt_per_kb, unit_f);
      } else if (out_dtype == torch::kBFloat16) {
        packed_gemv_cta_splitk_kernel<kCode, kM, __nv_bfloat16><<<grid, block, 0, stream>>>(
            a_c.data_ptr<int8_t>(), sc_c.data_ptr<float>(), st_c.data_ptr<float>(),
            reinterpret_cast<const uint32_t*>(w_c.data_ptr()), sr_c.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
            num_kb, kt_per_kb, unit_f);
      } else if (out_dtype == torch::kFloat16) {
        packed_gemv_cta_splitk_kernel<kCode, kM, __half><<<grid, block, 0, stream>>>(
            a_c.data_ptr<int8_t>(), sc_c.data_ptr<float>(), st_c.data_ptr<float>(),
            reinterpret_cast<const uint32_t*>(w_c.data_ptr()), sr_c.data_ptr<float>(),
            reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
            static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
            num_kb, kt_per_kb, unit_f);
      } else {
        TORCH_CHECK(false, "packed_gemv: unsupported out_dtype ", out_dtype);
      }
    });
  };

  if (M == 1) launch(std::integral_constant<int, 1>{});
  else if (M <= 2) launch(std::integral_constant<int, 2>{});
  else if (M <= 4) launch(std::integral_constant<int, 4>{});
  else launch(std::integral_constant<int, 8>{});

  return out;
}

torch::Tensor packed_block_dots(
    const torch::Tensor& a_i8,
    const torch::Tensor& streams,
    int64_t code_id,
    int64_t a8_block_size) {
  auto a_c = a_i8.contiguous();
  auto w_c = streams.contiguous();
  int64_t M = a_c.size(0);
  int64_t K = a_c.size(1);
  int64_t num_nt = w_c.size(1);
  int64_t N = num_nt * 16;
  int64_t eff_a8 = (a8_block_size <= 0) ? K : a8_block_size;
  int num_kb = static_cast<int>(K / eff_a8);
  int kt_per_kb = static_cast<int>(eff_a8 / 16);

  auto out = torch::empty({M, N, num_kb}, a_c.options().dtype(torch::kInt32));
  if (M == 0) return out;

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  dim3 grid(static_cast<unsigned int>(M), static_cast<unsigned int>(num_nt), static_cast<unsigned int>(num_kb));
  FITQ_DISPATCH_CODE(code_id, {
    packed_block_dots_kernel<kCode><<<grid, 16, 0, stream>>>(
        a_c.data_ptr<int8_t>(),
        reinterpret_cast<const uint32_t*>(w_c.data_ptr()),
        out.data_ptr<int32_t>(),
        static_cast<int>(M),
        static_cast<int>(N),
        static_cast<int>(K),
        num_kb,
        kt_per_kb);
  });
  return out;
}

torch::Tensor dequant_packed_weight(
    const torch::Tensor& streams,
    const torch::Tensor& s_row,
    int64_t code_id,
    double unit) {
  auto w_c = streams.contiguous();
  auto sr_c = s_row.contiguous();
  int64_t num_kt = w_c.size(0);
  int64_t num_nt = w_c.size(1);
  int64_t N = num_nt * 16;
  int64_t K = num_kt * 16;

  auto w_out = torch::empty({N, K}, sr_c.options().dtype(torch::kFloat32));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  dim3 grid(static_cast<unsigned int>(num_nt), static_cast<unsigned int>(num_kt));
  FITQ_DISPATCH_CODE(code_id, {
    dequant_packed_weight_u_kernel<kCode><<<grid, 16, 0, stream>>>(
        reinterpret_cast<const uint32_t*>(w_c.data_ptr()),
        sr_c.data_ptr<float>(),
        w_out.data_ptr<float>(),
        static_cast<int>(N),
        static_cast<int>(K),
        static_cast<float>(unit));
  });
  return w_out;
}

torch::Tensor packed_a16_matmul(
    const torch::Tensor& x,
    const torch::Tensor& streams,
    const torch::Tensor& s_row,
    int64_t code_id,
    double unit,
    c10::ScalarType out_dtype) {
  // Unrotated projections (rot_in == 1) execute in A16 (no dynamic A8).
  auto w_f32 = dequant_packed_weight(streams, s_row, code_id, unit);
  auto x_f32 = (x.scalar_type() == torch::kFloat32) ? x : x.to(torch::kFloat32);
  auto y_f32 = torch::matmul(x_f32, w_f32.t());
  return (out_dtype == torch::kFloat32) ? y_f32 : y_f32.to(out_dtype);
}

torch::Tensor plain8_a8_matmul(
    const torch::Tensor& a_i8,
    const torch::Tensor& scale,
    const torch::Tensor& q_u8,
    const torch::Tensor& s_row,
    int64_t a8_block_size,
    c10::ScalarType out_dtype) {
  auto a_c = a_i8.contiguous();
  auto sc_c = scale.contiguous();
  auto w_c = q_u8.contiguous();
  auto sr_c = s_row.contiguous();
  int64_t M = a_c.size(0);
  int64_t K = a_c.size(1);
  int64_t N = w_c.size(0);
  int64_t eff_a8 = (a8_block_size <= 0) ? K : a8_block_size;
  int num_kb = static_cast<int>(K / eff_a8);

  auto out = torch::empty({M, N}, sr_c.options().dtype(out_dtype));
  if (M == 0) return out;

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  constexpr int kWarpsPerBlock = 4;
  dim3 grid(static_cast<unsigned int>(M), static_cast<unsigned int>((N + kWarpsPerBlock - 1) / kWarpsPerBlock));
  dim3 block(kWarpsPerBlock * 32);

  if (out_dtype == torch::kFloat32) {
    plain8_a8_kernel<float><<<grid, block, 0, stream>>>(
        a_c.data_ptr<int8_t>(), sc_c.data_ptr<float>(), w_c.data_ptr<uint8_t>(),
        sr_c.data_ptr<float>(), out.data_ptr<float>(),
        static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), num_kb, static_cast<int>(eff_a8));
  } else if (out_dtype == torch::kBFloat16) {
    plain8_a8_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
        a_c.data_ptr<int8_t>(), sc_c.data_ptr<float>(), w_c.data_ptr<uint8_t>(),
        sr_c.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), num_kb, static_cast<int>(eff_a8));
  } else if (out_dtype == torch::kFloat16) {
    plain8_a8_kernel<__half><<<grid, block, 0, stream>>>(
        a_c.data_ptr<int8_t>(), sc_c.data_ptr<float>(), w_c.data_ptr<uint8_t>(),
        sr_c.data_ptr<float>(), reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
        static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), num_kb, static_cast<int>(eff_a8));
  } else {
    TORCH_CHECK(false, "plain8_a8_matmul: unsupported out_dtype ", out_dtype);
  }
  return out;
}

torch::Tensor plain8_a16_matmul(
    const torch::Tensor& x,
    const torch::Tensor& q_u8,
    const torch::Tensor& s_row,
    c10::ScalarType out_dtype) {
  auto x_c = x.contiguous();
  auto w_c = q_u8.contiguous();
  auto sr_c = s_row.contiguous();
  int64_t M = x_c.size(0);
  int64_t K = x_c.size(1);
  int64_t N = w_c.size(0);

  auto out = torch::empty({M, N}, sr_c.options().dtype(out_dtype));
  if (M == 0) return out;

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  constexpr int kWarpsPerBlock = 4;
  dim3 grid(static_cast<unsigned int>(M), static_cast<unsigned int>((N + kWarpsPerBlock - 1) / kWarpsPerBlock));
  dim3 block(kWarpsPerBlock * 32);

  auto launch = [&](auto* x_ptr, auto* o_ptr) {
    using InT = std::remove_const_t<std::remove_pointer_t<decltype(x_ptr)>>;
    using OutT = std::remove_pointer_t<decltype(o_ptr)>;
    plain8_a16_kernel<InT, OutT><<<grid, block, 0, stream>>>(
        x_ptr, w_c.data_ptr<uint8_t>(), sr_c.data_ptr<float>(), o_ptr,
        static_cast<int>(M), static_cast<int>(N), static_cast<int>(K));
  };

  auto dispatch_out = [&](auto* x_ptr) {
    if (out_dtype == torch::kFloat32) launch(x_ptr, out.data_ptr<float>());
    else if (out_dtype == torch::kBFloat16) launch(x_ptr, reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()));
    else if (out_dtype == torch::kFloat16) launch(x_ptr, reinterpret_cast<__half*>(out.data_ptr<at::Half>()));
    else TORCH_CHECK(false, "plain8_a16_matmul: unsupported out_dtype");
  };

  if (x_c.scalar_type() == torch::kFloat32) dispatch_out(x_c.data_ptr<float>());
  else if (x_c.scalar_type() == torch::kBFloat16) dispatch_out(reinterpret_cast<const __nv_bfloat16*>(x_c.data_ptr<at::BFloat16>()));
  else if (x_c.scalar_type() == torch::kFloat16) dispatch_out(reinterpret_cast<const __half*>(x_c.data_ptr<at::Half>()));
  else TORCH_CHECK(false, "plain8_a16_matmul: unsupported x dtype");

  return out;
}

torch::Tensor embedding_int8row(
    const torch::Tensor& indices,
    const torch::Tensor& q_u8,
    const torch::Tensor& scales,
    c10::ScalarType out_dtype) {
  auto idx_flat = indices.to(torch::kInt64).contiguous().view({-1});
  auto w_c = q_u8.contiguous();
  auto sc_c = scales.to(torch::kFloat16).contiguous();
  int64_t num_tokens = idx_flat.numel();
  int64_t R = w_c.size(0);
  int64_t d = w_c.size(1);

  auto out_flat = torch::empty({num_tokens, d}, w_c.options().dtype(out_dtype));
  if (num_tokens > 0) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    dim3 grid(static_cast<unsigned int>(num_tokens), static_cast<unsigned int>((d + 255) / 256));
    if (out_dtype == torch::kFloat32) {
      embedding_int8row_kernel<float><<<grid, 256, 0, stream>>>(
          idx_flat.data_ptr<int64_t>(), w_c.data_ptr<uint8_t>(),
          reinterpret_cast<const __half*>(sc_c.data_ptr<at::Half>()),
          out_flat.data_ptr<float>(), num_tokens, R, d);
    } else if (out_dtype == torch::kBFloat16) {
      embedding_int8row_kernel<__nv_bfloat16><<<grid, 256, 0, stream>>>(
          idx_flat.data_ptr<int64_t>(), w_c.data_ptr<uint8_t>(),
          reinterpret_cast<const __half*>(sc_c.data_ptr<at::Half>()),
          reinterpret_cast<__nv_bfloat16*>(out_flat.data_ptr<at::BFloat16>()), num_tokens, R, d);
    } else if (out_dtype == torch::kFloat16) {
      embedding_int8row_kernel<__half><<<grid, 256, 0, stream>>>(
          idx_flat.data_ptr<int64_t>(), w_c.data_ptr<uint8_t>(),
          reinterpret_cast<const __half*>(sc_c.data_ptr<at::Half>()),
          reinterpret_cast<__half*>(out_flat.data_ptr<at::Half>()), num_tokens, R, d);
    } else {
      TORCH_CHECK(false, "embedding_int8row: unsupported out_dtype");
    }
  }
  auto out_shape = indices.sizes().vec();
  out_shape.push_back(d);
  return out_flat.view(out_shape);
}

torch::Tensor embedding_packedrow(
    const torch::Tensor& indices,
    const torch::Tensor& streams,
    const torch::Tensor& scales,
    int64_t d,
    int64_t code_id,
    double unit,
    c10::ScalarType out_dtype) {
  auto idx_flat = indices.to(torch::kInt64).contiguous().view({-1});
  auto w_c = streams.contiguous();
  auto sc_c = scales.to(torch::kFloat16).contiguous();
  int64_t num_tokens = idx_flat.numel();
  int64_t R = w_c.size(0);
  int64_t rw = w_c.size(1);

  auto out_flat = torch::empty({num_tokens, d}, w_c.options().dtype(out_dtype));
  if (num_tokens > 0) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    float unit_f = static_cast<float>(unit);
    FITQ_DISPATCH_CODE(code_id, {
      if (out_dtype == torch::kFloat32) {
        packedrow_rows_kernel<kCode, float><<<static_cast<unsigned int>(num_tokens), 64, 0, stream>>>(
            idx_flat.data_ptr<int64_t>(), reinterpret_cast<const uint32_t*>(w_c.data_ptr()),
            reinterpret_cast<const __half*>(sc_c.data_ptr<at::Half>()),
            out_flat.data_ptr<float>(), num_tokens, R, d, rw, unit_f);
      } else if (out_dtype == torch::kBFloat16) {
        packedrow_rows_kernel<kCode, __nv_bfloat16><<<static_cast<unsigned int>(num_tokens), 64, 0, stream>>>(
            idx_flat.data_ptr<int64_t>(), reinterpret_cast<const uint32_t*>(w_c.data_ptr()),
            reinterpret_cast<const __half*>(sc_c.data_ptr<at::Half>()),
            reinterpret_cast<__nv_bfloat16*>(out_flat.data_ptr<at::BFloat16>()), num_tokens, R, d, rw, unit_f);
      } else if (out_dtype == torch::kFloat16) {
        packedrow_rows_kernel<kCode, __half><<<static_cast<unsigned int>(num_tokens), 64, 0, stream>>>(
            idx_flat.data_ptr<int64_t>(), reinterpret_cast<const uint32_t*>(w_c.data_ptr()),
            reinterpret_cast<const __half*>(sc_c.data_ptr<at::Half>()),
            reinterpret_cast<__half*>(out_flat.data_ptr<at::Half>()), num_tokens, R, d, rw, unit_f);
      } else {
        TORCH_CHECK(false, "embedding_packedrow: unsupported out_dtype");
      }
    });
  }
  auto out_shape = indices.sizes().vec();
  out_shape.push_back(d);
  return out_flat.view(out_shape);
}

torch::Tensor dequant_packedrow(
    const torch::Tensor& streams,
    const torch::Tensor& scales,
    int64_t d,
    int64_t code_id,
    double unit,
    c10::ScalarType out_dtype) {
  auto w_c = streams.contiguous();
  auto sc_c = scales.to(torch::kFloat16).contiguous();
  int64_t R = w_c.size(0);
  int64_t rw = w_c.size(1);

  auto out = torch::empty({R, d}, w_c.options().dtype(out_dtype));
  if (R > 0) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    float unit_f = static_cast<float>(unit);
    FITQ_DISPATCH_CODE(code_id, {
      if (out_dtype == torch::kFloat32) {
        packedrow_rows_kernel<kCode, float><<<static_cast<unsigned int>(R), 64, 0, stream>>>(
            nullptr, reinterpret_cast<const uint32_t*>(w_c.data_ptr()),
            reinterpret_cast<const __half*>(sc_c.data_ptr<at::Half>()),
            out.data_ptr<float>(), R, R, d, rw, unit_f);
      } else if (out_dtype == torch::kBFloat16) {
        packedrow_rows_kernel<kCode, __nv_bfloat16><<<static_cast<unsigned int>(R), 64, 0, stream>>>(
            nullptr, reinterpret_cast<const uint32_t*>(w_c.data_ptr()),
            reinterpret_cast<const __half*>(sc_c.data_ptr<at::Half>()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), R, R, d, rw, unit_f);
      } else if (out_dtype == torch::kFloat16) {
        packedrow_rows_kernel<kCode, __half><<<static_cast<unsigned int>(R), 64, 0, stream>>>(
            nullptr, reinterpret_cast<const uint32_t*>(w_c.data_ptr()),
            reinterpret_cast<const __half*>(sc_c.data_ptr<at::Half>()),
            reinterpret_cast<__half*>(out.data_ptr<at::Half>()), R, R, d, rw, unit_f);
      } else {
        TORCH_CHECK(false, "dequant_packedrow: unsupported out_dtype");
      }
    });
  }
  return out;
}

torch::Tensor int8row_matmul(
    const torch::Tensor& x,
    const torch::Tensor& q_u8,
    const torch::Tensor& scales,
    c10::ScalarType out_dtype) {
  TORCH_CHECK(x.is_cuda() && q_u8.is_cuda() && scales.is_cuda(),
              "int8row_matmul: inputs must be CUDA");
  TORCH_CHECK(x.dim() == 2 && q_u8.dim() == 2,
              "int8row_matmul: x must be [M, d] and q_u8 must be [R, d]");
  auto x_c = x.contiguous();
  auto w_c = q_u8.contiguous();
  auto sc_c = scales.to(torch::kFloat16).contiguous();
  TORCH_CHECK(w_c.scalar_type() == torch::kUInt8, "int8row_matmul: q_u8 must be uint8");

  int64_t M = x_c.size(0);
  int64_t d = x_c.size(1);
  int64_t R = w_c.size(0);
  TORCH_CHECK(w_c.size(1) == d, "int8row_matmul: d mismatch between x (", d, ") and q_u8 (", w_c.size(1), ")");
  TORCH_CHECK(sc_c.numel() == R, "int8row_matmul: scales size must match R=", R);

  auto out = torch::empty({M, R}, x_c.options().dtype(out_dtype));
  if (M == 0 || R == 0) return out;

  c10::cuda::CUDAGuard device_guard(x_c.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  if (M <= kGemvMaxM) {
    constexpr int kWarpsPerBlock = 4;
    dim3 grid(static_cast<unsigned int>((R + kWarpsPerBlock - 1) / kWarpsPerBlock));
    dim3 block(kWarpsPerBlock * 32);

    auto launch_m = [&](auto* x_ptr, auto* o_ptr, auto m_tag) {
      using InT = std::remove_const_t<std::remove_pointer_t<decltype(x_ptr)>>;
      using OutT = std::remove_pointer_t<decltype(o_ptr)>;
      constexpr int kM = decltype(m_tag)::value;
      int8row_gemv_kernel<InT, OutT, kM><<<grid, block, 0, stream>>>(
          x_ptr, w_c.data_ptr<uint8_t>(),
          reinterpret_cast<const __half*>(sc_c.data_ptr<at::Half>()),
          o_ptr, static_cast<int>(M), R, d);
    };

    auto dispatch_m = [&](auto* x_ptr, auto* o_ptr) {
      if (M == 1) launch_m(x_ptr, o_ptr, std::integral_constant<int, 1>{});
      else if (M <= 2) launch_m(x_ptr, o_ptr, std::integral_constant<int, 2>{});
      else if (M <= 4) launch_m(x_ptr, o_ptr, std::integral_constant<int, 4>{});
      else launch_m(x_ptr, o_ptr, std::integral_constant<int, 8>{});
    };

    auto dispatch_out = [&](auto* x_ptr) {
      if (out_dtype == torch::kFloat32) dispatch_m(x_ptr, out.data_ptr<float>());
      else if (out_dtype == torch::kBFloat16) dispatch_m(x_ptr, reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()));
      else if (out_dtype == torch::kFloat16) dispatch_m(x_ptr, reinterpret_cast<__half*>(out.data_ptr<at::Half>()));
      else TORCH_CHECK(false, "int8row_matmul: unsupported out_dtype ", out_dtype);
    };

    if (x_c.scalar_type() == torch::kFloat32) dispatch_out(x_c.data_ptr<float>());
    else if (x_c.scalar_type() == torch::kBFloat16) dispatch_out(reinterpret_cast<const __nv_bfloat16*>(x_c.data_ptr<at::BFloat16>()));
    else if (x_c.scalar_type() == torch::kFloat16) dispatch_out(reinterpret_cast<const __half*>(x_c.data_ptr<at::Half>()));
    else TORCH_CHECK(false, "int8row_matmul: unsupported x dtype ", x_c.scalar_type());
    return out;
  }

  // M > 8: chunked vocab dequant + cuBLAS GEMM (peak temp VRAM <= ~56 MB even for 130K vocab).
  constexpr int64_t kChunkR = 4096;
  c10::ScalarType compute_dtype =
      (out_dtype == torch::kFloat32) ? torch::kFloat32 : x_c.scalar_type();
  auto x_mat = (x_c.scalar_type() == compute_dtype) ? x_c : x_c.to(compute_dtype);
  int64_t max_chunk = std::min<int64_t>(kChunkR, R);
  auto w_buf = torch::empty({max_chunk, d}, x_c.options().dtype(compute_dtype));

  const uint8_t* q_ptr = w_c.data_ptr<uint8_t>();
  const __half* sc_ptr = reinterpret_cast<const __half*>(sc_c.data_ptr<at::Half>());
  unsigned int grid_y = static_cast<unsigned int>((d + 255) / 256);

  for (int64_t r0 = 0; r0 < R; r0 += kChunkR) {
    int64_t r1 = std::min<int64_t>(R, r0 + kChunkR);
    int64_t chunk = r1 - r0;
    auto w_slice = w_buf.slice(0, 0, chunk);
    dim3 dgrid(static_cast<unsigned int>(chunk), grid_y);
    if (compute_dtype == torch::kFloat32) {
      dequant_int8row_slice_kernel<float><<<dgrid, 256, 0, stream>>>(
          q_ptr + r0 * d, sc_ptr + r0, w_slice.data_ptr<float>(), chunk, d);
    } else if (compute_dtype == torch::kBFloat16) {
      dequant_int8row_slice_kernel<__nv_bfloat16><<<dgrid, 256, 0, stream>>>(
          q_ptr + r0 * d, sc_ptr + r0,
          reinterpret_cast<__nv_bfloat16*>(w_slice.data_ptr<at::BFloat16>()), chunk, d);
    } else if (compute_dtype == torch::kFloat16) {
      dequant_int8row_slice_kernel<__half><<<dgrid, 256, 0, stream>>>(
          q_ptr + r0 * d, sc_ptr + r0,
          reinterpret_cast<__half*>(w_slice.data_ptr<at::Half>()), chunk, d);
    } else {
      TORCH_CHECK(false, "int8row_matmul: unsupported compute dtype ", compute_dtype);
    }

    auto y_chunk = torch::mm(x_mat, w_slice.t());
    if (y_chunk.scalar_type() != out_dtype) {
      y_chunk = y_chunk.to(out_dtype);
    }
    out.slice(1, r0, r1).copy_(y_chunk);
  }
  return out;
}

torch::Tensor packedrow_matmul(
    const torch::Tensor& x,
    const torch::Tensor& streams,
    const torch::Tensor& scales,
    int64_t d,
    int64_t code_id,
    double unit,
    c10::ScalarType out_dtype) {
  TORCH_CHECK(x.is_cuda() && streams.is_cuda() && scales.is_cuda(),
              "packedrow_matmul: inputs must be CUDA");
  TORCH_CHECK(x.dim() == 2 && streams.dim() == 2,
              "packedrow_matmul: x must be [M, d] and streams must be [R, row_words]");
  auto x_c = x.contiguous();
  auto w_c = streams.contiguous();
  auto sc_c = scales.to(torch::kFloat16).contiguous();
  TORCH_CHECK(w_c.element_size() == 4, "packedrow_matmul: streams must be 32-bit (u32/i32)");

  int64_t M = x_c.size(0);
  int64_t R = w_c.size(0);
  int64_t rw = w_c.size(1);
  TORCH_CHECK(x_c.size(1) == d, "packedrow_matmul: x.size(1)=", x_c.size(1), " != d=", d);
  TORCH_CHECK(sc_c.numel() == R, "packedrow_matmul: scales size must match R=", R);

  auto out = torch::empty({M, R}, x_c.options().dtype(out_dtype));
  if (M == 0 || R == 0) return out;

  c10::cuda::CUDAGuard device_guard(x_c.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  if (M <= kGemvMaxM) {
    int in_dt = scalar_type_to_code(x_c.scalar_type());
    int out_dt = scalar_type_to_code(out_dtype);
    float unit_f = static_cast<float>(unit);

    auto launch = [&](auto m_tag) {
      constexpr int kM = decltype(m_tag)::value;
      FITQ_DISPATCH_CODE(code_id, {
        TORCH_CHECK((d % FitqCodeTraits<kCode>::kV) == 0,
                    "packedrow_matmul: d=", d, " not divisible by V=", FitqCodeTraits<kCode>::kV);
        packedrow_gemv_kernel<kCode, kM><<<static_cast<unsigned int>(R), 64, 0, stream>>>(
            x_c.data_ptr(), in_dt,
            reinterpret_cast<const uint32_t*>(w_c.data_ptr()),
            reinterpret_cast<const __half*>(sc_c.data_ptr<at::Half>()),
            out.data_ptr(), out_dt,
            static_cast<int>(M), R, d, rw, unit_f);
      });
    };

    if (M == 1) launch(std::integral_constant<int, 1>{});
    else if (M <= 2) launch(std::integral_constant<int, 2>{});
    else if (M <= 4) launch(std::integral_constant<int, 4>{});
    else launch(std::integral_constant<int, 8>{});
    return out;
  }

  // M > 8: chunked vocab dequant + cuBLAS GEMM (peak temp VRAM <= ~56 MB even for 130K vocab).
  constexpr int64_t kChunkR = 4096;
  c10::ScalarType compute_dtype =
      (out_dtype == torch::kFloat32) ? torch::kFloat32 : x_c.scalar_type();
  auto x_mat = (x_c.scalar_type() == compute_dtype) ? x_c : x_c.to(compute_dtype);

  for (int64_t r0 = 0; r0 < R; r0 += kChunkR) {
    int64_t r1 = std::min<int64_t>(R, r0 + kChunkR);
    auto w_chunk = dequant_packedrow(
        w_c.slice(0, r0, r1), sc_c.slice(0, r0, r1), d, code_id, unit, compute_dtype);
    auto y_chunk = torch::mm(x_mat, w_chunk.t());
    if (y_chunk.scalar_type() != out_dtype) {
      y_chunk = y_chunk.to(out_dtype);
    }
    out.slice(1, r0, r1).copy_(y_chunk);
  }
  return out;
}

}  // namespace vllm_fitq
