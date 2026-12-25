// SPDX-License-Identifier: Apache-2.0
// Clean-room FITQ 2.0 Grouped MoE Kernels (uniform, mixed-code, unrotated A16, plain8 A8/A16).
// Consumes vLLM moe_align_block_size tensors with native padded-slot skip,
// zero host sync, and 100% CUDA Graph compatibility.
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

__device__ __forceinline__ float load_moe_f32(const float* p, int64_t i) { return p[i]; }
__device__ __forceinline__ float load_moe_f32(const __half* p, int64_t i) { return __half2float(p[i]); }
__device__ __forceinline__ float load_moe_f32(const __nv_bfloat16* p, int64_t i) { return __bfloat162float(p[i]); }

__device__ __forceinline__ void store_moe(float* p, int64_t i, float v) { p[i] = v; }
__device__ __forceinline__ void store_moe(__half* p, int64_t i, float v) { p[i] = __float2half_rn(v); }
__device__ __forceinline__ void store_moe(__nv_bfloat16* p, int64_t i, float v) { p[i] = __float2bfloat16_rn(v); }

__device__ __forceinline__ float load_moe_f32_dyn(const void* p, int dtype_code, int64_t i) {
  if (dtype_code == 1) return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(p)[i]);
  if (dtype_code == 2) return __half2float(reinterpret_cast<const __half*>(p)[i]);
  return reinterpret_cast<const float*>(p)[i];
}

__device__ __forceinline__ void store_moe_dyn(void* p, int dtype_code, int64_t i, float v) {
  if (dtype_code == 1) {
    reinterpret_cast<__nv_bfloat16*>(p)[i] = __float2bfloat16_rn(v);
  } else if (dtype_code == 2) {
    reinterpret_cast<__half*>(p)[i] = __float2half_rn(v);
  } else {
    reinterpret_cast<float*>(p)[i] = v;
  }
}

int moe_dtype_to_code(c10::ScalarType dt) {
  if (dt == torch::kFloat32) return 0;
  if (dt == torch::kBFloat16) return 1;
  if (dt == torch::kFloat16) return 2;
  TORCH_CHECK(false, "Unsupported MoE float dtype: ", dt);
}

__device__ __forceinline__ void moe_mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, "
      "{%4, %5, %6, %7}, "
      "{%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__)
#error "vllm-fitq MMA kernels require sm_80 or newer (__CUDA_ARCH__ >= 800)"
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// Decode-oriented and general fallback grouped MoE dp4a kernel (supports ANY block_size in
// chunks of 16 tokens, both uniform 4D and mixed-code flat streams).
// Grid: (num_blocks_max * num_n_ctas), Block: (64)
template <int CodeId, typename OutT>
__global__ void moe_packed_gemv_kernel(
    const int8_t* __restrict__ a_i8,                       // [A_rows, K]
    const float* __restrict__ scale,                       // [A_rows, num_kb]
    const float* __restrict__ s_tok,                       // [A_rows]
    const uint32_t* __restrict__ streams,                  // 4D [E, K/16, N/16, W] or 1D flat
    const int64_t* __restrict__ expert_stream_offsets,     // optional [E] u32 offsets
    const int32_t* __restrict__ expert_code_ids,           // optional [E] code ids
    const float* __restrict__ s_row,                       // [E, N]
    const int32_t* __restrict__ sorted_token_ids,          // [num_blocks_max * block_size]
    const int32_t* __restrict__ expert_ids,                // [num_blocks_max]
    const int32_t* __restrict__ num_tokens_post_padded,    // [1]
    const float* __restrict__ topk_weights,                // optional [num_valid_slots]
    OutT* __restrict__ out,                                // [num_valid_slots, N]
    int E,
    int N,
    int K,
    int num_kb,
    int kt_per_kb,
    int num_valid_slots,
    int a_row_div,
    int block_size,
    int num_n_ctas,
    float unit) {
  using T = FitqCodeTraits<CodeId>;

  int64_t cta_id = static_cast<int64_t>(blockIdx.x);
  int bid_m = static_cast<int>(cta_id / num_n_ctas);
  int bid_n = static_cast<int>(cta_id - static_cast<int64_t>(bid_m) * num_n_ctas);

  int total_padded = num_tokens_post_padded[0];
  int m_base = bid_m * block_size;
  if (m_base >= total_padded) return;

  int expert_id = expert_ids[bid_m];
  if (expert_id < 0 || expert_id >= E) return;
  if (expert_code_ids != nullptr && expert_code_ids[expert_id] != CodeId) return;

  int tid = threadIdx.x;  // 0..63
  int grp = tid >> 4;     // 0..3
  int r = tid & 15;       // 0..15

  int num_nt = N >> 4;
  int nt = bid_n * 4 + grp;
  bool active_nt = (nt < num_nt);
  int n_row = (nt << 4) + r;

  __shared__ int32_t s_slots[16];
  __shared__ int32_t s_arows[16];
  __shared__ int s_valid_cnt;
  __shared__ uint32_t smem_tile[4][48];

  uint32_t* my_tile = smem_tile[grp];

  int64_t num_kt = K >> 4;
  int64_t kt_stride = static_cast<int64_t>(num_nt) * T::kW;
  const uint32_t* exp_streams =
      (expert_stream_offsets != nullptr)
          ? (streams + expert_stream_offsets[expert_id])
          : (streams + static_cast<int64_t>(expert_id) * num_kt * kt_stride);
  const float* exp_srow = s_row + static_cast<int64_t>(expert_id) * N;
  const uint32_t* a_u32 = reinterpret_cast<const uint32_t*>(a_i8);
  int k_u32_stride = K >> 2;
  float rs = active_nt ? (exp_srow[n_row] * unit) : 0.0f;

  for (int sub_m = 0; sub_m < block_size; sub_m += 16) {
    if (tid == 0) {
      int cnt = 0;
      int end_i = sub_m + 16;
      if (end_i > block_size) end_i = block_size;
      for (int i = sub_m; i < end_i; ++i) {
        int32_t slot = sorted_token_ids[m_base + i];
        if (slot >= 0 && slot < num_valid_slots) {
          s_slots[cnt] = slot;
          s_arows[cnt] = (a_row_div > 1) ? (slot / a_row_div) : slot;
          ++cnt;
        }
      }
      s_valid_cnt = cnt;
    }
    __syncthreads();

    int valid_cnt = s_valid_cnt;
    if (valid_cnt == 0) {
      __syncthreads();
      continue;
    }

    float acc_f[16];
    for (int i = 0; i < valid_cnt; ++i) acc_f[i] = 0.0f;

    for (int kb = 0; kb < num_kb; ++kb) {
      int32_t blk_acc[16];
      for (int i = 0; i < valid_cnt; ++i) blk_acc[i] = 0;

      int kt_base = kb * kt_per_kb;
      for (int sub = 0; sub < kt_per_kb; ++sub) {
        int kt = kt_base + sub;
        if (active_nt) {
          const uint32_t* tile_src =
              exp_streams + static_cast<int64_t>(kt) * kt_stride + static_cast<int64_t>(nt) * T::kW;
#pragma unroll
          for (int i = r; i < T::kW; i += 16) my_tile[i] = tile_src[i];
        }
        __syncwarp();

        if (active_nt) {
          uint32_t q4[4];
          decode_tile_row<CodeId, true>(my_tile, r, q4);

          int a_k_off = kt << 2;
          for (int i = 0; i < valid_cnt; ++i) {
            const uint32_t* ap = a_u32 + static_cast<int64_t>(s_arows[i]) * k_u32_stride + a_k_off;
            int32_t d = blk_acc[i];
            d = __dp4a(static_cast<int>(q4[0]), static_cast<int>(ap[0]), d);
            d = __dp4a(static_cast<int>(q4[1]), static_cast<int>(ap[1]), d);
            d = __dp4a(static_cast<int>(q4[2]), static_cast<int>(ap[2]), d);
            d = __dp4a(static_cast<int>(q4[3]), static_cast<int>(ap[3]), d);
            blk_acc[i] = d;
          }
        }
        __syncwarp();
      }

      if (active_nt) {
        for (int i = 0; i < valid_cnt; ++i) {
          float sc = scale[static_cast<int64_t>(s_arows[i]) * num_kb + kb];
          acc_f[i] = fmaf(static_cast<float>(blk_acc[i]), sc, acc_f[i]);
        }
      }
    }

    if (active_nt) {
      for (int i = 0; i < valid_cnt; ++i) {
        int32_t slot = s_slots[i];
        int32_t arow = s_arows[i];
        float val = rs * fmaf(-T::kCentreEff, s_tok[arow], acc_f[i]);
        if (topk_weights != nullptr) {
          val *= topk_weights[slot];
        }
        store_moe(out, static_cast<int64_t>(slot) * N + n_row, val);
      }
    }
    __syncthreads();
  }
}

// Prefill-oriented grouped MoE INT8 Tensor Core kernel (block_size == 64):
// Supports both uniform 4D and mixed-code flat streams.
// Grid: (num_blocks_max * num_n_ctas), Block: (128).
template <int CodeId, typename OutT>
__global__ void moe_packed_gemm_mma64_kernel(
    const int8_t* __restrict__ a_i8,
    const float* __restrict__ scale,
    const float* __restrict__ s_tok,
    const uint32_t* __restrict__ streams,
    const int64_t* __restrict__ expert_stream_offsets,
    const int32_t* __restrict__ expert_code_ids,
    const float* __restrict__ s_row,
    const int32_t* __restrict__ sorted_token_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_tokens_post_padded,
    const float* __restrict__ topk_weights,
    OutT* __restrict__ out,
    int E,
    int N,
    int K,
    int num_kb,
    int k32_per_kb,
    int num_valid_slots,
    int a_row_div,
    int num_n_ctas,
    float unit) {
  using T = FitqCodeTraits<CodeId>;

  int64_t cta_id = static_cast<int64_t>(blockIdx.x);
  int bid_m = static_cast<int>(cta_id / num_n_ctas);
  int bid_n = static_cast<int>(cta_id - static_cast<int64_t>(bid_m) * num_n_ctas);

  if (bid_m * 64 >= num_tokens_post_padded[0]) return;
  int expert_id = expert_ids[bid_m];
  if (expert_id < 0 || expert_id >= E) return;
  if (expert_code_ids != nullptr && expert_code_ids[expert_id] != CodeId) return;

  constexpr int kBM = 64;
  constexpr int kBN = 64;
  constexpr int kSmStride = 9;

  __shared__ int32_t s_slots[kBM];
  __shared__ int32_t s_arows[kBM];
  __shared__ uint32_t smem_A[kBM][kSmStride];
  __shared__ uint32_t smem_B[kBN][kSmStride];
  __shared__ uint32_t smem_W[4][2][48];

  int tid = threadIdx.x;
  int warp_id = tid >> 5;
  int lane = tid & 31;
  int gid = lane >> 2;
  int tid4 = lane & 3;

  if (tid < kBM) {
    int32_t slot = sorted_token_ids[bid_m * kBM + tid];
    if (slot >= 0 && slot < num_valid_slots) {
      s_slots[tid] = slot;
      s_arows[tid] = (a_row_div > 1) ? (slot / a_row_div) : slot;
    } else {
      s_slots[tid] = -1;
      s_arows[tid] = -1;
    }
  }
  __syncthreads();

  int block_n = bid_n * kBN;
  int nt_base = block_n >> 4;
  int num_nt = N >> 4;
  int warp_m = (warp_id >> 1) * 32;
  int warp_n = (warp_id & 1) * 32;

  float acc_f[2][4][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      acc_f[mi][ni][0] = 0.0f;
      acc_f[mi][ni][1] = 0.0f;
      acc_f[mi][ni][2] = 0.0f;
      acc_f[mi][ni][3] = 0.0f;
    }
  }

  int64_t num_kt = K >> 4;
  int64_t kt_stride = static_cast<int64_t>(num_nt) * T::kW;
  const uint32_t* exp_streams =
      (expert_stream_offsets != nullptr)
          ? (streams + expert_stream_offsets[expert_id])
          : (streams + static_cast<int64_t>(expert_id) * num_kt * kt_stride);
  const float* exp_srow = s_row + static_cast<int64_t>(expert_id) * N;
  const uint32_t* a_u32 = reinterpret_cast<const uint32_t*>(a_i8);
  int k_u32_stride = K >> 2;

  int my_nt = nt_base + warp_id;
  int half_id = lane >> 4;
  int tile_r = lane & 15;

  for (int kb = 0; kb < num_kb; ++kb) {
    int32_t acc_i[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        acc_i[mi][ni][0] = 0;
        acc_i[mi][ni][1] = 0;
        acc_i[mi][ni][2] = 0;
        acc_i[mi][ni][3] = 0;
      }
    }

    int kt_kb_base = kb * (k32_per_kb * 2);
    for (int ks = 0; ks < k32_per_kb; ++ks) {
      int kt0 = kt_kb_base + ks * 2;
      int k_u32_off = kt0 << 2;

      // Gather A rows via s_arows (zero-fill padded -1 slots).
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        int elem = tid + u * 128;
        int am = elem >> 3;
        int ak = elem & 7;
        int arow = s_arows[am];
        smem_A[am][ak] = (arow >= 0) ? a_u32[static_cast<int64_t>(arow) * k_u32_stride + k_u32_off + ak] : 0u;
      }

      if (my_nt < num_nt) {
        const uint32_t* src0 =
            exp_streams + static_cast<int64_t>(kt0) * kt_stride + static_cast<int64_t>(my_nt) * T::kW;
        const uint32_t* src1 = src0 + kt_stride;
#pragma unroll
        for (int i = lane; i < T::kW; i += 32) {
          smem_W[warp_id][0][i] = src0[i];
          smem_W[warp_id][1][i] = src1[i];
        }
        __syncwarp();

        uint32_t q4[4];
        decode_tile_row<CodeId, true>(smem_W[warp_id][half_id], tile_r, q4);
        int bn_row = warp_id * 16 + tile_r;
        int col_off = half_id * 4;
        smem_B[bn_row][col_off + 0] = q4[0];
        smem_B[bn_row][col_off + 1] = q4[1];
        smem_B[bn_row][col_off + 2] = q4[2];
        smem_B[bn_row][col_off + 3] = q4[3];
      } else {
        int bn_row = warp_id * 16 + tile_r;
        int col_off = half_id * 4;
        smem_B[bn_row][col_off + 0] = 0u;
        smem_B[bn_row][col_off + 1] = 0u;
        smem_B[bn_row][col_off + 2] = 0u;
        smem_B[bn_row][col_off + 3] = 0u;
      }

      __syncthreads();

      uint32_t a_frag[2][4];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        int r0 = warp_m + mi * 16 + gid;
        int r1 = r0 + 8;
        a_frag[mi][0] = smem_A[r0][tid4];
        a_frag[mi][1] = smem_A[r1][tid4];
        a_frag[mi][2] = smem_A[r0][4 + tid4];
        a_frag[mi][3] = smem_A[r1][4 + tid4];
      }

      uint32_t b_frag[4][2];
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        int bn_r = warp_n + ni * 8 + gid;
        b_frag[ni][0] = smem_B[bn_r][tid4];
        b_frag[ni][1] = smem_B[bn_r][4 + tid4];
      }

#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          moe_mma_m16n8k32_s8(
              acc_i[mi][ni][0], acc_i[mi][ni][1], acc_i[mi][ni][2], acc_i[mi][ni][3],
              a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
              b_frag[ni][0], b_frag[ni][1]);
        }
      }
      __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      int lm0 = warp_m + mi * 16 + gid;
      int lm1 = lm0 + 8;
      int ar0 = s_arows[lm0];
      int ar1 = s_arows[lm1];
      float sc0 = (ar0 >= 0) ? scale[static_cast<int64_t>(ar0) * num_kb + kb] : 0.0f;
      float sc1 = (ar1 >= 0) ? scale[static_cast<int64_t>(ar1) * num_kb + kb] : 0.0f;
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        acc_f[mi][ni][0] = fmaf(static_cast<float>(acc_i[mi][ni][0]), sc0, acc_f[mi][ni][0]);
        acc_f[mi][ni][1] = fmaf(static_cast<float>(acc_i[mi][ni][1]), sc0, acc_f[mi][ni][1]);
        acc_f[mi][ni][2] = fmaf(static_cast<float>(acc_i[mi][ni][2]), sc1, acc_f[mi][ni][2]);
        acc_f[mi][ni][3] = fmaf(static_cast<float>(acc_i[mi][ni][3]), sc1, acc_f[mi][ni][3]);
      }
    }
  }

#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    int lm0 = warp_m + mi * 16 + gid;
    int lm1 = lm0 + 8;
    int slot0 = s_slots[lm0];
    int slot1 = s_slots[lm1];
    int ar0 = s_arows[lm0];
    int ar1 = s_arows[lm1];
    float st0 = (ar0 >= 0) ? s_tok[ar0] : 0.0f;
    float st1 = (ar1 >= 0) ? s_tok[ar1] : 0.0f;
    float tw0 = (slot0 >= 0 && topk_weights != nullptr) ? topk_weights[slot0] : 1.0f;
    float tw1 = (slot1 >= 0 && topk_weights != nullptr) ? topk_weights[slot1] : 1.0f;

#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      int gn0 = block_n + warp_n + ni * 8 + 2 * tid4;
      int gn1 = gn0 + 1;
      if (gn0 < N) {
        float rs0 = exp_srow[gn0] * unit;
        if (slot0 >= 0) {
          store_moe(out, static_cast<int64_t>(slot0) * N + gn0,
                    tw0 * rs0 * fmaf(-T::kCentreEff, st0, acc_f[mi][ni][0]));
        }
        if (slot1 >= 0) {
          store_moe(out, static_cast<int64_t>(slot1) * N + gn0,
                    tw1 * rs0 * fmaf(-T::kCentreEff, st1, acc_f[mi][ni][2]));
        }
      }
      if (gn1 < N) {
        float rs1 = exp_srow[gn1] * unit;
        if (slot0 >= 0) {
          store_moe(out, static_cast<int64_t>(slot0) * N + gn1,
                    tw0 * rs1 * fmaf(-T::kCentreEff, st0, acc_f[mi][ni][1]));
        }
        if (slot1 >= 0) {
          store_moe(out, static_cast<int64_t>(slot1) * N + gn1,
                    tw1 * rs1 * fmaf(-T::kCentreEff, st1, acc_f[mi][ni][3]));
        }
      }
    }
  }
}

// Strict FORMAT.md §4 unrotated A16 grouped MoE packed kernel (rot_in == 1, no dynamic A8).
// Decodes unsigned q in [0, 240], evaluates exact FP32 ((q - centre) * unit) * s_row,
// processes ANY block_size in chunks of 16 tokens with zero [N, K] materialization.
// Grid: (num_blocks_max * num_n_ctas), Block: (64).
template <int CodeId>
__global__ void moe_packed_a16_gemm_kernel(
    const void* __restrict__ x_ptr,                        // [A_rows, K] (f32/bf16/f16)
    int in_dtype_code,
    const uint32_t* __restrict__ streams,                  // 4D [E, K/16, N/16, W] or 1D flat
    const int64_t* __restrict__ expert_stream_offsets,     // optional [E] u32 offsets
    const int32_t* __restrict__ expert_code_ids,           // optional [E] code ids
    const float* __restrict__ s_row,                       // [E, N]
    const int32_t* __restrict__ sorted_token_ids,          // [num_blocks_max * block_size]
    const int32_t* __restrict__ expert_ids,                // [num_blocks_max]
    const int32_t* __restrict__ num_tokens_post_padded,    // [1]
    const float* __restrict__ topk_weights,                // optional [num_valid_slots]
    void* __restrict__ out_ptr,                            // [num_valid_slots, N] (f32/bf16/f16)
    int out_dtype_code,
    int E,
    int N,
    int K,
    int num_valid_slots,
    int a_row_div,
    int block_size,
    int num_n_ctas,
    float unit) {
  using T = FitqCodeTraits<CodeId>;

  int64_t cta_id = static_cast<int64_t>(blockIdx.x);
  int bid_m = static_cast<int>(cta_id / num_n_ctas);
  int bid_n = static_cast<int>(cta_id - static_cast<int64_t>(bid_m) * num_n_ctas);

  int total_padded = num_tokens_post_padded[0];
  int m_base = bid_m * block_size;
  if (m_base >= total_padded) return;

  int expert_id = expert_ids[bid_m];
  if (expert_id < 0 || expert_id >= E) return;
  if (expert_code_ids != nullptr && expert_code_ids[expert_id] != CodeId) return;

  int tid = threadIdx.x;  // 0..63
  int grp = tid >> 4;     // 0..3
  int r = tid & 15;       // 0..15

  int num_nt = N >> 4;
  int nt = bid_n * 4 + grp;
  bool active_nt = (nt < num_nt);
  int n_row = (nt << 4) + r;

  __shared__ int32_t s_slots[16];
  __shared__ int32_t s_arows[16];
  __shared__ int s_valid_cnt;
  __shared__ uint32_t smem_tile[4][48];

  uint32_t* my_tile = smem_tile[grp];

  int64_t num_kt = K >> 4;
  int64_t kt_stride = static_cast<int64_t>(num_nt) * T::kW;
  const uint32_t* exp_streams =
      (expert_stream_offsets != nullptr)
          ? (streams + expert_stream_offsets[expert_id])
          : (streams + static_cast<int64_t>(expert_id) * num_kt * kt_stride);
  const float* exp_srow = s_row + static_cast<int64_t>(expert_id) * N;
  float sr = active_nt ? exp_srow[n_row] : 0.0f;

  for (int sub_m = 0; sub_m < block_size; sub_m += 16) {
    if (tid == 0) {
      int cnt = 0;
      int end_i = sub_m + 16;
      if (end_i > block_size) end_i = block_size;
      for (int i = sub_m; i < end_i; ++i) {
        int32_t slot = sorted_token_ids[m_base + i];
        if (slot >= 0 && slot < num_valid_slots) {
          s_slots[cnt] = slot;
          s_arows[cnt] = (a_row_div > 1) ? (slot / a_row_div) : slot;
          ++cnt;
        }
      }
      s_valid_cnt = cnt;
    }
    __syncthreads();

    int valid_cnt = s_valid_cnt;
    if (valid_cnt == 0) {
      __syncthreads();
      continue;
    }

    float acc[16];
    for (int i = 0; i < valid_cnt; ++i) acc[i] = 0.0f;

    for (int kt = 0; kt < num_kt; ++kt) {
      if (active_nt) {
        const uint32_t* tile_src =
            exp_streams + static_cast<int64_t>(kt) * kt_stride + static_cast<int64_t>(nt) * T::kW;
#pragma unroll
        for (int i = r; i < T::kW; i += 16) my_tile[i] = tile_src[i];
      }
      __syncwarp();

      if (active_nt) {
        uint32_t q4[4];
        decode_tile_row<CodeId, false>(my_tile, r, q4);

        float w16[16];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          uint32_t qw = q4[j];
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            float qv = static_cast<float>((qw >> (8 * e)) & 0xFFu);
            w16[4 * j + e] = ((qv - T::kCentre) * unit) * sr;
          }
        }

        int k_base = kt << 4;
        for (int i = 0; i < valid_cnt; ++i) {
          int64_t x_off = static_cast<int64_t>(s_arows[i]) * K + k_base;
          float a = acc[i];
#pragma unroll
          for (int kk = 0; kk < 16; ++kk) {
            a = fmaf(w16[kk], load_moe_f32_dyn(x_ptr, in_dtype_code, x_off + kk), a);
          }
          acc[i] = a;
        }
      }
      __syncwarp();
    }

    if (active_nt) {
      for (int i = 0; i < valid_cnt; ++i) {
        int32_t slot = s_slots[i];
        float val = acc[i];
        if (topk_weights != nullptr) {
          val *= topk_weights[slot];
        }
        store_moe_dyn(out_ptr, out_dtype_code, static_cast<int64_t>(slot) * N + n_row, val);
      }
    }
    __syncthreads();
  }
}

// Grouped MoE plain8 A8 kernel (q_s8 = q_u8 ^ 0x80, exact zero centre).
// Processes ANY block_size in chunks of 16 tokens; 4 warps per CTA (1 warp per output row n).
// Grid: (num_blocks_max * num_n_ctas), Block: (128).
template <typename OutT>
__global__ void moe_plain8_a8_kernel(
    const int8_t* __restrict__ a_i8,                       // [A_rows, K]
    const float* __restrict__ scale,                       // [A_rows, num_kb]
    const uint8_t* __restrict__ q_u8,                      // 3D [E, N, K] or 1D flat
    const int64_t* __restrict__ expert_q_offsets,          // optional [E] byte offsets
    const int32_t* __restrict__ expert_code_ids,           // optional [E] (runs iff == -1)
    const float* __restrict__ s_row,                       // [E, N]
    const int32_t* __restrict__ sorted_token_ids,          // [num_blocks_max * block_size]
    const int32_t* __restrict__ expert_ids,                // [num_blocks_max]
    const int32_t* __restrict__ num_tokens_post_padded,    // [1]
    const float* __restrict__ topk_weights,                // optional [num_valid_slots]
    OutT* __restrict__ out,                                // [num_valid_slots, N]
    int E,
    int N,
    int K,
    int num_kb,
    int b_a8,
    int num_valid_slots,
    int a_row_div,
    int block_size,
    int num_n_ctas) {
  constexpr int kWarpsPerBlock = 4;

  int64_t cta_id = static_cast<int64_t>(blockIdx.x);
  int bid_m = static_cast<int>(cta_id / num_n_ctas);
  int bid_n = static_cast<int>(cta_id - static_cast<int64_t>(bid_m) * num_n_ctas);

  int total_padded = num_tokens_post_padded[0];
  int m_base = bid_m * block_size;
  if (m_base >= total_padded) return;

  int expert_id = expert_ids[bid_m];
  if (expert_id < 0 || expert_id >= E) return;
  if (expert_code_ids != nullptr && expert_code_ids[expert_id] != -1) return;

  int tid = threadIdx.x;
  int warp_id = tid >> 5;
  int lane = tid & 31;
  int n = bid_n * kWarpsPerBlock + warp_id;
  bool active_n = (n < N);

  __shared__ int32_t s_slots[16];
  __shared__ int32_t s_arows[16];
  __shared__ int s_valid_cnt;

  const uint8_t* exp_q =
      (expert_q_offsets != nullptr)
          ? (q_u8 + expert_q_offsets[expert_id])
          : (q_u8 + static_cast<int64_t>(expert_id) * N * K);
  const float* exp_srow = s_row + static_cast<int64_t>(expert_id) * N;
  const uint32_t* a_u32 = reinterpret_cast<const uint32_t*>(a_i8);
  int k_u32_stride = K >> 2;
  int u32_per_kb = b_a8 >> 2;

  for (int sub_m = 0; sub_m < block_size; sub_m += 16) {
    if (tid == 0) {
      int cnt = 0;
      int end_i = sub_m + 16;
      if (end_i > block_size) end_i = block_size;
      for (int i = sub_m; i < end_i; ++i) {
        int32_t slot = sorted_token_ids[m_base + i];
        if (slot >= 0 && slot < num_valid_slots) {
          s_slots[cnt] = slot;
          s_arows[cnt] = (a_row_div > 1) ? (slot / a_row_div) : slot;
          ++cnt;
        }
      }
      s_valid_cnt = cnt;
    }
    __syncthreads();

    int valid_cnt = s_valid_cnt;
    if (valid_cnt == 0) {
      __syncthreads();
      continue;
    }

    if (active_n) {
      const uint8_t* w_row = exp_q + static_cast<int64_t>(n) * K;
      bool w_aligned = ((reinterpret_cast<uintptr_t>(w_row) & 3) == 0);
      const uint32_t* w_u32 = w_aligned ? reinterpret_cast<const uint32_t*>(w_row) : nullptr;

      float acc_f[16];
      for (int i = 0; i < valid_cnt; ++i) acc_f[i] = 0.0f;

      for (int kb = 0; kb < num_kb; ++kb) {
        int32_t acc[16];
        for (int i = 0; i < valid_cnt; ++i) acc[i] = 0;

        int base = kb * u32_per_kb;
        for (int u = lane; u < u32_per_kb; u += 32) {
          uint32_t qw;
          if (w_aligned) {
            qw = w_u32[base + u] ^ 0x80808080u;
          } else {
            int k = (base + u) << 2;
            uint32_t raw = static_cast<uint32_t>(w_row[k + 0])
                         | (static_cast<uint32_t>(w_row[k + 1]) << 8)
                         | (static_cast<uint32_t>(w_row[k + 2]) << 16)
                         | (static_cast<uint32_t>(w_row[k + 3]) << 24);
            qw = raw ^ 0x80808080u;
          }
          for (int i = 0; i < valid_cnt; ++i) {
            uint32_t aw = a_u32[static_cast<int64_t>(s_arows[i]) * k_u32_stride + base + u];
            acc[i] = __dp4a(static_cast<int>(qw), static_cast<int>(aw), acc[i]);
          }
        }

        for (int i = 0; i < valid_cnt; ++i) {
          int32_t d = acc[i];
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) {
            d += __shfl_xor_sync(0xFFFFFFFFu, d, off);
          }
          if (lane == 0) {
            float sc = scale[static_cast<int64_t>(s_arows[i]) * num_kb + kb];
            acc_f[i] = fmaf(static_cast<float>(d), sc, acc_f[i]);
          }
        }
      }

      if (lane == 0) {
        float sr = exp_srow[n];
        for (int i = 0; i < valid_cnt; ++i) {
          int32_t slot = s_slots[i];
          float val = sr * acc_f[i];
          if (topk_weights != nullptr) {
            val *= topk_weights[slot];
          }
          store_moe(out, static_cast<int64_t>(slot) * N + n, val);
        }
      }
    }
    __syncthreads();
  }
}

// Grouped MoE plain8 A16 kernel (unrotated, exact FP32 accumulation).
// Processes ANY block_size in chunks of 16 tokens; 4 warps per CTA (1 warp per output row n).
// Grid: (num_blocks_max * num_n_ctas), Block: (128).
template <typename InT, typename OutT>
__global__ void moe_plain8_a16_kernel(
    const InT* __restrict__ x,                             // [A_rows, K]
    const uint8_t* __restrict__ q_u8,                      // 3D [E, N, K] or 1D flat
    const int64_t* __restrict__ expert_q_offsets,          // optional [E] byte offsets
    const int32_t* __restrict__ expert_code_ids,           // optional [E] (runs iff == -1)
    const float* __restrict__ s_row,                       // [E, N]
    const int32_t* __restrict__ sorted_token_ids,          // [num_blocks_max * block_size]
    const int32_t* __restrict__ expert_ids,                // [num_blocks_max]
    const int32_t* __restrict__ num_tokens_post_padded,    // [1]
    const float* __restrict__ topk_weights,                // optional [num_valid_slots]
    OutT* __restrict__ out,                                // [num_valid_slots, N]
    int E,
    int N,
    int K,
    int num_valid_slots,
    int a_row_div,
    int block_size,
    int num_n_ctas) {
  constexpr int kWarpsPerBlock = 4;

  int64_t cta_id = static_cast<int64_t>(blockIdx.x);
  int bid_m = static_cast<int>(cta_id / num_n_ctas);
  int bid_n = static_cast<int>(cta_id - static_cast<int64_t>(bid_m) * num_n_ctas);

  int total_padded = num_tokens_post_padded[0];
  int m_base = bid_m * block_size;
  if (m_base >= total_padded) return;

  int expert_id = expert_ids[bid_m];
  if (expert_id < 0 || expert_id >= E) return;
  if (expert_code_ids != nullptr && expert_code_ids[expert_id] != -1) return;

  int tid = threadIdx.x;
  int warp_id = tid >> 5;
  int lane = tid & 31;
  int n = bid_n * kWarpsPerBlock + warp_id;
  bool active_n = (n < N);

  __shared__ int32_t s_slots[16];
  __shared__ int32_t s_arows[16];
  __shared__ int s_valid_cnt;

  const uint8_t* exp_q =
      (expert_q_offsets != nullptr)
          ? (q_u8 + expert_q_offsets[expert_id])
          : (q_u8 + static_cast<int64_t>(expert_id) * N * K);
  const float* exp_srow = s_row + static_cast<int64_t>(expert_id) * N;

  for (int sub_m = 0; sub_m < block_size; sub_m += 16) {
    if (tid == 0) {
      int cnt = 0;
      int end_i = sub_m + 16;
      if (end_i > block_size) end_i = block_size;
      for (int i = sub_m; i < end_i; ++i) {
        int32_t slot = sorted_token_ids[m_base + i];
        if (slot >= 0 && slot < num_valid_slots) {
          s_slots[cnt] = slot;
          s_arows[cnt] = (a_row_div > 1) ? (slot / a_row_div) : slot;
          ++cnt;
        }
      }
      s_valid_cnt = cnt;
    }
    __syncthreads();

    int valid_cnt = s_valid_cnt;
    if (valid_cnt == 0) {
      __syncthreads();
      continue;
    }

    if (active_n) {
      const uint8_t* w_row = exp_q + static_cast<int64_t>(n) * K;
      float acc[16];
      for (int i = 0; i < valid_cnt; ++i) acc[i] = 0.0f;

      if ((K & 3) == 0 && (reinterpret_cast<uintptr_t>(w_row) & 3) == 0) {
        const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(w_row);
        int k4_len = K >> 2;
        for (int k4 = lane; k4 < k4_len; k4 += 32) {
          uint32_t pack = w_u32[k4];
          float w0 = static_cast<float>(static_cast<int>((pack >> 0) & 0xFFu) - 128);
          float w1 = static_cast<float>(static_cast<int>((pack >> 8) & 0xFFu) - 128);
          float w2 = static_cast<float>(static_cast<int>((pack >> 16) & 0xFFu) - 128);
          float w3 = static_cast<float>(static_cast<int>((pack >> 24) & 0xFFu) - 128);
          int k = k4 << 2;
          for (int i = 0; i < valid_cnt; ++i) {
            const InT* xr = x + static_cast<int64_t>(s_arows[i]) * K + k;
            float a = acc[i];
            a = fmaf(w0, load_moe_f32(xr, 0), a);
            a = fmaf(w1, load_moe_f32(xr, 1), a);
            a = fmaf(w2, load_moe_f32(xr, 2), a);
            a = fmaf(w3, load_moe_f32(xr, 3), a);
            acc[i] = a;
          }
        }
      } else {
        for (int k = lane; k < K; k += 32) {
          float wv = static_cast<float>(static_cast<int>(w_row[k]) - 128);
          for (int i = 0; i < valid_cnt; ++i) {
            acc[i] = fmaf(wv, load_moe_f32(x, static_cast<int64_t>(s_arows[i]) * K + k), acc[i]);
          }
        }
      }

      float sr = (lane == 0) ? exp_srow[n] : 0.0f;
      for (int i = 0; i < valid_cnt; ++i) {
        float a = acc[i];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          a += __shfl_xor_sync(0xFFFFFFFFu, a, off);
        }
        if (lane == 0) {
          int32_t slot = s_slots[i];
          float val = sr * a;
          if (topk_weights != nullptr) {
            val *= topk_weights[slot];
          }
          store_moe(out, static_cast<int64_t>(slot) * N + n, val);
        }
      }
    }
    __syncthreads();
  }
}

void launch_moe_packed_impl(
    torch::Tensor& out,
    const torch::Tensor& a_i8,
    const torch::Tensor& scale,
    const torch::Tensor& s_tok,
    const torch::Tensor& streams,
    const int64_t* expert_offsets_ptr,
    const int32_t* expert_code_ids_ptr,
    const torch::Tensor& s_row,
    const torch::Tensor& sorted_token_ids,
    const torch::Tensor& expert_ids,
    const torch::Tensor& num_tokens_post_padded,
    const std::optional<torch::Tensor>& topk_weights,
    int64_t num_valid_tokens,
    int64_t top_k,
    int64_t a_row_div,
    int64_t block_size,
    int64_t code_id,
    double unit,
    int64_t a8_block_size) {
  TORCH_CHECK(out.is_cuda() && a_i8.is_cuda() && streams.is_cuda() && s_row.is_cuda(),
              "moe_packed_gemm: inputs must be CUDA");
  TORCH_CHECK(out.is_contiguous(), "moe_packed_gemm: out must be contiguous");
  TORCH_CHECK(out.dim() == 2 && a_i8.dim() == 2 && s_row.dim() == 2,
              "moe_packed_gemm: out, a_i8, and s_row must be 2D");
  TORCH_CHECK(streams.element_size() == 4, "moe_packed_gemm: streams must be 32-bit (u32/i32)");
  TORCH_CHECK(block_size > 0, "moe_packed_gemm: block_size must be > 0, got ", block_size);

  auto a_c = a_i8.contiguous();
  auto sc_c = scale.contiguous();
  auto st_c = s_tok.contiguous();
  auto w_c = streams.contiguous();
  auto sr_c = s_row.contiguous();
  auto sid_c = sorted_token_ids.to(torch::kInt32).contiguous();
  auto eid_c = expert_ids.to(torch::kInt32).contiguous();
  auto ntp_c = num_tokens_post_padded.to(torch::kInt32).contiguous();

  TORCH_CHECK(a_c.scalar_type() == torch::kInt8, "moe_packed_gemm: a_i8 must be int8");
  TORCH_CHECK(sc_c.scalar_type() == torch::kFloat32, "moe_packed_gemm: scale must be float32");
  TORCH_CHECK(st_c.scalar_type() == torch::kFloat32, "moe_packed_gemm: s_tok must be float32");
  TORCH_CHECK(sr_c.scalar_type() == torch::kFloat32, "moe_packed_gemm: s_row must be float32");

  int64_t E = sr_c.size(0);
  int64_t N = out.size(1);
  int64_t K = a_c.size(1);
  TORCH_CHECK(sr_c.size(1) == N, "moe_packed_gemm: s_row.size(1)=", sr_c.size(1), " != N=", N);
  TORCH_CHECK((K % 16) == 0 && (N % 16) == 0,
              "moe_packed_gemm: K=", K, " and N=", N, " must be multiples of 16");

  int64_t num_valid_slots = num_valid_tokens * top_k;
  int64_t num_blocks_max = eid_c.size(0);
  TORCH_CHECK(out.size(0) >= num_valid_slots,
              "moe_packed_gemm: out.size(0)=", out.size(0), " < num_valid_slots=", num_valid_slots);
  if (num_valid_slots == 0 || num_blocks_max == 0 || N == 0) return;

  const float* tw_ptr = nullptr;
  torch::Tensor tw_c;
  if (topk_weights.has_value()) {
    tw_c = topk_weights->to(torch::kFloat32).contiguous();
    tw_ptr = tw_c.data_ptr<float>();
  }

  int64_t eff_a8 = (a8_block_size <= 0) ? K : a8_block_size;
  TORCH_CHECK((eff_a8 % 16) == 0 && (K % eff_a8) == 0,
              "moe_packed_gemm: eff_a8=", eff_a8, " must be multiple of 16 dividing K=", K);
  int num_kb = static_cast<int>(K / eff_a8);
  int64_t num_nt = N / 16;
  float unit_f = static_cast<float>(unit);
  c10::ScalarType out_dtype = out.scalar_type();

  c10::cuda::CUDAGuard device_guard(out.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  bool use_mma = (block_size == 64) && ((K % 32) == 0) && ((eff_a8 % 32) == 0);

  FITQ_DISPATCH_CODE(code_id, {
    if (use_mma) {
      int num_n_ctas = static_cast<int>((N + 63) / 64);
      int64_t total_ctas = num_blocks_max * static_cast<int64_t>(num_n_ctas);
      dim3 grid(static_cast<unsigned int>(total_ctas));
      dim3 block(128);
      int k32_per_kb = static_cast<int>(eff_a8 / 32);
      if (out_dtype == torch::kFloat32) {
        moe_packed_gemm_mma64_kernel<kCode, float><<<grid, block, 0, stream>>>(
            a_c.data_ptr<int8_t>(), sc_c.data_ptr<float>(), st_c.data_ptr<float>(),
            reinterpret_cast<const uint32_t*>(w_c.data_ptr()),
            expert_offsets_ptr, expert_code_ids_ptr, sr_c.data_ptr<float>(),
            sid_c.data_ptr<int32_t>(), eid_c.data_ptr<int32_t>(), ntp_c.data_ptr<int32_t>(),
            tw_ptr, out.data_ptr<float>(),
            static_cast<int>(E), static_cast<int>(N), static_cast<int>(K),
            num_kb, k32_per_kb, static_cast<int>(num_valid_slots), static_cast<int>(a_row_div),
            num_n_ctas, unit_f);
      } else if (out_dtype == torch::kBFloat16) {
        moe_packed_gemm_mma64_kernel<kCode, __nv_bfloat16><<<grid, block, 0, stream>>>(
            a_c.data_ptr<int8_t>(), sc_c.data_ptr<float>(), st_c.data_ptr<float>(),
            reinterpret_cast<const uint32_t*>(w_c.data_ptr()),
            expert_offsets_ptr, expert_code_ids_ptr, sr_c.data_ptr<float>(),
            sid_c.data_ptr<int32_t>(), eid_c.data_ptr<int32_t>(), ntp_c.data_ptr<int32_t>(),
            tw_ptr, reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            static_cast<int>(E), static_cast<int>(N), static_cast<int>(K),
            num_kb, k32_per_kb, static_cast<int>(num_valid_slots), static_cast<int>(a_row_div),
            num_n_ctas, unit_f);
      } else if (out_dtype == torch::kFloat16) {
        moe_packed_gemm_mma64_kernel<kCode, __half><<<grid, block, 0, stream>>>(
            a_c.data_ptr<int8_t>(), sc_c.data_ptr<float>(), st_c.data_ptr<float>(),
            reinterpret_cast<const uint32_t*>(w_c.data_ptr()),
            expert_offsets_ptr, expert_code_ids_ptr, sr_c.data_ptr<float>(),
            sid_c.data_ptr<int32_t>(), eid_c.data_ptr<int32_t>(), ntp_c.data_ptr<int32_t>(),
            tw_ptr, reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
            static_cast<int>(E), static_cast<int>(N), static_cast<int>(K),
            num_kb, k32_per_kb, static_cast<int>(num_valid_slots), static_cast<int>(a_row_div),
            num_n_ctas, unit_f);
      } else {
        TORCH_CHECK(false, "moe_packed_gemm: unsupported out_dtype ", out_dtype);
      }
    } else {
      int num_n_ctas = static_cast<int>((num_nt + 3) / 4);
      int64_t total_ctas = num_blocks_max * static_cast<int64_t>(num_n_ctas);
      dim3 grid(static_cast<unsigned int>(total_ctas));
      dim3 block(64);
      int kt_per_kb = static_cast<int>(eff_a8 / 16);
      if (out_dtype == torch::kFloat32) {
        moe_packed_gemv_kernel<kCode, float><<<grid, block, 0, stream>>>(
            a_c.data_ptr<int8_t>(), sc_c.data_ptr<float>(), st_c.data_ptr<float>(),
            reinterpret_cast<const uint32_t*>(w_c.data_ptr()),
            expert_offsets_ptr, expert_code_ids_ptr, sr_c.data_ptr<float>(),
            sid_c.data_ptr<int32_t>(), eid_c.data_ptr<int32_t>(), ntp_c.data_ptr<int32_t>(),
            tw_ptr, out.data_ptr<float>(),
            static_cast<int>(E), static_cast<int>(N), static_cast<int>(K),
            num_kb, kt_per_kb, static_cast<int>(num_valid_slots), static_cast<int>(a_row_div),
            static_cast<int>(block_size), num_n_ctas, unit_f);
      } else if (out_dtype == torch::kBFloat16) {
        moe_packed_gemv_kernel<kCode, __nv_bfloat16><<<grid, block, 0, stream>>>(
            a_c.data_ptr<int8_t>(), sc_c.data_ptr<float>(), st_c.data_ptr<float>(),
            reinterpret_cast<const uint32_t*>(w_c.data_ptr()),
            expert_offsets_ptr, expert_code_ids_ptr, sr_c.data_ptr<float>(),
            sid_c.data_ptr<int32_t>(), eid_c.data_ptr<int32_t>(), ntp_c.data_ptr<int32_t>(),
            tw_ptr, reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            static_cast<int>(E), static_cast<int>(N), static_cast<int>(K),
            num_kb, kt_per_kb, static_cast<int>(num_valid_slots), static_cast<int>(a_row_div),
            static_cast<int>(block_size), num_n_ctas, unit_f);
      } else if (out_dtype == torch::kFloat16) {
        moe_packed_gemv_kernel<kCode, __half><<<grid, block, 0, stream>>>(
            a_c.data_ptr<int8_t>(), sc_c.data_ptr<float>(), st_c.data_ptr<float>(),
            reinterpret_cast<const uint32_t*>(w_c.data_ptr()),
            expert_offsets_ptr, expert_code_ids_ptr, sr_c.data_ptr<float>(),
            sid_c.data_ptr<int32_t>(), eid_c.data_ptr<int32_t>(), ntp_c.data_ptr<int32_t>(),
            tw_ptr, reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
            static_cast<int>(E), static_cast<int>(N), static_cast<int>(K),
            num_kb, kt_per_kb, static_cast<int>(num_valid_slots), static_cast<int>(a_row_div),
            static_cast<int>(block_size), num_n_ctas, unit_f);
      } else {
        TORCH_CHECK(false, "moe_packed_gemm: unsupported out_dtype ", out_dtype);
      }
    }
  });
}

}  // namespace

torch::Tensor moe_packed_gemm(
    const torch::Tensor& a_i8,
    const torch::Tensor& scale,
    const torch::Tensor& s_tok,
    const torch::Tensor& streams,
    const torch::Tensor& s_row,
    const torch::Tensor& sorted_token_ids,
    const torch::Tensor& expert_ids,
    const torch::Tensor& num_tokens_post_padded,
    const std::optional<torch::Tensor>& topk_weights,
    int64_t num_valid_tokens,
    int64_t top_k,
    int64_t a_row_div,
    int64_t block_size,
    int64_t code_id,
    double unit,
    int64_t a8_block_size,
    c10::ScalarType out_dtype) {
  TORCH_CHECK(streams.dim() == 4, "moe_packed_gemm: streams must be [E, K/16, N/16, W]");
  TORCH_CHECK(streams.size(0) == s_row.size(0),
              "moe_packed_gemm: streams.size(0)=", streams.size(0), " != s_row.size(0)=", s_row.size(0));
  TORCH_CHECK(streams.size(1) * 16 == a_i8.size(1),
              "moe_packed_gemm: streams K=", streams.size(1) * 16, " != a_i8.size(1)=", a_i8.size(1));
  int64_t N = streams.size(2) * 16;
  int64_t num_valid_slots = num_valid_tokens * top_k;
  auto out = torch::empty({num_valid_slots, N}, s_row.options().dtype(out_dtype));
  launch_moe_packed_impl(
      out, a_i8, scale, s_tok, streams, nullptr, nullptr, s_row,
      sorted_token_ids, expert_ids, num_tokens_post_padded, topk_weights,
      num_valid_tokens, top_k, a_row_div, block_size, code_id, unit, a8_block_size);
  return out;
}

void moe_packed_gemm_mixed_into(
    torch::Tensor out,
    const torch::Tensor& a_i8,
    const torch::Tensor& scale,
    const torch::Tensor& s_tok,
    const torch::Tensor& streams_flat,
    const torch::Tensor& expert_stream_offsets,
    const torch::Tensor& expert_code_ids,
    const torch::Tensor& s_row,
    const torch::Tensor& sorted_token_ids,
    const torch::Tensor& expert_ids,
    const torch::Tensor& num_tokens_post_padded,
    const std::optional<torch::Tensor>& topk_weights,
    int64_t num_valid_tokens,
    int64_t top_k,
    int64_t a_row_div,
    int64_t block_size,
    int64_t target_code_id,
    double unit,
    int64_t a8_block_size) {
  TORCH_CHECK(expert_stream_offsets.is_cuda() && expert_code_ids.is_cuda(),
              "moe_packed_gemm_mixed_into: expert offset/code tensors must be CUDA");
  auto off_c = expert_stream_offsets.to(torch::kInt64).contiguous();
  auto cid_c = expert_code_ids.to(torch::kInt32).contiguous();
  TORCH_CHECK(off_c.numel() == s_row.size(0) && cid_c.numel() == s_row.size(0),
              "moe_packed_gemm_mixed_into: expert_stream_offsets and expert_code_ids must have length E=",
              s_row.size(0));
  launch_moe_packed_impl(
      out, a_i8, scale, s_tok, streams_flat,
      off_c.data_ptr<int64_t>(), cid_c.data_ptr<int32_t>(), s_row,
      sorted_token_ids, expert_ids, num_tokens_post_padded, topk_weights,
      num_valid_tokens, top_k, a_row_div, block_size, target_code_id, unit, a8_block_size);
}

void moe_packed_a16_gemm_into(
    torch::Tensor out,
    const torch::Tensor& x,
    const torch::Tensor& streams,
    const std::optional<torch::Tensor>& expert_stream_offsets,
    const std::optional<torch::Tensor>& expert_code_ids,
    const torch::Tensor& s_row,
    const torch::Tensor& sorted_token_ids,
    const torch::Tensor& expert_ids,
    const torch::Tensor& num_tokens_post_padded,
    const std::optional<torch::Tensor>& topk_weights,
    int64_t num_valid_tokens,
    int64_t top_k,
    int64_t a_row_div,
    int64_t block_size,
    int64_t target_code_id,
    double unit) {
  TORCH_CHECK(out.is_cuda() && x.is_cuda() && streams.is_cuda() && s_row.is_cuda(),
              "moe_packed_a16_gemm_into: inputs must be CUDA");
  TORCH_CHECK(out.is_contiguous(), "moe_packed_a16_gemm_into: out must be contiguous");
  TORCH_CHECK(out.dim() == 2 && x.dim() == 2 && s_row.dim() == 2,
              "moe_packed_a16_gemm_into: out, x, and s_row must be 2D");
  TORCH_CHECK(streams.element_size() == 4,
              "moe_packed_a16_gemm_into: streams must be 32-bit (u32/i32)");
  TORCH_CHECK(block_size > 0, "moe_packed_a16_gemm_into: block_size must be > 0");

  auto x_c = x.contiguous();
  auto w_c = streams.contiguous();
  auto sr_c = s_row.contiguous();
  auto sid_c = sorted_token_ids.to(torch::kInt32).contiguous();
  auto eid_c = expert_ids.to(torch::kInt32).contiguous();
  auto ntp_c = num_tokens_post_padded.to(torch::kInt32).contiguous();
  TORCH_CHECK(sr_c.scalar_type() == torch::kFloat32, "moe_packed_a16_gemm_into: s_row must be float32");

  int64_t E = sr_c.size(0);
  int64_t N = out.size(1);
  int64_t K = x_c.size(1);
  TORCH_CHECK(sr_c.size(1) == N, "moe_packed_a16_gemm_into: s_row.size(1) != N");
  TORCH_CHECK((K % 16) == 0 && (N % 16) == 0,
              "moe_packed_a16_gemm_into: K=", K, " and N=", N, " must be multiples of 16");

  const int64_t* off_ptr = nullptr;
  torch::Tensor off_c;
  if (expert_stream_offsets.has_value()) {
    TORCH_CHECK(expert_stream_offsets->is_cuda(),
                "moe_packed_a16_gemm_into: expert_stream_offsets must be CUDA");
    off_c = expert_stream_offsets->to(torch::kInt64).contiguous();
    TORCH_CHECK(off_c.numel() == E, "moe_packed_a16_gemm_into: expert_stream_offsets size != E");
    off_ptr = off_c.data_ptr<int64_t>();
  } else {
    TORCH_CHECK(w_c.dim() == 4 && w_c.size(0) == E && w_c.size(1) * 16 == K && w_c.size(2) * 16 == N,
                "moe_packed_a16_gemm_into: 4D streams shape mismatch with [E, K/16, N/16, W]");
  }

  const int32_t* cid_ptr = nullptr;
  torch::Tensor cid_c;
  if (expert_code_ids.has_value()) {
    TORCH_CHECK(expert_code_ids->is_cuda(),
                "moe_packed_a16_gemm_into: expert_code_ids must be CUDA");
    cid_c = expert_code_ids->to(torch::kInt32).contiguous();
    TORCH_CHECK(cid_c.numel() == E, "moe_packed_a16_gemm_into: expert_code_ids size != E");
    cid_ptr = cid_c.data_ptr<int32_t>();
  }

  int64_t num_valid_slots = num_valid_tokens * top_k;
  int64_t num_blocks_max = eid_c.size(0);
  TORCH_CHECK(out.size(0) >= num_valid_slots,
              "moe_packed_a16_gemm_into: out.size(0) < num_valid_slots");
  if (num_valid_slots == 0 || num_blocks_max == 0 || N == 0) return;

  const float* tw_ptr = nullptr;
  torch::Tensor tw_c;
  if (topk_weights.has_value()) {
    tw_c = topk_weights->to(torch::kFloat32).contiguous();
    tw_ptr = tw_c.data_ptr<float>();
  }

  int in_dt = moe_dtype_to_code(x_c.scalar_type());
  int out_dt = moe_dtype_to_code(out.scalar_type());
  int64_t num_nt = N / 16;
  int num_n_ctas = static_cast<int>((num_nt + 3) / 4);
  int64_t total_ctas = num_blocks_max * static_cast<int64_t>(num_n_ctas);
  float unit_f = static_cast<float>(unit);

  c10::cuda::CUDAGuard device_guard(out.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  FITQ_DISPATCH_CODE(target_code_id, {
    moe_packed_a16_gemm_kernel<kCode><<<static_cast<unsigned int>(total_ctas), 64, 0, stream>>>(
        x_c.data_ptr(), in_dt,
        reinterpret_cast<const uint32_t*>(w_c.data_ptr()),
        off_ptr, cid_ptr, sr_c.data_ptr<float>(),
        sid_c.data_ptr<int32_t>(), eid_c.data_ptr<int32_t>(), ntp_c.data_ptr<int32_t>(),
        tw_ptr, out.data_ptr(), out_dt,
        static_cast<int>(E), static_cast<int>(N), static_cast<int>(K),
        static_cast<int>(num_valid_slots), static_cast<int>(a_row_div),
        static_cast<int>(block_size), num_n_ctas, unit_f);
  });
}

void moe_plain8_gemm_into(
    torch::Tensor out,
    const torch::Tensor& a_or_x,
    const std::optional<torch::Tensor>& scale,
    const torch::Tensor& q_u8,
    const std::optional<torch::Tensor>& expert_q_offsets,
    const std::optional<torch::Tensor>& expert_code_ids,
    const torch::Tensor& s_row,
    const torch::Tensor& sorted_token_ids,
    const torch::Tensor& expert_ids,
    const torch::Tensor& num_tokens_post_padded,
    const std::optional<torch::Tensor>& topk_weights,
    int64_t num_valid_tokens,
    int64_t top_k,
    int64_t a_row_div,
    int64_t block_size,
    int64_t a8_block_size) {
  TORCH_CHECK(out.is_cuda() && a_or_x.is_cuda() && q_u8.is_cuda() && s_row.is_cuda(),
              "moe_plain8_gemm_into: inputs must be CUDA");
  TORCH_CHECK(out.is_contiguous(), "moe_plain8_gemm_into: out must be contiguous");
  TORCH_CHECK(out.dim() == 2 && a_or_x.dim() == 2 && s_row.dim() == 2,
              "moe_plain8_gemm_into: out, a_or_x, and s_row must be 2D");
  TORCH_CHECK(q_u8.scalar_type() == torch::kUInt8, "moe_plain8_gemm_into: q_u8 must be uint8");
  TORCH_CHECK(block_size > 0, "moe_plain8_gemm_into: block_size must be > 0");

  auto a_c = a_or_x.contiguous();
  auto q_c = q_u8.contiguous();
  auto sr_c = s_row.contiguous();
  auto sid_c = sorted_token_ids.to(torch::kInt32).contiguous();
  auto eid_c = expert_ids.to(torch::kInt32).contiguous();
  auto ntp_c = num_tokens_post_padded.to(torch::kInt32).contiguous();
  TORCH_CHECK(sr_c.scalar_type() == torch::kFloat32, "moe_plain8_gemm_into: s_row must be float32");

  int64_t E = sr_c.size(0);
  int64_t N = out.size(1);
  int64_t K = a_c.size(1);
  TORCH_CHECK(sr_c.size(1) == N, "moe_plain8_gemm_into: s_row.size(1) != N");

  const int64_t* off_ptr = nullptr;
  torch::Tensor off_c;
  if (expert_q_offsets.has_value()) {
    TORCH_CHECK(expert_q_offsets->is_cuda(),
                "moe_plain8_gemm_into: expert_q_offsets must be CUDA");
    off_c = expert_q_offsets->to(torch::kInt64).contiguous();
    TORCH_CHECK(off_c.numel() == E, "moe_plain8_gemm_into: expert_q_offsets size != E");
    off_ptr = off_c.data_ptr<int64_t>();
  } else {
    TORCH_CHECK(q_c.dim() == 3 && q_c.size(0) == E && q_c.size(1) == N && q_c.size(2) == K,
                "moe_plain8_gemm_into: 3D q_u8 shape mismatch with [E, N, K]");
  }

  const int32_t* cid_ptr = nullptr;
  torch::Tensor cid_c;
  if (expert_code_ids.has_value()) {
    TORCH_CHECK(expert_code_ids->is_cuda(),
                "moe_plain8_gemm_into: expert_code_ids must be CUDA");
    cid_c = expert_code_ids->to(torch::kInt32).contiguous();
    TORCH_CHECK(cid_c.numel() == E, "moe_plain8_gemm_into: expert_code_ids size != E");
    cid_ptr = cid_c.data_ptr<int32_t>();
  }

  int64_t num_valid_slots = num_valid_tokens * top_k;
  int64_t num_blocks_max = eid_c.size(0);
  TORCH_CHECK(out.size(0) >= num_valid_slots,
              "moe_plain8_gemm_into: out.size(0) < num_valid_slots");
  if (num_valid_slots == 0 || num_blocks_max == 0 || N == 0) return;

  const float* tw_ptr = nullptr;
  torch::Tensor tw_c;
  if (topk_weights.has_value()) {
    tw_c = topk_weights->to(torch::kFloat32).contiguous();
    tw_ptr = tw_c.data_ptr<float>();
  }

  constexpr int kWarpsPerBlock = 4;
  int num_n_ctas = static_cast<int>((N + kWarpsPerBlock - 1) / kWarpsPerBlock);
  int64_t total_ctas = num_blocks_max * static_cast<int64_t>(num_n_ctas);
  dim3 grid(static_cast<unsigned int>(total_ctas));
  dim3 block(kWarpsPerBlock * 32);
  c10::ScalarType out_dtype = out.scalar_type();

  c10::cuda::CUDAGuard device_guard(out.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  if (scale.has_value()) {
    TORCH_CHECK(scale->is_cuda(), "moe_plain8_gemm_into (A8): scale must be CUDA");
    TORCH_CHECK(a_c.scalar_type() == torch::kInt8,
                "moe_plain8_gemm_into (A8): a_or_x must be int8");
    auto sc_c = scale->contiguous();
    TORCH_CHECK(sc_c.scalar_type() == torch::kFloat32,
                "moe_plain8_gemm_into (A8): scale must be float32");
    int64_t eff_a8 = (a8_block_size <= 0) ? K : a8_block_size;
    TORCH_CHECK((K % 4) == 0 && (eff_a8 % 4) == 0 && (K % eff_a8) == 0,
                "moe_plain8_gemm_into (A8): K=", K, " and eff_a8=", eff_a8,
                " must be multiples of 4 with eff_a8 dividing K");
    int num_kb = static_cast<int>(K / eff_a8);

    if (out_dtype == torch::kFloat32) {
      moe_plain8_a8_kernel<float><<<grid, block, 0, stream>>>(
          a_c.data_ptr<int8_t>(), sc_c.data_ptr<float>(), q_c.data_ptr<uint8_t>(),
          off_ptr, cid_ptr, sr_c.data_ptr<float>(),
          sid_c.data_ptr<int32_t>(), eid_c.data_ptr<int32_t>(), ntp_c.data_ptr<int32_t>(),
          tw_ptr, out.data_ptr<float>(),
          static_cast<int>(E), static_cast<int>(N), static_cast<int>(K),
          num_kb, static_cast<int>(eff_a8), static_cast<int>(num_valid_slots),
          static_cast<int>(a_row_div), static_cast<int>(block_size), num_n_ctas);
    } else if (out_dtype == torch::kBFloat16) {
      moe_plain8_a8_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
          a_c.data_ptr<int8_t>(), sc_c.data_ptr<float>(), q_c.data_ptr<uint8_t>(),
          off_ptr, cid_ptr, sr_c.data_ptr<float>(),
          sid_c.data_ptr<int32_t>(), eid_c.data_ptr<int32_t>(), ntp_c.data_ptr<int32_t>(),
          tw_ptr, reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
          static_cast<int>(E), static_cast<int>(N), static_cast<int>(K),
          num_kb, static_cast<int>(eff_a8), static_cast<int>(num_valid_slots),
          static_cast<int>(a_row_div), static_cast<int>(block_size), num_n_ctas);
    } else if (out_dtype == torch::kFloat16) {
      moe_plain8_a8_kernel<__half><<<grid, block, 0, stream>>>(
          a_c.data_ptr<int8_t>(), sc_c.data_ptr<float>(), q_c.data_ptr<uint8_t>(),
          off_ptr, cid_ptr, sr_c.data_ptr<float>(),
          sid_c.data_ptr<int32_t>(), eid_c.data_ptr<int32_t>(), ntp_c.data_ptr<int32_t>(),
          tw_ptr, reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
          static_cast<int>(E), static_cast<int>(N), static_cast<int>(K),
          num_kb, static_cast<int>(eff_a8), static_cast<int>(num_valid_slots),
          static_cast<int>(a_row_div), static_cast<int>(block_size), num_n_ctas);
    } else {
      TORCH_CHECK(false, "moe_plain8_gemm_into (A8): unsupported out_dtype ", out_dtype);
    }
  } else {
    auto launch = [&](auto* x_ptr, auto* o_ptr) {
      using InT = std::remove_const_t<std::remove_pointer_t<decltype(x_ptr)>>;
      using OutT = std::remove_pointer_t<decltype(o_ptr)>;
      moe_plain8_a16_kernel<InT, OutT><<<grid, block, 0, stream>>>(
          x_ptr, q_c.data_ptr<uint8_t>(), off_ptr, cid_ptr, sr_c.data_ptr<float>(),
          sid_c.data_ptr<int32_t>(), eid_c.data_ptr<int32_t>(), ntp_c.data_ptr<int32_t>(),
          tw_ptr, o_ptr,
          static_cast<int>(E), static_cast<int>(N), static_cast<int>(K),
          static_cast<int>(num_valid_slots), static_cast<int>(a_row_div),
          static_cast<int>(block_size), num_n_ctas);
    };

    auto dispatch_out = [&](auto* x_ptr) {
      if (out_dtype == torch::kFloat32) launch(x_ptr, out.data_ptr<float>());
      else if (out_dtype == torch::kBFloat16) launch(x_ptr, reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()));
      else if (out_dtype == torch::kFloat16) launch(x_ptr, reinterpret_cast<__half*>(out.data_ptr<at::Half>()));
      else TORCH_CHECK(false, "moe_plain8_gemm_into (A16): unsupported out_dtype ", out_dtype);
    };

    if (a_c.scalar_type() == torch::kFloat32) dispatch_out(a_c.data_ptr<float>());
    else if (a_c.scalar_type() == torch::kBFloat16) dispatch_out(reinterpret_cast<const __nv_bfloat16*>(a_c.data_ptr<at::BFloat16>()));
    else if (a_c.scalar_type() == torch::kFloat16) dispatch_out(reinterpret_cast<const __half*>(a_c.data_ptr<at::Half>()));
    else TORCH_CHECK(false, "moe_plain8_gemm_into (A16): unsupported x dtype ", a_c.scalar_type());
  }
}

}  // namespace vllm_fitq
