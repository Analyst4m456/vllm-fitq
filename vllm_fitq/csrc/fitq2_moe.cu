// SPDX-License-Identifier: Apache-2.0
// Clean-room FITQ 2.0 Grouped MoE Kernel (M1 uniform code per MoE layer).
// Consumes vLLM moe_align_block_size tensors with native padded-slot skip,
// zero host sync, and 100% CUDA Graph compatibility.
#include "fitq2_decode.cuh"
#include "fitq2_ops.h"

#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace vllm_fitq {
namespace {

__device__ __forceinline__ void store_moe(float* p, int64_t i, float v) { p[i] = v; }
__device__ __forceinline__ void store_moe(__half* p, int64_t i, float v) { p[i] = __float2half_rn(v); }
__device__ __forceinline__ void store_moe(__nv_bfloat16* p, int64_t i, float v) { p[i] = __float2bfloat16_rn(v); }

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
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// Decode-oriented grouped MoE kernel (block_size <= 16):
// Only executes dp4a over valid non-padded token slots in the aligned block!
// Grid: (ceil(num_nt / 4), num_blocks_max), Block: (64)
template <int CodeId, typename OutT>
__global__ void moe_packed_gemv_block16_kernel(
    const int8_t* __restrict__ a_i8,                   // [A_rows, K]
    const float* __restrict__ scale,                   // [A_rows, num_kb]
    const float* __restrict__ s_tok,                   // [A_rows]
    const uint32_t* __restrict__ streams,              // [E, num_kt, num_nt, W]
    const float* __restrict__ s_row,                   // [E, N]
    const int32_t* __restrict__ sorted_token_ids,      // [num_blocks_max * block_size]
    const int32_t* __restrict__ expert_ids,            // [num_blocks_max]
    const int32_t* __restrict__ num_tokens_post_padded,// [1]
    const float* __restrict__ topk_weights,            // optional [num_valid_slots]
    OutT* __restrict__ out,                            // [num_valid_slots, N]
    int E,
    int N,
    int K,
    int num_kb,
    int kt_per_kb,
    int num_valid_slots,
    int a_row_div,
    int block_size,
    float unit) {
  using T = FitqCodeTraits<CodeId>;

  int bid_m = blockIdx.y;
  int total_padded = num_tokens_post_padded[0];
  int m_base = bid_m * block_size;
  if (m_base >= total_padded) return;

  int expert_id = expert_ids[bid_m];
  if (expert_id < 0 || expert_id >= E) return;

  int tid = threadIdx.x;  // 0..63
  int grp = tid >> 4;     // 0..3
  int r = tid & 15;       // 0..15

  int num_nt = N >> 4;
  int nt = blockIdx.x * 4 + grp;

  __shared__ int32_t s_slots[16];
  __shared__ int32_t s_arows[16];
  __shared__ int s_valid_cnt;
  __shared__ uint32_t smem_tile[4][48];

  if (tid == 0) {
    int cnt = 0;
    for (int i = 0; i < block_size; ++i) {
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
  if (valid_cnt == 0 || nt >= num_nt) return;

  uint32_t* my_tile = smem_tile[grp];
  int n_row = (nt << 4) + r;

  float acc_f[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc_f[i] = 0.0f;

  int64_t num_kt = K >> 4;
  int64_t kt_stride = static_cast<int64_t>(num_nt) * T::kW;
  const uint32_t* exp_streams = streams + static_cast<int64_t>(expert_id) * num_kt * kt_stride;
  const float* exp_srow = s_row + static_cast<int64_t>(expert_id) * N;
  const uint32_t* a_u32 = reinterpret_cast<const uint32_t*>(a_i8);
  int k_u32_stride = K >> 2;

  for (int kb = 0; kb < num_kb; ++kb) {
    int32_t blk_acc[16];
    for (int i = 0; i < valid_cnt; ++i) blk_acc[i] = 0;

    int kt_base = kb * kt_per_kb;
    for (int sub = 0; sub < kt_per_kb; ++sub) {
      int kt = kt_base + sub;
      const uint32_t* tile_src =
          exp_streams + static_cast<int64_t>(kt) * kt_stride + static_cast<int64_t>(nt) * T::kW;
#pragma unroll
      for (int i = r; i < T::kW; i += 16) my_tile[i] = tile_src[i];
      __syncwarp();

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
      __syncwarp();
    }

    for (int i = 0; i < valid_cnt; ++i) {
      float sc = scale[static_cast<int64_t>(s_arows[i]) * num_kb + kb];
      acc_f[i] = fmaf(static_cast<float>(blk_acc[i]), sc, acc_f[i]);
    }
  }

  float rs = exp_srow[n_row] * unit;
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

// Prefill-oriented grouped MoE INT8 Tensor Core kernel (block_size == 64):
// Grid: (ceil(N / 64), num_blocks_max), Block: (128).
template <int CodeId, typename OutT>
__global__ void moe_packed_gemm_mma64_kernel(
    const int8_t* __restrict__ a_i8,
    const float* __restrict__ scale,
    const float* __restrict__ s_tok,
    const uint32_t* __restrict__ streams,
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
    float unit) {
  using T = FitqCodeTraits<CodeId>;

  int bid_m = blockIdx.y;
  if (bid_m * 64 >= num_tokens_post_padded[0]) return;
  int expert_id = expert_ids[bid_m];
  if (expert_id < 0 || expert_id >= E) return;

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

  int block_n = blockIdx.x * kBN;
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
  const uint32_t* exp_streams = streams + static_cast<int64_t>(expert_id) * num_kt * kt_stride;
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
  auto a_c = a_i8.contiguous();
  auto sc_c = scale.contiguous();
  auto st_c = s_tok.contiguous();
  auto w_c = streams.contiguous();
  auto sr_c = s_row.contiguous();
  auto sid_c = sorted_token_ids.to(torch::kInt32).contiguous();
  auto eid_c = expert_ids.to(torch::kInt32).contiguous();
  auto ntp_c = num_tokens_post_padded.to(torch::kInt32).contiguous();

  TORCH_CHECK(w_c.dim() == 4, "moe_packed_gemm: streams must be [E, K/16, N/16, W]");
  int64_t E = w_c.size(0);
  int64_t K = w_c.size(1) * 16;
  int64_t num_nt = w_c.size(2);
  int64_t N = num_nt * 16;
  int64_t num_valid_slots = num_valid_tokens * top_k;
  int64_t num_blocks_max = eid_c.size(0);

  auto out = torch::empty({num_valid_slots, N}, sr_c.options().dtype(out_dtype));
  if (num_valid_slots == 0 || num_blocks_max == 0) return out;

  const float* tw_ptr = nullptr;
  torch::Tensor tw_c;
  if (topk_weights.has_value()) {
    tw_c = topk_weights->to(torch::kFloat32).contiguous();
    tw_ptr = tw_c.data_ptr<float>();
  }

  int64_t eff_a8 = (a8_block_size <= 0) ? K : a8_block_size;
  int num_kb = static_cast<int>(K / eff_a8);
  float unit_f = static_cast<float>(unit);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  bool use_mma = (block_size == 64) && ((K % 32) == 0) && ((eff_a8 % 32) == 0);
  TORCH_CHECK(use_mma || block_size <= 16,
              "moe_packed_gemm: block_size must be <= 16 (GEMV) or 64 (MMA), got ", block_size);

  FITQ_DISPATCH_CODE(code_id, {
    if (use_mma) {
      dim3 grid(static_cast<unsigned int>((N + 63) / 64), static_cast<unsigned int>(num_blocks_max));
      dim3 block(128);
      int k32_per_kb = static_cast<int>(eff_a8 / 32);
      if (out_dtype == torch::kFloat32) {
        moe_packed_gemm_mma64_kernel<kCode, float><<<grid, block, 0, stream>>>(
            a_c.data_ptr<int8_t>(), sc_c.data_ptr<float>(), st_c.data_ptr<float>(),
            reinterpret_cast<const uint32_t*>(w_c.data_ptr()), sr_c.data_ptr<float>(),
            sid_c.data_ptr<int32_t>(), eid_c.data_ptr<int32_t>(), ntp_c.data_ptr<int32_t>(),
            tw_ptr, out.data_ptr<float>(),
            static_cast<int>(E), static_cast<int>(N), static_cast<int>(K),
            num_kb, k32_per_kb, static_cast<int>(num_valid_slots), static_cast<int>(a_row_div), unit_f);
      } else if (out_dtype == torch::kBFloat16) {
        moe_packed_gemm_mma64_kernel<kCode, __nv_bfloat16><<<grid, block, 0, stream>>>(
            a_c.data_ptr<int8_t>(), sc_c.data_ptr<float>(), st_c.data_ptr<float>(),
            reinterpret_cast<const uint32_t*>(w_c.data_ptr()), sr_c.data_ptr<float>(),
            sid_c.data_ptr<int32_t>(), eid_c.data_ptr<int32_t>(), ntp_c.data_ptr<int32_t>(),
            tw_ptr, reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            static_cast<int>(E), static_cast<int>(N), static_cast<int>(K),
            num_kb, k32_per_kb, static_cast<int>(num_valid_slots), static_cast<int>(a_row_div), unit_f);
      } else if (out_dtype == torch::kFloat16) {
        moe_packed_gemm_mma64_kernel<kCode, __half><<<grid, block, 0, stream>>>(
            a_c.data_ptr<int8_t>(), sc_c.data_ptr<float>(), st_c.data_ptr<float>(),
            reinterpret_cast<const uint32_t*>(w_c.data_ptr()), sr_c.data_ptr<float>(),
            sid_c.data_ptr<int32_t>(), eid_c.data_ptr<int32_t>(), ntp_c.data_ptr<int32_t>(),
            tw_ptr, reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
            static_cast<int>(E), static_cast<int>(N), static_cast<int>(K),
            num_kb, k32_per_kb, static_cast<int>(num_valid_slots), static_cast<int>(a_row_div), unit_f);
      } else {
        TORCH_CHECK(false, "moe_packed_gemm: unsupported out_dtype");
      }
    } else {
      dim3 grid(static_cast<unsigned int>((num_nt + 3) / 4), static_cast<unsigned int>(num_blocks_max));
      dim3 block(64);
      int kt_per_kb = static_cast<int>(eff_a8 / 16);
      if (out_dtype == torch::kFloat32) {
        moe_packed_gemv_block16_kernel<kCode, float><<<grid, block, 0, stream>>>(
            a_c.data_ptr<int8_t>(), sc_c.data_ptr<float>(), st_c.data_ptr<float>(),
            reinterpret_cast<const uint32_t*>(w_c.data_ptr()), sr_c.data_ptr<float>(),
            sid_c.data_ptr<int32_t>(), eid_c.data_ptr<int32_t>(), ntp_c.data_ptr<int32_t>(),
            tw_ptr, out.data_ptr<float>(),
            static_cast<int>(E), static_cast<int>(N), static_cast<int>(K),
            num_kb, kt_per_kb, static_cast<int>(num_valid_slots), static_cast<int>(a_row_div),
            static_cast<int>(block_size), unit_f);
      } else if (out_dtype == torch::kBFloat16) {
        moe_packed_gemv_block16_kernel<kCode, __nv_bfloat16><<<grid, block, 0, stream>>>(
            a_c.data_ptr<int8_t>(), sc_c.data_ptr<float>(), st_c.data_ptr<float>(),
            reinterpret_cast<const uint32_t*>(w_c.data_ptr()), sr_c.data_ptr<float>(),
            sid_c.data_ptr<int32_t>(), eid_c.data_ptr<int32_t>(), ntp_c.data_ptr<int32_t>(),
            tw_ptr, reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            static_cast<int>(E), static_cast<int>(N), static_cast<int>(K),
            num_kb, kt_per_kb, static_cast<int>(num_valid_slots), static_cast<int>(a_row_div),
            static_cast<int>(block_size), unit_f);
      } else if (out_dtype == torch::kFloat16) {
        moe_packed_gemv_block16_kernel<kCode, __half><<<grid, block, 0, stream>>>(
            a_c.data_ptr<int8_t>(), sc_c.data_ptr<float>(), st_c.data_ptr<float>(),
            reinterpret_cast<const uint32_t*>(w_c.data_ptr()), sr_c.data_ptr<float>(),
            sid_c.data_ptr<int32_t>(), eid_c.data_ptr<int32_t>(), ntp_c.data_ptr<int32_t>(),
            tw_ptr, reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
            static_cast<int>(E), static_cast<int>(N), static_cast<int>(K),
            num_kb, kt_per_kb, static_cast<int>(num_valid_slots), static_cast<int>(a_row_div),
            static_cast<int>(block_size), unit_f);
      } else {
        TORCH_CHECK(false, "moe_packed_gemm: unsupported out_dtype");
      }
    }
  });

  return out;
}

}  // namespace vllm_fitq
