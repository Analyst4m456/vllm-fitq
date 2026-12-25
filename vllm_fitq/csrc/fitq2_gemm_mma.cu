// SPDX-License-Identifier: Apache-2.0
// Clean-room FITQ 2.0 Regime B (prefill / batch) sm_80+ INT8 Tensor Core GEMM
// using mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 with Block-128 scale folding.
#include "fitq2_decode.cuh"
#include "fitq2_ops.h"

#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace vllm_fitq {
namespace {

__device__ __forceinline__ void store_elem(float* p, int64_t i, float v) { p[i] = v; }
__device__ __forceinline__ void store_elem(__half* p, int64_t i, float v) { p[i] = __float2half_rn(v); }
__device__ __forceinline__ void store_elem(__nv_bfloat16* p, int64_t i, float v) { p[i] = __float2bfloat16_rn(v); }

__device__ __forceinline__ void mma_m16n8k32_s8(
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

// CTA tile: BM=64, BN=64, BK=32; 4 warps (128 threads), arranged 2 (M) x 2 (N).
// Each warp owns a 32x32 output subtile = 2 M-tiles (m16) x 4 N-tiles (n8).
// Each K=32 step decodes 8 16x16 FITQ tiles (4 n_tiles x 2 k_tiles) across all 128 threads in parallel.
template <int CodeId, typename OutT>
__global__ void packed_gemm_mma_kernel(
    const int8_t* __restrict__ a_i8,      // [M, K]
    const float* __restrict__ scale,      // [M, num_kb]
    const float* __restrict__ s_tok,      // [M]
    const uint32_t* __restrict__ streams, // [num_kt, num_nt, W]
    const float* __restrict__ s_row,      // [N]
    OutT* __restrict__ out,               // [M, N]
    int M,
    int N,
    int K,
    int num_kb,
    int k32_per_kb,
    float unit) {
  using T = FitqCodeTraits<CodeId>;

  constexpr int kBM = 64;
  constexpr int kBN = 64;
  constexpr int kSmStride = 9;  // 8 u32 (32 int8) + 1 pad u32 to prevent smem bank conflicts

  __shared__ uint32_t smem_A[kBM][kSmStride];
  __shared__ uint32_t smem_B[kBN][kSmStride];
  __shared__ uint32_t smem_W[4][2][48];  // 4 warps x 2 k_tiles x up to 48 u32 words

  int tid = threadIdx.x;       // 0..127
  int warp_id = tid >> 5;      // 0..3
  int lane = tid & 31;         // 0..31
  int gid = lane >> 2;         // 0..7
  int tid4 = lane & 3;         // 0..3

  int block_m = blockIdx.y * kBM;
  int block_n = blockIdx.x * kBN;
  int nt_base = block_n >> 4;
  int num_nt = N >> 4;

  int warp_m = (warp_id >> 1) * 32;  // 0 or 32
  int warp_n = (warp_id & 1) * 32;   // 0 or 32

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

  const uint32_t* a_u32 = reinterpret_cast<const uint32_t*>(a_i8);
  int k_u32_stride = K >> 2;
  int64_t kt_stride = static_cast<int64_t>(num_nt) * T::kW;

  // Each warp decodes 1 n_tile (16 rows) x 2 k_tiles (32 cols) per k32 step.
  int my_nt = nt_base + warp_id;
  int half_id = lane >> 4;  // 0 => kt0, 1 => kt1
  int tile_r = lane & 15;   // 0..15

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
      int k_u32_off = kt0 << 2;  // 16 int8 per k_tile => 4 u32 per k_tile

      // 1. Load A tile [64, 32] int8 = 512 u32 across 128 threads (4 u32 per thread).
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        int elem = tid + u * 128;  // 0..511
        int am = elem >> 3;        // 0..63
        int ak = elem & 7;         // 0..7
        int gm = block_m + am;
        smem_A[am][ak] = (gm < M) ? a_u32[static_cast<int64_t>(gm) * k_u32_stride + k_u32_off + ak] : 0u;
      }

      // 2. Load raw FITQ streams for my_nt at kt0 and kt0+1, then decode all 64x32 weights in parallel.
      if (my_nt < num_nt) {
        const uint32_t* src0 =
            streams + static_cast<int64_t>(kt0) * kt_stride + static_cast<int64_t>(my_nt) * T::kW;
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

      // 3. Load A & B fragments and execute 2x4 = 8 INT8 Tensor Core mma.sync.m16n8k32 instructions.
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
          mma_m16n8k32_s8(
              acc_i[mi][ni][0], acc_i[mi][ni][1], acc_i[mi][ni][2], acc_i[mi][ni][3],
              a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
              b_frag[ni][0], b_frag[ni][1]);
        }
      }

      __syncthreads();
    }

    // 4. Fold Block-128 int32 dot sums into FP32 accumulators ONCE per 128 K.
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      int gm0 = block_m + warp_m + mi * 16 + gid;
      int gm1 = gm0 + 8;
      float sc0 = (gm0 < M) ? scale[static_cast<int64_t>(gm0) * num_kb + kb] : 0.0f;
      float sc1 = (gm1 < M) ? scale[static_cast<int64_t>(gm1) * num_kb + kb] : 0.0f;
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        acc_f[mi][ni][0] = fmaf(static_cast<float>(acc_i[mi][ni][0]), sc0, acc_f[mi][ni][0]);
        acc_f[mi][ni][1] = fmaf(static_cast<float>(acc_i[mi][ni][1]), sc0, acc_f[mi][ni][1]);
        acc_f[mi][ni][2] = fmaf(static_cast<float>(acc_i[mi][ni][2]), sc1, acc_f[mi][ni][2]);
        acc_f[mi][ni][3] = fmaf(static_cast<float>(acc_i[mi][ni][3]), sc1, acc_f[mi][ni][3]);
      }
    }
  }

  // 5. Factored-centre epilogue: y_rot[m, n] = (s_row[n] * unit) * (acc_f - centre_eff * S_tok[m]).
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    int gm0 = block_m + warp_m + mi * 16 + gid;
    int gm1 = gm0 + 8;
    float st0 = (gm0 < M) ? s_tok[gm0] : 0.0f;
    float st1 = (gm1 < M) ? s_tok[gm1] : 0.0f;

#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      int gn0 = block_n + warp_n + ni * 8 + 2 * tid4;
      int gn1 = gn0 + 1;
      if (gn0 < N) {
        float rs0 = s_row[gn0] * unit;
        if (gm0 < M) {
          store_elem(out, static_cast<int64_t>(gm0) * N + gn0,
                     rs0 * fmaf(-T::kCentreEff, st0, acc_f[mi][ni][0]));
        }
        if (gm1 < M) {
          store_elem(out, static_cast<int64_t>(gm1) * N + gn0,
                     rs0 * fmaf(-T::kCentreEff, st1, acc_f[mi][ni][2]));
        }
      }
      if (gn1 < N) {
        float rs1 = s_row[gn1] * unit;
        if (gm0 < M) {
          store_elem(out, static_cast<int64_t>(gm0) * N + gn1,
                     rs1 * fmaf(-T::kCentreEff, st0, acc_f[mi][ni][1]));
        }
        if (gm1 < M) {
          store_elem(out, static_cast<int64_t>(gm1) * N + gn1,
                     rs1 * fmaf(-T::kCentreEff, st1, acc_f[mi][ni][3]));
        }
      }
    }
  }
}

}  // namespace

torch::Tensor packed_gemm_mma(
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
              "packed_gemm_mma: inputs must be CUDA");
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
  TORCH_CHECK(num_kt * 16 == K, "packed_gemm_mma: K mismatch");

  int64_t eff_a8 = (a8_block_size <= 0) ? K : a8_block_size;
  // Fall back to dp4a GEMV if K or a8_block_size is not a multiple of 32.
  if ((K % 32) != 0 || (eff_a8 % 32) != 0) {
    return packed_gemv(a_c, sc_c, st_c, w_c, sr_c, code_id, unit, a8_block_size, out_dtype);
  }

  auto out = torch::empty({M, N}, sr_c.options().dtype(out_dtype));
  if (M == 0) return out;

  int num_kb = static_cast<int>(K / eff_a8);
  int k32_per_kb = static_cast<int>(eff_a8 / 32);
  float unit_f = static_cast<float>(unit);

  dim3 grid(static_cast<unsigned int>((N + 63) / 64), static_cast<unsigned int>((M + 63) / 64));
  dim3 block(128);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  FITQ_DISPATCH_CODE(code_id, {
    if (out_dtype == torch::kFloat32) {
      packed_gemm_mma_kernel<kCode, float><<<grid, block, 0, stream>>>(
          a_c.data_ptr<int8_t>(), sc_c.data_ptr<float>(), st_c.data_ptr<float>(),
          reinterpret_cast<const uint32_t*>(w_c.data_ptr()), sr_c.data_ptr<float>(),
          out.data_ptr<float>(),
          static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
          num_kb, k32_per_kb, unit_f);
    } else if (out_dtype == torch::kBFloat16) {
      packed_gemm_mma_kernel<kCode, __nv_bfloat16><<<grid, block, 0, stream>>>(
          a_c.data_ptr<int8_t>(), sc_c.data_ptr<float>(), st_c.data_ptr<float>(),
          reinterpret_cast<const uint32_t*>(w_c.data_ptr()), sr_c.data_ptr<float>(),
          reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
          static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
          num_kb, k32_per_kb, unit_f);
    } else if (out_dtype == torch::kFloat16) {
      packed_gemm_mma_kernel<kCode, __half><<<grid, block, 0, stream>>>(
          a_c.data_ptr<int8_t>(), sc_c.data_ptr<float>(), st_c.data_ptr<float>(),
          reinterpret_cast<const uint32_t*>(w_c.data_ptr()), sr_c.data_ptr<float>(),
          reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
          static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
          num_kb, k32_per_kb, unit_f);
    } else {
      TORCH_CHECK(false, "packed_gemm_mma: unsupported out_dtype ", out_dtype);
    }
  });

  return out;
}

}  // namespace vllm_fitq
