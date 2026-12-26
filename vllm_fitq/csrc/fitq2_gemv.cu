// SPDX-License-Identifier: Apache-2.0
// Independent FITQ 2.0 Regime A (decode, M <= 4/8) Zero-SMEM Direct-LDG Hybrid Split-K
// dp4a GEMV, block-dot conformance kernel, unrotated A16 matmul, plain8, packed dequant,
// and Zero-SMEM vectorized int8row/packedrow LM-head kernels (P1 V3).
#include "fitq2_decode.cuh"
#include "fitq2_ops.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <type_traits>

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

__device__ __forceinline__ float load_f32(const float* p, int64_t i) { return p[i]; }
__device__ __forceinline__ float load_f32(const __half* p, int64_t i) { return __half2float(p[i]); }
__device__ __forceinline__ float load_f32(const __nv_bfloat16* p, int64_t i) { return __bfloat162float(p[i]); }

__device__ __forceinline__ void store_f32(float* p, int64_t i, float v) { p[i] = v; }
__device__ __forceinline__ void store_f32(__half* p, int64_t i, float v) { p[i] = __float2half_rn(v); }
__device__ __forceinline__ void store_f32(__nv_bfloat16* p, int64_t i, float v) { p[i] = __float2bfloat16_rn(v); }

__device__ __forceinline__ void load_f32x4(
    const float* __restrict__ p, float& v0, float& v1, float& v2, float& v3, bool aligned) {
  if (aligned) {
    float4 f = __ldg(reinterpret_cast<const float4*>(p));
    v0 = f.x; v1 = f.y; v2 = f.z; v3 = f.w;
  } else {
    v0 = __ldg(p + 0); v1 = __ldg(p + 1); v2 = __ldg(p + 2); v3 = __ldg(p + 3);
  }
}

__device__ __forceinline__ void load_f32x4(
    const __nv_bfloat16* __restrict__ p, float& v0, float& v1, float& v2, float& v3, bool aligned) {
  if (aligned) {
    uint2 u = __ldg(reinterpret_cast<const uint2*>(p));
    float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    v0 = f01.x; v1 = f01.y; v2 = f23.x; v3 = f23.y;
  } else {
    v0 = __bfloat162float(__ldg(p + 0)); v1 = __bfloat162float(__ldg(p + 1));
    v2 = __bfloat162float(__ldg(p + 2)); v3 = __bfloat162float(__ldg(p + 3));
  }
}

__device__ __forceinline__ void load_f32x4(
    const __half* __restrict__ p, float& v0, float& v1, float& v2, float& v3, bool aligned) {
  if (aligned) {
    uint2 u = __ldg(reinterpret_cast<const uint2*>(p));
    float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    v0 = f01.x; v1 = f01.y; v2 = f23.x; v3 = f23.y;
  } else {
    v0 = __half2float(__ldg(p + 0)); v1 = __half2float(__ldg(p + 1));
    v2 = __half2float(__ldg(p + 2)); v3 = __half2float(__ldg(p + 3));
  }
}

__device__ __forceinline__ void load_f32x4_dyn(
    const void* __restrict__ base, int dtype_code, int64_t off,
    float& v0, float& v1, float& v2, float& v3, bool aligned) {
  if (dtype_code == 1) {
    load_f32x4(reinterpret_cast<const __nv_bfloat16*>(base) + off, v0, v1, v2, v3, aligned);
  } else if (dtype_code == 2) {
    load_f32x4(reinterpret_cast<const __half*>(base) + off, v0, v1, v2, v3, aligned);
  } else {
    load_f32x4(reinterpret_cast<const float*>(base) + off, v0, v1, v2, v3, aligned);
  }
}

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

__device__ __forceinline__ void store_f32x4(
    float* __restrict__ p, float v0, float v1, float v2, float v3, bool aligned) {
  if (aligned) {
    *reinterpret_cast<float4*>(p) = make_float4(v0, v1, v2, v3);
  } else {
    p[0] = v0; p[1] = v1; p[2] = v2; p[3] = v3;
  }
}

__device__ __forceinline__ void store_f32x4(
    __nv_bfloat16* __restrict__ p, float v0, float v1, float v2, float v3, bool aligned) {
  if (aligned) {
    __nv_bfloat162 b01 = __floats2bfloat162_rn(v0, v1);
    __nv_bfloat162 b23 = __floats2bfloat162_rn(v2, v3);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&b01);
    u.y = *reinterpret_cast<const uint32_t*>(&b23);
    *reinterpret_cast<uint2*>(p) = u;
  } else {
    p[0] = __float2bfloat16_rn(v0); p[1] = __float2bfloat16_rn(v1);
    p[2] = __float2bfloat16_rn(v2); p[3] = __float2bfloat16_rn(v3);
  }
}

__device__ __forceinline__ void store_f32x4(
    __half* __restrict__ p, float v0, float v1, float v2, float v3, bool aligned) {
  if (aligned) {
    __half2 h01 = __floats2half2_rn(v0, v1);
    __half2 h23 = __floats2half2_rn(v2, v3);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&h01);
    u.y = *reinterpret_cast<const uint32_t*>(&h23);
    *reinterpret_cast<uint2*>(p) = u;
  } else {
    p[0] = __float2half_rn(v0); p[1] = __float2half_rn(v1);
    p[2] = __float2half_rn(v2); p[3] = __float2half_rn(v3);
  }
}

int scalar_type_to_code(c10::ScalarType dt) {
  if (dt == torch::kFloat32) return 0;
  if (dt == torch::kBFloat16) return 1;
  if (dt == torch::kFloat16) return 2;
  TORCH_CHECK(false, "Unsupported float dtype: ", dt);
}

constexpr int kGemvMaxM = 8;

// Portable hybrid Split-K selector for packed_gemv V3 (zero hardcoded SM count!).
// Picks (cta_splits in {1,4,8} for M==1 or {1,4} for M>1, global_sk >= 1) balancing
// wave efficiency, warp occupancy, K-balance, and reduction kernel overhead under resident-wave cap.
void choose_split_k_v3(
    int M,
    int n_blocks,
    int num_kb,
    int num_kt,
    int W_code,
    int sm_count,
    int& out_cta_splits,
    int& out_global_sk) {
  if (num_kt < 4) {
    out_cta_splits = 1;
    out_global_sk = 1;
    return;
  }
  int tiles_per_block = (W_code >= 16) ? 1 : 2;
  float w_mb = static_cast<float>(static_cast<int64_t>(num_kt) * n_blocks * tiles_per_block * W_code * 4) / 1e6f;

  // Wide N: favor zero-reduction CTA-internal Split-K (global_sk == 1) when wave balance is strong!
  const int cands_m1[3] = {1, 4, 8};
  const int cands_mn[2] = {1, 4};
  const int* cands = (M == 1) ? cands_m1 : cands_mn;
  int n_cands = (M == 1) ? 3 : 2;

  float best_score = 1e30f;
  int best_cta = 1;
  int best_gsk = 1;

  for (int ci = 0; ci < n_cands; ++ci) {
    int cs = cands[ci];
    if (cs > num_kt) continue;
    // Cap total CTAs at 8 * sm_count (prevents multi-wave stall like 2048 > 2016 on 126 SMs!).
    int max_gsk_ctas = std::max(1, (8 * sm_count) / std::max(1, n_blocks));
    int max_gsk_k = std::max(1, num_kt / std::max(2, 2 * cs));
    int max_gsk = std::min({max_gsk_ctas, max_gsk_k, 32});
    // For wide N (n_blocks >= 3*sm_count), global_sk=1 avoids the ~2.5 us reduction launch.
    if (n_blocks >= 3 * sm_count) {
      max_gsk = std::min(max_gsk, 2);
    }

    for (int gsk = 1; gsk <= max_gsk; ++gsk) {
      int total_splits = cs * gsk;
      if (total_splits > num_kt) break;
      int total_ctas = n_blocks * gsk;
      int total_warps = total_ctas * cs;
      float warps_per_sm = static_cast<float>(total_warps) / static_cast<float>(sm_count);
      if (warps_per_sm > 48.0f && gsk > 1) break;

      int waves = (total_ctas + sm_count - 1) / sm_count;
      float wave_eff = static_cast<float>(total_ctas) / static_cast<float>(waves * sm_count);
      float occ_eff = warps_per_sm / (warps_per_sm + 5.0f);

      float k_eff;
      float kb_pen = 1.0f;
      if (total_splits <= num_kb) {
        int max_kb = (num_kb + total_splits - 1) / total_splits;
        k_eff = static_cast<float>(num_kb) / static_cast<float>(total_splits * max_kb);
      } else {
        int max_kt = (num_kt + total_splits - 1) / total_splits;
        k_eff = static_cast<float>(num_kt) / static_cast<float>(total_splits * max_kt);
        if (num_kb >= 4) kb_pen = 1.06f;
      }

      // Global Split-K pays a 2nd kernel launch + partial write/read overhead; CTA split pays only ~100 ns.
      float cta_pen = (cs == 1) ? 1.0f : (1.01f + 0.002f * static_cast<float>(cs));
      float red_pen = (gsk == 1)
                          ? 1.0f
                          : (1.08f + 0.12f / std::max(0.5f, w_mb) + 0.004f * static_cast<float>(gsk * M) / std::max(1.0f, w_mb));
      float score = (cta_pen * red_pen * kb_pen) / (occ_eff * wave_eff * k_eff);
      if (score < best_score) {
        best_score = score;
        best_cta = cs;
        best_gsk = gsk;
      }
    }
  }
  out_cta_splits = best_cta;
  out_global_sk = best_gsk;
}

// Legacy global-only Split-K selector for plain8_a8/a16 and packed_a16 GEMV.
int choose_split_k_global(int M, int n_blocks, int num_kb, int num_kt, int W_equiv, int sm_count) {
  if (num_kt < 8 || n_blocks >= 4 * sm_count) return 1;
  int max_sk_ctas = std::max(1, (8 * sm_count) / std::max(1, n_blocks));
  int max_sk_k = std::max(1, num_kt / ((n_blocks < sm_count) ? 4 : 8));
  int max_sk = std::min({max_sk_ctas, max_sk_k, 32});
  if (max_sk <= 1) return 1;

  float w_mb = static_cast<float>(static_cast<int64_t>(num_kt) * n_blocks * 4 * W_equiv * 4) / 1e6f;
  float best_score = 1e30f;
  int best_sk = 1;
  for (int sk = 1; sk <= max_sk; ++sk) {
    int total_ctas = n_blocks * sk;
    int waves = (total_ctas + sm_count - 1) / sm_count;
    float wave_eff = static_cast<float>(total_ctas) / static_cast<float>(waves * sm_count);
    float ctas_per_sm = static_cast<float>(total_ctas) / static_cast<float>(sm_count);
    float occ_eff = ctas_per_sm / (ctas_per_sm + 2.0f);
    float k_eff = (sk <= num_kb)
                      ? (static_cast<float>(num_kb) / static_cast<float>(sk * ((num_kb + sk - 1) / sk)))
                      : (static_cast<float>(num_kt) / static_cast<float>(sk * ((num_kt + sk - 1) / sk)));
    float red_pen = (sk == 1) ? 1.0f : (1.06f + 0.005f * static_cast<float>(sk * M) / std::max(1.0f, w_mb));
    float score = red_pen / (occ_eff * wave_eff * k_eff);
    if (score < best_score) {
      best_score = score;
      best_sk = sk;
    }
  }
  return best_sk;
}

// Coalesced deterministic Split-K reduction + factored-centre epilogue.
template <typename OutT>
__global__ void splitk_reduce_epilogue_kernel(
    const float* __restrict__ partial,   // [split_k, M, N]
    const float* __restrict__ s_row,     // [N]
    const float* __restrict__ s_tok,     // [M] or nullptr
    OutT* __restrict__ out,              // [M, N]
    int M,
    int N,
    int split_k,
    float unit,
    float centre_eff) {
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  int m = blockIdx.y;
  if (n >= N || m >= M) return;

  int64_t stride = static_cast<int64_t>(M) * N;
  const float* p = partial + static_cast<int64_t>(m) * N + n;
  float sum = 0.0f;
#pragma unroll 4
  for (int s = 0; s < split_k; ++s) {
    sum += p[static_cast<int64_t>(s) * stride];
  }
  float row_scale = s_row[n] * unit;
  float val = (s_tok != nullptr) ? (row_scale * fmaf(-centre_eff, s_tok[m], sum))
                                 : (row_scale * sum);
  store_f32(out, static_cast<int64_t>(m) * N + n, val);
}

void launch_splitk_reduce(
    const torch::Tensor& partial,
    const torch::Tensor& s_row,
    const float* s_tok_ptr,
    torch::Tensor& out,
    int M,
    int N,
    int split_k,
    float unit,
    float centre_eff,
    c10::ScalarType out_dtype,
    cudaStream_t stream) {
  int threads = (N >= 16384) ? 128 : 64;
  dim3 grid(static_cast<unsigned int>((N + threads - 1) / threads), static_cast<unsigned int>(M));
  if (out_dtype == torch::kFloat32) {
    splitk_reduce_epilogue_kernel<float><<<grid, threads, 0, stream>>>(
        partial.data_ptr<float>(), s_row.data_ptr<float>(), s_tok_ptr,
        out.data_ptr<float>(), M, N, split_k, unit, centre_eff);
  } else if (out_dtype == torch::kBFloat16) {
    splitk_reduce_epilogue_kernel<__nv_bfloat16><<<grid, threads, 0, stream>>>(
        partial.data_ptr<float>(), s_row.data_ptr<float>(), s_tok_ptr,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), M, N, split_k, unit, centre_eff);
  } else if (out_dtype == torch::kFloat16) {
    splitk_reduce_epilogue_kernel<__half><<<grid, threads, 0, stream>>>(
        partial.data_ptr<float>(), s_row.data_ptr<float>(), s_tok_ptr,
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()), M, N, split_k, unit, centre_eff);
  } else {
    TORCH_CHECK(false, "launch_splitk_reduce: unsupported out_dtype ", out_dtype);
  }
}

// ============================================================================
// Regime A V3: Zero-SMEM Direct-LDG + Continuous 2-Stage Register Prefetch +
// Literal 0xFFFFFFFFu Shuffle + Hybrid CTA-Internal / Global Split-K GEMV.
// - W >= 16 (fq2..fq6): 1 CTA = 1 nt; half 0 = even sub, half 1 = odd sub (2x CTAs,
//   32B L1 coalescing on a_i8, exact int32 block-dot sum via 1 SHFL.BFLY/kb!).
// - W <  16 (fq0p5..fq1p75): 1 CTA = 2 nt; nt_clamped keeps all 32 lanes converged.
// ============================================================================
template <int CodeId, int MStatic, int kCtaSplits>
struct GemvLaunchCfg {
  static constexpr int kMinBlocks =
      (MStatic == 1)
          ? ((kCtaSplits == 1)
                 ? 12
                 : ((kCtaSplits == 4)
                        ? 8
                        : ((FitqCodeTraits<CodeId>::kW > 32) ? 4 : 5)))
          : ((MStatic == 2)
                 ? ((kCtaSplits == 1) ? 10 : 6)
                 : ((MStatic == 4)
                        ? ((kCtaSplits == 1) ? 8 : 4)
                        : ((kCtaSplits == 1) ? 6 : 2)));
};

template <int CodeId, int MStatic, bool MExact, int kCtaSplits>
__global__ __launch_bounds__(32 * kCtaSplits, GemvLaunchCfg<CodeId, MStatic, kCtaSplits>::kMinBlocks)
void packed_gemv_v3_kernel(
    const int8_t* __restrict__ a_i8,      // [M, K] (guaranteed 16B aligned by host)
    const float* __restrict__ scale,      // [M, num_kb]
    const float* __restrict__ s_tok,      // [M]
    const uint32_t* __restrict__ streams, // [num_kt, num_nt, W]
    const float* __restrict__ s_row,      // [N]
    void* __restrict__ out_ptr,           // [M, N] (used when partial_ptr == nullptr)
    float* __restrict__ partial_ptr,      // [global_sk, M, N] or nullptr (global_sk == 1)
    int out_dtype_code,
    int M_dyn,
    int N,
    int K,
    int num_kb,
    int kt_per_kb,
    int global_sk,
    float unit) {
  using T = FitqCodeTraits<CodeId>;
  constexpr bool kSingleNt = (T::kW >= 16);

  int tid = threadIdx.x;
  int warp_id = tid >> 5;
  int lane = tid & 31;
  int half_id = lane >> 4;
  int r = lane & 15;

  int num_nt = N >> 4;
  int num_kt = K >> 4;
  int64_t kt_stride = static_cast<int64_t>(num_nt) * T::kW;
  const uint4* a_u4 = reinterpret_cast<const uint4*>(a_i8);
  int k_u4_stride = K >> 4;

  int split_idx = static_cast<int>(blockIdx.y);
  int my_split = split_idx * kCtaSplits + warp_id;
  int total_splits = global_sk * kCtaSplits;
  bool whole_kb_splits = (total_splits <= num_kb);

  float acc_f[MStatic];
#pragma unroll
  for (int m = 0; m < MStatic; ++m) acc_f[m] = 0.0f;

  if constexpr (kSingleNt) {
    int nt = static_cast<int>(blockIdx.x);
    if (nt >= num_nt) return;  // 100% CTA-uniform early exit
    const uint32_t* nt_base_ptr = streams + static_cast<int64_t>(nt) * T::kW;

    if (whole_kb_splits && kt_per_kb == 8) {
      int kb_start = (my_split * num_kb) / total_splits;
      int kb_end = ((my_split + 1) * num_kb) / total_splits;
      if (kb_start < kb_end) {
        const uint32_t* src_ptr =
            nt_base_ptr + static_cast<int64_t>((kb_start << 3) + half_id) * kt_stride;
        int64_t step2_stride = kt_stride << 1;
        FitqRawTile<CodeId> raw_cur = load_raw_tile_ldg<CodeId, true>(src_ptr, r);
        src_ptr += step2_stride;

        for (int kb = kb_start; kb < kb_end; ++kb) {
          int32_t blk_acc[MStatic];
#pragma unroll
          for (int m = 0; m < MStatic; ++m) blk_acc[m] = 0;
          int kt_kb = (kb << 3) + half_id;

#pragma unroll
          for (int u = 0; u < 4; ++u) {
            FitqRawTile<CodeId> raw_nxt{};
            if (u < 3 || kb + 1 < kb_end) {
              raw_nxt = load_raw_tile_ldg<CodeId, true>(src_ptr, r);
              src_ptr += step2_stride;
            }
            int kt_cur = kt_kb + (u << 1);
            uint4 a_reg[MStatic];
#pragma unroll
            for (int m = 0; m < MStatic; ++m) {
              if (MExact || m < M_dyn) {
                a_reg[m] = __ldg(a_u4 + static_cast<int64_t>(m) * k_u4_stride + kt_cur);
              }
            }
            uint32_t q4[4];
            decode_raw_tile_shfl<CodeId, true, 0xFFFFFFFFu>(raw_cur, r, q4);
#pragma unroll
            for (int m = 0; m < MStatic; ++m) {
              if (MExact || m < M_dyn) {
                int32_t d = blk_acc[m];
                d = __dp4a(static_cast<int>(q4[0]), static_cast<int>(a_reg[m].x), d);
                d = __dp4a(static_cast<int>(q4[1]), static_cast<int>(a_reg[m].y), d);
                d = __dp4a(static_cast<int>(q4[2]), static_cast<int>(a_reg[m].z), d);
                d = __dp4a(static_cast<int>(q4[3]), static_cast<int>(a_reg[m].w), d);
                blk_acc[m] = d;
              }
            }
            raw_cur = raw_nxt;
          }
#pragma unroll
          for (int m = 0; m < MStatic; ++m) {
            if (MExact || m < M_dyn) {
              int32_t d_sum = blk_acc[m] + __shfl_xor_sync(0xFFFFFFFFu, blk_acc[m], 16);
              if (half_id == 0) {
                float sc = __ldg(scale + static_cast<int64_t>(m) * num_kb + kb);
                acc_f[m] = fmaf(static_cast<float>(d_sum), sc, acc_f[m]);
              }
            }
          }
        }
      }
    } else {
      int kt_start = whole_kb_splits ? (((my_split * num_kb) / total_splits) * kt_per_kb)
                                     : ((my_split * num_kt) / total_splits);
      int kt_end = whole_kb_splits ? ((((my_split + 1) * num_kb) / total_splits) * kt_per_kb)
                                   : (((my_split + 1) * num_kt) / total_splits);
      if (kt_start < kt_end) {
        int32_t blk_acc[MStatic];
#pragma unroll
        for (int m = 0; m < MStatic; ++m) blk_acc[m] = 0;
        int cur_kb = (kt_start + half_id < kt_end) ? ((kt_start + half_id) / kt_per_kb) : -1;

        for (int kt0 = kt_start; kt0 < kt_end; kt0 += 2) {
          int kt = kt0 + half_id;
          bool in_rng = (kt < kt_end);
          int kt_safe = in_rng ? kt : (kt_end - 1);
          FitqRawTile<CodeId> raw =
              load_raw_tile_ldg<CodeId, true>(nt_base_ptr + static_cast<int64_t>(kt_safe) * kt_stride, r);
          uint32_t q4[4];
          decode_raw_tile_shfl<CodeId, true, 0xFFFFFFFFu>(raw, r, q4);
          if (in_rng) {
            int kb_here = kt / kt_per_kb;
            if (kb_here != cur_kb) {
#pragma unroll
              for (int m = 0; m < MStatic; ++m) {
                if (MExact || m < M_dyn) {
                  float sc = __ldg(scale + static_cast<int64_t>(m) * num_kb + cur_kb);
                  acc_f[m] = fmaf(static_cast<float>(blk_acc[m]), sc, acc_f[m]);
                  blk_acc[m] = 0;
                }
              }
              cur_kb = kb_here;
            }
#pragma unroll
            for (int m = 0; m < MStatic; ++m) {
              if (MExact || m < M_dyn) {
                uint4 a4 = __ldg(a_u4 + static_cast<int64_t>(m) * k_u4_stride + kt);
                int32_t d = blk_acc[m];
                d = __dp4a(static_cast<int>(q4[0]), static_cast<int>(a4.x), d);
                d = __dp4a(static_cast<int>(q4[1]), static_cast<int>(a4.y), d);
                d = __dp4a(static_cast<int>(q4[2]), static_cast<int>(a4.z), d);
                d = __dp4a(static_cast<int>(q4[3]), static_cast<int>(a4.w), d);
                blk_acc[m] = d;
              }
            }
          }
        }
        if (cur_kb >= 0) {
#pragma unroll
          for (int m = 0; m < MStatic; ++m) {
            if (MExact || m < M_dyn) {
              float sc = __ldg(scale + static_cast<int64_t>(m) * num_kb + cur_kb);
              acc_f[m] = fmaf(static_cast<float>(blk_acc[m]), sc, acc_f[m]);
            }
          }
        }
#pragma unroll
        for (int m = 0; m < MStatic; ++m) {
          if (MExact || m < M_dyn) {
            acc_f[m] += __shfl_xor_sync(0xFFFFFFFFu, acc_f[m], 16);
          }
        }
      }
    }

    int n_row = (nt << 4) + r;
    if constexpr (kCtaSplits > 1) {
      __shared__ float smem_red[kCtaSplits][MStatic][16];
      if (half_id == 0) {
#pragma unroll
        for (int m = 0; m < MStatic; ++m) {
          if (MExact || m < M_dyn) smem_red[warp_id][m][r] = acc_f[m];
        }
      }
      __syncthreads();
      if (warp_id == 0 && half_id == 0) {
        if (partial_ptr != nullptr) {
#pragma unroll
          for (int m = 0; m < MStatic; ++m) {
            if (MExact || m < M_dyn) {
              float sum = 0.0f;
#pragma unroll
              for (int s = 0; s < kCtaSplits; ++s) sum += smem_red[s][m][r];
              partial_ptr[(static_cast<int64_t>(split_idx) * M_dyn + m) * N + n_row] = sum;
            }
          }
        } else {
          float row_scale = s_row[n_row] * unit;
#pragma unroll
          for (int m = 0; m < MStatic; ++m) {
            if (MExact || m < M_dyn) {
              float sum = 0.0f;
#pragma unroll
              for (int s = 0; s < kCtaSplits; ++s) sum += smem_red[s][m][r];
              float val = row_scale * fmaf(-T::kCentreEff, s_tok[m], sum);
              store_f32_dyn(out_ptr, out_dtype_code, static_cast<int64_t>(m) * N + n_row, val);
            }
          }
        }
      }
    } else if (half_id == 0) {
      if (partial_ptr != nullptr) {
#pragma unroll
        for (int m = 0; m < MStatic; ++m) {
          if (MExact || m < M_dyn) {
            partial_ptr[(static_cast<int64_t>(split_idx) * M_dyn + m) * N + n_row] = acc_f[m];
          }
        }
      } else {
        float row_scale = s_row[n_row] * unit;
#pragma unroll
        for (int m = 0; m < MStatic; ++m) {
          if (MExact || m < M_dyn) {
            float val = row_scale * fmaf(-T::kCentreEff, s_tok[m], acc_f[m]);
            store_f32_dyn(out_ptr, out_dtype_code, static_cast<int64_t>(m) * N + n_row, val);
          }
        }
      }
    }
  } else {
    // W < 16 (fq0p5..fq1p75): 1 CTA = 2 contiguous nt tiles (preserves 32B/64B sector coalescing!).
    int nt0 = static_cast<int>(blockIdx.x) << 1;
    if (nt0 >= num_nt) return;
    int nt_valid = min(2, num_nt - nt0);
    int nt_clamped = (half_id < nt_valid) ? half_id : 0;
    bool active_lane = (half_id < nt_valid);
    const uint32_t* nt_base_ptr = streams + static_cast<int64_t>(nt0 + nt_clamped) * T::kW;

    if (whole_kb_splits && kt_per_kb == 8) {
      int kb_start = (my_split * num_kb) / total_splits;
      int kb_end = ((my_split + 1) * num_kb) / total_splits;
      if (kb_start < kb_end) {
        const uint32_t* src_ptr = nt_base_ptr + static_cast<int64_t>(kb_start << 3) * kt_stride;
        FitqRawTile<CodeId> raw_cur = load_raw_tile_ldg<CodeId, true>(src_ptr, r);
        src_ptr += kt_stride;

        for (int kb = kb_start; kb < kb_end; ++kb) {
          int32_t blk_acc[MStatic];
#pragma unroll
          for (int m = 0; m < MStatic; ++m) blk_acc[m] = 0;
          int kt_kb = kb << 3;

#pragma unroll
          for (int sub = 0; sub < 8; ++sub) {
            FitqRawTile<CodeId> raw_nxt{};
            if (sub < 7 || kb + 1 < kb_end) {
              raw_nxt = load_raw_tile_ldg<CodeId, true>(src_ptr, r);
              src_ptr += kt_stride;
            }
            uint4 a_reg[MStatic];
#pragma unroll
            for (int m = 0; m < MStatic; ++m) {
              if (MExact || m < M_dyn) {
                a_reg[m] = __ldg(a_u4 + static_cast<int64_t>(m) * k_u4_stride + (kt_kb + sub));
              }
            }
            uint32_t q4[4];
            decode_raw_tile_shfl<CodeId, true, 0xFFFFFFFFu>(raw_cur, r, q4);
#pragma unroll
            for (int m = 0; m < MStatic; ++m) {
              if (MExact || m < M_dyn) {
                int32_t d = blk_acc[m];
                d = __dp4a(static_cast<int>(q4[0]), static_cast<int>(a_reg[m].x), d);
                d = __dp4a(static_cast<int>(q4[1]), static_cast<int>(a_reg[m].y), d);
                d = __dp4a(static_cast<int>(q4[2]), static_cast<int>(a_reg[m].z), d);
                d = __dp4a(static_cast<int>(q4[3]), static_cast<int>(a_reg[m].w), d);
                blk_acc[m] = d;
              }
            }
            raw_cur = raw_nxt;
          }
#pragma unroll
          for (int m = 0; m < MStatic; ++m) {
            if (MExact || m < M_dyn) {
              float sc = __ldg(scale + static_cast<int64_t>(m) * num_kb + kb);
              acc_f[m] = fmaf(static_cast<float>(blk_acc[m]), sc, acc_f[m]);
            }
          }
        }
      }
    } else {
      int kt_start = whole_kb_splits ? (((my_split * num_kb) / total_splits) * kt_per_kb)
                                     : ((my_split * num_kt) / total_splits);
      int kt_end = whole_kb_splits ? ((((my_split + 1) * num_kb) / total_splits) * kt_per_kb)
                                   : (((my_split + 1) * num_kt) / total_splits);
      if (kt_start < kt_end) {
        int32_t blk_acc[MStatic];
#pragma unroll
        for (int m = 0; m < MStatic; ++m) blk_acc[m] = 0;
        int kb = kt_start / kt_per_kb;
        int rem_in_kb = kt_per_kb - (kt_start % kt_per_kb);

        for (int kt = kt_start; kt < kt_end; ++kt) {
          FitqRawTile<CodeId> raw =
              load_raw_tile_ldg<CodeId, true>(nt_base_ptr + static_cast<int64_t>(kt) * kt_stride, r);
          uint32_t q4[4];
          decode_raw_tile_shfl<CodeId, true, 0xFFFFFFFFu>(raw, r, q4);
#pragma unroll
          for (int m = 0; m < MStatic; ++m) {
            if (MExact || m < M_dyn) {
              uint4 a4 = __ldg(a_u4 + static_cast<int64_t>(m) * k_u4_stride + kt);
              int32_t d = blk_acc[m];
              d = __dp4a(static_cast<int>(q4[0]), static_cast<int>(a4.x), d);
              d = __dp4a(static_cast<int>(q4[1]), static_cast<int>(a4.y), d);
              d = __dp4a(static_cast<int>(q4[2]), static_cast<int>(a4.z), d);
              d = __dp4a(static_cast<int>(q4[3]), static_cast<int>(a4.w), d);
              blk_acc[m] = d;
            }
          }
          if (--rem_in_kb == 0) {
#pragma unroll
            for (int m = 0; m < MStatic; ++m) {
              if (MExact || m < M_dyn) {
                float sc = __ldg(scale + static_cast<int64_t>(m) * num_kb + kb);
                acc_f[m] = fmaf(static_cast<float>(blk_acc[m]), sc, acc_f[m]);
                blk_acc[m] = 0;
              }
            }
            ++kb;
            rem_in_kb = kt_per_kb;
          }
        }
        if (rem_in_kb != kt_per_kb) {
#pragma unroll
          for (int m = 0; m < MStatic; ++m) {
            if (MExact || m < M_dyn) {
              float sc = __ldg(scale + static_cast<int64_t>(m) * num_kb + kb);
              acc_f[m] = fmaf(static_cast<float>(blk_acc[m]), sc, acc_f[m]);
            }
          }
        }
      }
    }

    int n_row = ((nt0 + nt_clamped) << 4) + r;
    if constexpr (kCtaSplits > 1) {
      __shared__ float smem_red[kCtaSplits][MStatic][32];
#pragma unroll
      for (int m = 0; m < MStatic; ++m) {
        if (MExact || m < M_dyn) smem_red[warp_id][m][lane] = acc_f[m];
      }
      __syncthreads();
      if (warp_id == 0 && active_lane) {
        if (partial_ptr != nullptr) {
#pragma unroll
          for (int m = 0; m < MStatic; ++m) {
            if (MExact || m < M_dyn) {
              float sum = 0.0f;
#pragma unroll
              for (int s = 0; s < kCtaSplits; ++s) sum += smem_red[s][m][lane];
              partial_ptr[(static_cast<int64_t>(split_idx) * M_dyn + m) * N + n_row] = sum;
            }
          }
        } else {
          float row_scale = s_row[n_row] * unit;
#pragma unroll
          for (int m = 0; m < MStatic; ++m) {
            if (MExact || m < M_dyn) {
              float sum = 0.0f;
#pragma unroll
              for (int s = 0; s < kCtaSplits; ++s) sum += smem_red[s][m][lane];
              float val = row_scale * fmaf(-T::kCentreEff, s_tok[m], sum);
              store_f32_dyn(out_ptr, out_dtype_code, static_cast<int64_t>(m) * N + n_row, val);
            }
          }
        }
      }
    } else if (active_lane) {
      if (partial_ptr != nullptr) {
#pragma unroll
        for (int m = 0; m < MStatic; ++m) {
          if (MExact || m < M_dyn) {
            partial_ptr[(static_cast<int64_t>(split_idx) * M_dyn + m) * N + n_row] = acc_f[m];
          }
        }
      } else {
        float row_scale = s_row[n_row] * unit;
#pragma unroll
        for (int m = 0; m < MStatic; ++m) {
          if (MExact || m < M_dyn) {
            float val = row_scale * fmaf(-T::kCentreEff, s_tok[m], acc_f[m]);
            store_f32_dyn(out_ptr, out_dtype_code, static_cast<int64_t>(m) * N + n_row, val);
          }
        }
      }
    }
  }
}

// ============================================================================
// Unrotated A16 packed GEMV V3 (rot_in == 1, M <= 4): Zero-SMEM Direct-LDG +
// 2-stage register prefetch + literal 0xFFFFFFFFu shuffle + Global Split-K.
// Grid: (ceil(num_nt / 4), split_k), Block: (64) = 2 independent warps, 0 barriers!
// ============================================================================
template <int CodeId, int MStatic, bool MExact>
__global__ __launch_bounds__(64, 16) void packed_a16_gemv_v3_kernel(
    const void* __restrict__ x_ptr,       // [M, K] (f32/bf16/f16)
    int in_dtype_code,
    const uint32_t* __restrict__ streams, // [num_kt, num_nt, W]
    const float* __restrict__ s_row,      // [N]
    void* __restrict__ out_ptr,           // [M, N] (used when partial_ptr == nullptr)
    float* __restrict__ partial_ptr,      // [split_k, M, N] or nullptr
    int out_dtype_code,
    int M_dyn,
    int N,
    int K,
    int split_k,
    float unit) {
  using T = FitqCodeTraits<CodeId>;

  int tid = threadIdx.x;
  int warp_id = tid >> 5;
  int lane = tid & 31;
  int nt_local = lane >> 4;
  int r = lane & 15;

  int num_nt = N >> 4;
  int nt0 = (static_cast<int>(blockIdx.x) << 2) + (warp_id << 1);
  if (nt0 >= num_nt) return;
  int nt_valid = min(2, num_nt - nt0);
  int nt_clamped = (nt_local < nt_valid) ? nt_local : 0;
  bool active_lane = (nt_local < nt_valid);

  int split_idx = static_cast<int>(blockIdx.y);
  int num_kt = K >> 4;
  int kt_start = (split_idx * num_kt) / split_k;
  int kt_end = ((split_idx + 1) * num_kt) / split_k;
  int64_t kt_stride = static_cast<int64_t>(num_nt) * T::kW;
  uintptr_t x_align_mask = (in_dtype_code == 0) ? 15u : 7u;
  bool x_aligned = ((reinterpret_cast<uintptr_t>(x_ptr) & x_align_mask) == 0u);

  float acc[MStatic];
#pragma unroll
  for (int m = 0; m < MStatic; ++m) acc[m] = 0.0f;

  if (kt_start < kt_end) {
    const uint32_t* src_ptr =
        streams + static_cast<int64_t>(kt_start) * kt_stride + static_cast<int64_t>(nt0 + nt_clamped) * T::kW;
    FitqRawTile<CodeId> raw_cur = load_raw_tile_ldg<CodeId, true>(src_ptr, r);
    src_ptr += kt_stride;

    for (int kt = kt_start; kt < kt_end; ++kt) {
      FitqRawTile<CodeId> raw_nxt{};
      if (kt + 1 < kt_end) {
        raw_nxt = load_raw_tile_ldg<CodeId, true>(src_ptr, r);
        src_ptr += kt_stride;
      }
      uint32_t q4[4];
      decode_raw_tile_shfl<CodeId, false, 0xFFFFFFFFu>(raw_cur, r, q4);
      int k_base = kt << 4;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint32_t qw = q4[j];
        float w0 = static_cast<float>((qw >> 0) & 0xFFu) - T::kCentre;
        float w1 = static_cast<float>((qw >> 8) & 0xFFu) - T::kCentre;
        float w2 = static_cast<float>((qw >> 16) & 0xFFu) - T::kCentre;
        float w3 = static_cast<float>((qw >> 24) & 0xFFu) - T::kCentre;
        int k_off = k_base + (j << 2);
#pragma unroll
        for (int m = 0; m < MStatic; ++m) {
          if (MExact || m < M_dyn) {
            float x0, x1, x2, x3;
            load_f32x4_dyn(x_ptr, in_dtype_code, static_cast<int64_t>(m) * K + k_off,
                           x0, x1, x2, x3, x_aligned);
            float a = acc[m];
            a = fmaf(w0, x0, a);
            a = fmaf(w1, x1, a);
            a = fmaf(w2, x2, a);
            a = fmaf(w3, x3, a);
            acc[m] = a;
          }
        }
      }
      raw_cur = raw_nxt;
    }
  }

  if (active_lane) {
    int n_row = ((nt0 + nt_clamped) << 4) + r;
    if (partial_ptr != nullptr) {
#pragma unroll
      for (int m = 0; m < MStatic; ++m) {
        if (MExact || m < M_dyn) {
          partial_ptr[(static_cast<int64_t>(split_idx) * M_dyn + m) * N + n_row] = acc[m];
        }
      }
    } else {
      float row_scale = s_row[n_row] * unit;
#pragma unroll
      for (int m = 0; m < MStatic; ++m) {
        if (MExact || m < M_dyn) {
          store_f32_dyn(out_ptr, out_dtype_code, static_cast<int64_t>(m) * N + n_row, row_scale * acc[m]);
        }
      }
    }
  }
}

// Coalesced N-slice dequant kernel for packed_a16_matmul (M > 4) and dequant_packed_weight.
template <int CodeId, typename OutT>
__global__ void dequant_packed_slice_kernel(
    const uint32_t* __restrict__ streams, // [num_kt, num_nt, W]
    const float* __restrict__ s_row,      // [N_total]
    OutT* __restrict__ w_out,             // [chunk_nt * 16, K]
    int nt_offset,
    int num_nt,
    int K,
    float unit) {
  using T = FitqCodeTraits<CodeId>;
  int local_nt = blockIdx.x;
  int kt = blockIdx.y;
  int r = threadIdx.x;  // 0..15
  int nt = nt_offset + local_nt;

  const uint32_t* src = streams + (static_cast<int64_t>(kt) * num_nt + nt) * T::kW;
  FitqRawTile<CodeId> raw = load_raw_tile_ldg<CodeId, true>(src, r);
  uint32_t q4[4];
  decode_raw_tile_shfl<CodeId, false, 0x0000FFFFu>(raw, r, q4);

  int local_n = (local_nt << 4) + r;
  float sr = s_row[(nt << 4) + r];
  int k_base = kt << 4;
  OutT* dst = w_out + static_cast<int64_t>(local_n) * K + k_base;
  bool aligned = ((reinterpret_cast<uintptr_t>(dst) & ((sizeof(OutT) == 4) ? 15u : 7u)) == 0u);

#pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint32_t qw = q4[j];
    float v0 = ((static_cast<float>((qw >> 0) & 0xFFu) - T::kCentre) * unit) * sr;
    float v1 = ((static_cast<float>((qw >> 8) & 0xFFu) - T::kCentre) * unit) * sr;
    float v2 = ((static_cast<float>((qw >> 16) & 0xFFu) - T::kCentre) * unit) * sr;
    float v3 = ((static_cast<float>((qw >> 24) & 0xFFu) - T::kCentre) * unit) * sr;
    store_f32x4(dst + (j << 2), v0, v1, v2, v3, aligned);
  }
}

// Conformance helper: exact int32 block dot products [M, N, num_kb].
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

  const uint32_t* a_u32 = reinterpret_cast<const uint32_t*>(a_i8) + static_cast<int64_t>(m) * (K >> 2);
  int64_t kt_stride = static_cast<int64_t>(num_nt) * T::kW;

  int32_t acc = 0;
  int kt_base = kb * kt_per_kb;
  for (int sub = 0; sub < kt_per_kb; ++sub) {
    int kt = kt_base + sub;
    const uint32_t* src =
        streams + static_cast<int64_t>(kt) * kt_stride + static_cast<int64_t>(nt) * T::kW;
    FitqRawTile<CodeId> raw = load_raw_tile_ldg<CodeId, true>(src, r);
    uint32_t q4[4];
    decode_raw_tile_shfl<CodeId, true, 0x0000FFFFu>(raw, r, q4);
    int a_off = kt << 2;
    acc = __dp4a(static_cast<int>(q4[0]), static_cast<int>(a_u32[a_off + 0]), acc);
    acc = __dp4a(static_cast<int>(q4[1]), static_cast<int>(a_u32[a_off + 1]), acc);
    acc = __dp4a(static_cast<int>(q4[2]), static_cast<int>(a_u32[a_off + 2]), acc);
    acc = __dp4a(static_cast<int>(q4[3]), static_cast<int>(a_u32[a_off + 3]), acc);
  }

  int n_row = (nt << 4) + r;
  dots_out[(static_cast<int64_t>(m) * N + n_row) * num_kb + kb] = acc;
}

// ============================================================================
// Plain8 A8 multi-M uint4 dp4a GEMV + Global Split-K (Regime A, M <= 4).
// ============================================================================
template <int MStatic>
__global__ void plain8_a8_gemv_kernel(
    const int8_t* __restrict__ a_i8,
    const float* __restrict__ scale,
    const uint8_t* __restrict__ q_u8,
    const float* __restrict__ s_row,
    void* __restrict__ out_ptr,
    float* __restrict__ partial_ptr,
    int out_dtype_code,
    int M_dyn,
    int N,
    int K,
    int num_kb,
    int b_a8,
    int split_k) {
  int n = static_cast<int>(blockIdx.x) * 4 + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31;
  int split_idx = static_cast<int>(blockIdx.y);
  if (n >= N) return;

  const uint8_t* w_row = q_u8 + static_cast<int64_t>(n) * K;
  const uint32_t* a_u32 = reinterpret_cast<const uint32_t*>(a_i8);
  int k_u32_stride = K >> 2;
  int u32_per_kb = b_a8 >> 2;

  bool vec16_ok = ((K & 15) == 0) && ((b_a8 & 15) == 0) &&
                  ((reinterpret_cast<uintptr_t>(w_row) & 15u) == 0u) &&
                  ((reinterpret_cast<uintptr_t>(a_i8) & 15u) == 0u);

  float acc_f[MStatic];
#pragma unroll
  for (int m = 0; m < MStatic; ++m) acc_f[m] = 0.0f;

  if (split_k <= num_kb) {
    int kb_start = (split_idx * num_kb) / split_k;
    int kb_end = ((split_idx + 1) * num_kb) / split_k;
    for (int kb = kb_start; kb < kb_end; ++kb) {
      int32_t acc[MStatic];
#pragma unroll
      for (int m = 0; m < MStatic; ++m) acc[m] = 0;

      if (vec16_ok) {
        const uint4* w_u4 = reinterpret_cast<const uint4*>(w_row);
        const uint4* a_u4 = reinterpret_cast<const uint4*>(a_i8);
        int k_u4_stride = K >> 4;
        int u4_per_kb = b_a8 >> 4;
        int base4 = kb * u4_per_kb;
        for (int i = lane; i < u4_per_kb; i += 32) {
          uint4 wv = __ldg(w_u4 + base4 + i);
          wv.x ^= 0x80808080u;
          wv.y ^= 0x80808080u;
          wv.z ^= 0x80808080u;
          wv.w ^= 0x80808080u;
#pragma unroll
          for (int m = 0; m < MStatic; ++m) {
            if (m < M_dyn) {
              uint4 av = __ldg(a_u4 + static_cast<int64_t>(m) * k_u4_stride + base4 + i);
              int32_t d = acc[m];
              d = __dp4a(static_cast<int>(wv.x), static_cast<int>(av.x), d);
              d = __dp4a(static_cast<int>(wv.y), static_cast<int>(av.y), d);
              d = __dp4a(static_cast<int>(wv.z), static_cast<int>(av.z), d);
              d = __dp4a(static_cast<int>(wv.w), static_cast<int>(av.w), d);
              acc[m] = d;
            }
          }
        }
      } else {
        const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(w_row);
        int base = kb * u32_per_kb;
        for (int i = lane; i < u32_per_kb; i += 32) {
          uint32_t qw = __ldg(w_u32 + base + i) ^ 0x80808080u;
#pragma unroll
          for (int m = 0; m < MStatic; ++m) {
            if (m < M_dyn) {
              uint32_t aw = __ldg(a_u32 + static_cast<int64_t>(m) * k_u32_stride + base + i);
              acc[m] = __dp4a(static_cast<int>(qw), static_cast<int>(aw), acc[m]);
            }
          }
        }
      }

#pragma unroll
      for (int m = 0; m < MStatic; ++m) {
        if (m < M_dyn) {
          int32_t d = acc[m];
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) d += __shfl_xor_sync(0xFFFFFFFFu, d, off);
          if (lane == 0) {
            acc_f[m] = fmaf(static_cast<float>(d), scale[static_cast<int64_t>(m) * num_kb + kb], acc_f[m]);
          }
        }
      }
    }
  } else {
    int u32_start = (split_idx * k_u32_stride) / split_k;
    int u32_end = ((split_idx + 1) * k_u32_stride) / split_k;
    const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(w_row);
    int kb_first = u32_start / u32_per_kb;
    int kb_last = (u32_end > u32_start) ? ((u32_end - 1) / u32_per_kb) : (kb_first - 1);
    for (int kb = kb_first; kb <= kb_last; ++kb) {
      int seg_lo = max(u32_start, kb * u32_per_kb);
      int seg_hi = min(u32_end, (kb + 1) * u32_per_kb);
      int32_t acc[MStatic];
#pragma unroll
      for (int m = 0; m < MStatic; ++m) acc[m] = 0;
      for (int i = seg_lo + lane; i < seg_hi; i += 32) {
        uint32_t qw = __ldg(w_u32 + i) ^ 0x80808080u;
#pragma unroll
        for (int m = 0; m < MStatic; ++m) {
          if (m < M_dyn) {
            uint32_t aw = __ldg(a_u32 + static_cast<int64_t>(m) * k_u32_stride + i);
            acc[m] = __dp4a(static_cast<int>(qw), static_cast<int>(aw), acc[m]);
          }
        }
      }
#pragma unroll
      for (int m = 0; m < MStatic; ++m) {
        if (m < M_dyn) {
          int32_t d = acc[m];
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) d += __shfl_xor_sync(0xFFFFFFFFu, d, off);
          if (lane == 0) {
            acc_f[m] = fmaf(static_cast<float>(d), scale[static_cast<int64_t>(m) * num_kb + kb], acc_f[m]);
          }
        }
      }
    }
  }

  if (lane == 0) {
    if (partial_ptr != nullptr) {
#pragma unroll
      for (int m = 0; m < MStatic; ++m) {
        if (m < M_dyn) {
          partial_ptr[(static_cast<int64_t>(split_idx) * M_dyn + m) * N + n] = acc_f[m];
        }
      }
    } else {
      float sr = s_row[n];
#pragma unroll
      for (int m = 0; m < MStatic; ++m) {
        if (m < M_dyn) {
          store_f32_dyn(out_ptr, out_dtype_code, static_cast<int64_t>(m) * N + n, sr * acc_f[m]);
        }
      }
    }
  }
}

// ============================================================================
// Plain8 A16 multi-M uint4 FMA GEMV + Global Split-K (Regime A, M <= 2).
// ============================================================================
template <int MStatic>
__global__ void plain8_a16_gemv_kernel(
    const void* __restrict__ x_ptr,
    int in_dtype_code,
    const uint8_t* __restrict__ q_u8,
    const float* __restrict__ s_row,
    void* __restrict__ out_ptr,
    float* __restrict__ partial_ptr,
    int out_dtype_code,
    int M_dyn,
    int N,
    int K,
    int split_k) {
  int n = static_cast<int>(blockIdx.x) * 4 + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31;
  int split_idx = static_cast<int>(blockIdx.y);
  if (n >= N) return;

  const uint8_t* w_row = q_u8 + static_cast<int64_t>(n) * K;
  uintptr_t x_align_mask = (in_dtype_code == 0) ? 15u : 7u;
  bool x_aligned = ((reinterpret_cast<uintptr_t>(x_ptr) & x_align_mask) == 0u);
  bool vec16_ok = ((K & 15) == 0) && ((reinterpret_cast<uintptr_t>(w_row) & 15u) == 0u);

  float acc[MStatic];
#pragma unroll
  for (int m = 0; m < MStatic; ++m) acc[m] = 0.0f;

  if (vec16_ok) {
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_row);
    int k16 = K >> 4;
    int s_lo = (split_idx * k16) / split_k;
    int s_hi = ((split_idx + 1) * k16) / split_k;
    for (int i = s_lo + lane; i < s_hi; i += 32) {
      uint4 wv = __ldg(w_u4 + i);
      uint32_t words[4] = {
          wv.x ^ 0x80808080u, wv.y ^ 0x80808080u,
          wv.z ^ 0x80808080u, wv.w ^ 0x80808080u,
      };
      int k_base = i << 4;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        uint32_t pw = words[q];
        float w0 = static_cast<float>(static_cast<int8_t>((pw >> 0) & 0xFFu));
        float w1 = static_cast<float>(static_cast<int8_t>((pw >> 8) & 0xFFu));
        float w2 = static_cast<float>(static_cast<int8_t>((pw >> 16) & 0xFFu));
        float w3 = static_cast<float>(static_cast<int8_t>((pw >> 24) & 0xFFu));
        int k_off = k_base + (q << 2);
#pragma unroll
        for (int m = 0; m < MStatic; ++m) {
          if (m < M_dyn) {
            float x0, x1, x2, x3;
            load_f32x4_dyn(x_ptr, in_dtype_code, static_cast<int64_t>(m) * K + k_off,
                           x0, x1, x2, x3, x_aligned);
            float a = acc[m];
            a = fmaf(w0, x0, a);
            a = fmaf(w1, x1, a);
            a = fmaf(w2, x2, a);
            a = fmaf(w3, x3, a);
            acc[m] = a;
          }
        }
      }
    }
  } else {
    int k_lo = (split_idx * K) / split_k;
    int k_hi = ((split_idx + 1) * K) / split_k;
    for (int k = k_lo + lane; k < k_hi; k += 32) {
      float wv = static_cast<float>(static_cast<int>(w_row[k]) - 128);
#pragma unroll
      for (int m = 0; m < MStatic; ++m) {
        if (m < M_dyn) {
          acc[m] = fmaf(wv, load_f32_dyn(x_ptr, in_dtype_code, static_cast<int64_t>(m) * K + k), acc[m]);
        }
      }
    }
  }

  float sr = (lane == 0 && partial_ptr == nullptr) ? s_row[n] : 0.0f;
#pragma unroll
  for (int m = 0; m < MStatic; ++m) {
    if (m < M_dyn) {
      float a = acc[m];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xFFFFFFFFu, a, off);
      if (lane == 0) {
        if (partial_ptr != nullptr) {
          partial_ptr[(static_cast<int64_t>(split_idx) * M_dyn + m) * N + n] = a;
        } else {
          store_f32_dyn(out_ptr, out_dtype_code, static_cast<int64_t>(m) * N + n, sr * a);
        }
      }
    }
  }
}

// Flattened 1D 16B-vectorized N-slice dequant for plain8_a16 (M > 2) and int8row (M > 2).
// Zero wasted threads on non-multiple-of-256 (d/16) (e.g. d=7168 -> d/16=448), 16B uint4 stores!
template <typename ScaleT, typename OutT>
__global__ void dequant_u8_slice_flat16_kernel(
    const uint8_t* __restrict__ q_u8_slice,
    const ScaleT* __restrict__ scales_slice,
    OutT* __restrict__ w_out,
    int64_t chunk_rows,
    int64_t d16) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t total = chunk_rows * d16;
  if (idx >= total) return;

  int64_t r = idx / d16;
  float sc;
  if constexpr (std::is_same_v<ScaleT, __half>) {
    sc = __half2float(__ldg(scales_slice + r));
  } else {
    sc = __ldg(scales_slice + r);
  }

  uint4 wv = __ldg(reinterpret_cast<const uint4*>(q_u8_slice) + idx);
  uint32_t words[4] = {
      wv.x ^ 0x80808080u, wv.y ^ 0x80808080u,
      wv.z ^ 0x80808080u, wv.w ^ 0x80808080u,
  };
  OutT* dp = w_out + (idx << 4);

  if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
    uint4 out0, out1;
    uint32_t* op0 = reinterpret_cast<uint32_t*>(&out0);
    uint32_t* op1 = reinterpret_cast<uint32_t*>(&out1);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      uint32_t pw = words[q];
      __nv_bfloat162 b01 = __floats2bfloat162_rn(
          sc * static_cast<float>(static_cast<int8_t>((pw >> 0) & 0xFFu)),
          sc * static_cast<float>(static_cast<int8_t>((pw >> 8) & 0xFFu)));
      __nv_bfloat162 b23 = __floats2bfloat162_rn(
          sc * static_cast<float>(static_cast<int8_t>((pw >> 16) & 0xFFu)),
          sc * static_cast<float>(static_cast<int8_t>((pw >> 24) & 0xFFu)));
      if (q < 2) {
        op0[2 * q + 0] = *reinterpret_cast<const uint32_t*>(&b01);
        op0[2 * q + 1] = *reinterpret_cast<const uint32_t*>(&b23);
      } else {
        op1[2 * (q - 2) + 0] = *reinterpret_cast<const uint32_t*>(&b01);
        op1[2 * (q - 2) + 1] = *reinterpret_cast<const uint32_t*>(&b23);
      }
    }
    reinterpret_cast<uint4*>(dp)[0] = out0;
    reinterpret_cast<uint4*>(dp)[1] = out1;
  } else if constexpr (std::is_same_v<OutT, __half>) {
    uint4 out0, out1;
    uint32_t* op0 = reinterpret_cast<uint32_t*>(&out0);
    uint32_t* op1 = reinterpret_cast<uint32_t*>(&out1);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      uint32_t pw = words[q];
      __half2 h01 = __floats2half2_rn(
          sc * static_cast<float>(static_cast<int8_t>((pw >> 0) & 0xFFu)),
          sc * static_cast<float>(static_cast<int8_t>((pw >> 8) & 0xFFu)));
      __half2 h23 = __floats2half2_rn(
          sc * static_cast<float>(static_cast<int8_t>((pw >> 16) & 0xFFu)),
          sc * static_cast<float>(static_cast<int8_t>((pw >> 24) & 0xFFu)));
      if (q < 2) {
        op0[2 * q + 0] = *reinterpret_cast<const uint32_t*>(&h01);
        op0[2 * q + 1] = *reinterpret_cast<const uint32_t*>(&h23);
      } else {
        op1[2 * (q - 2) + 0] = *reinterpret_cast<const uint32_t*>(&h01);
        op1[2 * (q - 2) + 1] = *reinterpret_cast<const uint32_t*>(&h23);
      }
    }
    reinterpret_cast<uint4*>(dp)[0] = out0;
    reinterpret_cast<uint4*>(dp)[1] = out1;
  } else {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      uint32_t pw = words[q];
      reinterpret_cast<float4*>(dp)[q] = make_float4(
          sc * static_cast<float>(static_cast<int8_t>((pw >> 0) & 0xFFu)),
          sc * static_cast<float>(static_cast<int8_t>((pw >> 8) & 0xFFu)),
          sc * static_cast<float>(static_cast<int8_t>((pw >> 16) & 0xFFu)),
          sc * static_cast<float>(static_cast<int8_t>((pw >> 24) & 0xFFu)));
    }
  }
}

template <typename ScaleT, typename OutT>
__global__ void dequant_u8_slice_scalar_kernel(
    const uint8_t* __restrict__ q_u8_slice,
    const ScaleT* __restrict__ scales_slice,
    OutT* __restrict__ w_out,
    int64_t chunk_rows,
    int64_t d) {
  int64_t r = blockIdx.x;
  int64_t col = static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
  if (r >= chunk_rows || col >= d) return;
  float sc;
  if constexpr (std::is_same_v<ScaleT, __half>) {
    sc = __half2float(scales_slice[r]);
  } else {
    sc = scales_slice[r];
  }
  float qv = static_cast<float>(static_cast<int>(q_u8_slice[r * d + col]) - 128);
  store_f32(w_out, r * d + col, sc * qv);
}

template <typename ScaleT, typename OutT>
void launch_dequant_u8_slice(
    const uint8_t* q_ptr,
    const ScaleT* sc_ptr,
    OutT* dst_ptr,
    int64_t chunk_rows,
    int64_t d,
    cudaStream_t stream) {
  bool flat_ok = ((d & 15) == 0) &&
                 ((reinterpret_cast<uintptr_t>(q_ptr) & 15u) == 0u) &&
                 ((reinterpret_cast<uintptr_t>(dst_ptr) & 15u) == 0u);
  if (flat_ok) {
    int64_t d16 = d >> 4;
    int64_t total = chunk_rows * d16;
    unsigned int blocks = static_cast<unsigned int>((total + 255) / 256);
    dequant_u8_slice_flat16_kernel<ScaleT, OutT><<<blocks, 256, 0, stream>>>(
        q_ptr, sc_ptr, dst_ptr, chunk_rows, d16);
  } else {
    dim3 dgrid(static_cast<unsigned int>(chunk_rows), static_cast<unsigned int>((d + 255) / 256));
    dequant_u8_slice_scalar_kernel<ScaleT, OutT><<<dgrid, 256, 0, stream>>>(
        q_ptr, sc_ptr, dst_ptr, chunk_rows, d);
  }
}

// int8row embedding lookup: indices [T], q_u8 [R, d], scales [R] (fp16) -> out [T, d].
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

// Fast Zero-SMEM packedrow decode/embedding lookup (1 warp per output row, 4 warps/CTA, 0 barriers!).
// Full 256-value pieces use load_raw_tile_ldg + decode_raw_tile_shfl<CodeId, false, 0xFFFFFFFFu>;
// optional tail ring (d % 256 != 0) handled cleanly by decode_ring_step_general.
template <int CodeId, typename OutT, bool Aligned8>
__global__ void packedrow_rows_v3_kernel(
    const int64_t* __restrict__ indices,  // nullptr => decode rows 0..num_out_rows-1
    const uint32_t* __restrict__ streams, // [R, row_words]
    const __half* __restrict__ scales,    // [R]
    OutT* __restrict__ out,               // [num_out_rows, d]
    int64_t num_out_rows,
    int64_t R,
    int64_t d,
    int64_t row_words,
    float unit) {
  using T = FitqCodeTraits<CodeId>;
  int64_t out_r = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31;
  if (out_r >= num_out_rows) return;

  int64_t src_r = (indices != nullptr) ? indices[out_r] : out_r;
  OutT* dst_row = out + out_r * d;
  if (src_r < 0 || src_r >= R) {
    for (int64_t c = lane; c < d; c += 32) store_f32(dst_row, c, 0.0f);
    return;
  }

  float sc = __half2float(__ldg(scales + src_r));
  float us = unit * sc;
  const uint32_t* w_row = streams + src_r * row_words;
  int64_t n_full = d >> 8;
  int rem = static_cast<int>(d & 255);
  int warp_id = threadIdx.x >> 5;
  int half_id = lane >> 4;
  int r = lane & 15;
  bool dst_aligned16 = ((reinterpret_cast<uintptr_t>(dst_row) & 15u) == 0u);

  // Warp-private SMEM staging (4 KB for BF16/FP16, 8 KB for FP32; 0 CTA barriers!)
  // converts per-lane 16-elem strided stores into 100%-coalesced 128B/warp STG.128!
  __shared__ alignas(16) OutT s_out[4][2][256];

  if (n_full > 0) {
    int64_t p_cur = min(static_cast<int64_t>(half_id), n_full - 1);
    FitqRawTile<CodeId> raw_cur = load_raw_tile_ldg<CodeId, Aligned8>(w_row + p_cur * T::kW, r);
    for (int64_t p0 = 0; p0 < n_full; p0 += 2) {
      FitqRawTile<CodeId> raw_nxt{};
      if (p0 + 2 < n_full) {
        int64_t p_nx = min(p0 + 2 + half_id, n_full - 1);
        raw_nxt = load_raw_tile_ldg<CodeId, Aligned8>(w_row + p_nx * T::kW, r);
      }
      uint32_t q4[4];
      decode_raw_tile_shfl<CodeId, false, 0xFFFFFFFFu>(raw_cur, r, q4);
      int64_t p = p0 + half_id;
      if (p < n_full) {
        OutT* sp = &s_out[warp_id][half_id][r << 4];
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
          uint32_t pack[8];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            uint32_t qw = q4[j];
            __nv_bfloat162 b01 = __floats2bfloat162_rn(
                (static_cast<float>((qw >> 0) & 0xFFu) - T::kCentre) * us,
                (static_cast<float>((qw >> 8) & 0xFFu) - T::kCentre) * us);
            __nv_bfloat162 b23 = __floats2bfloat162_rn(
                (static_cast<float>((qw >> 16) & 0xFFu) - T::kCentre) * us,
                (static_cast<float>((qw >> 24) & 0xFFu) - T::kCentre) * us);
            pack[2 * j + 0] = *reinterpret_cast<const uint32_t*>(&b01);
            pack[2 * j + 1] = *reinterpret_cast<const uint32_t*>(&b23);
          }
          reinterpret_cast<uint4*>(sp)[0] = make_uint4(pack[0], pack[1], pack[2], pack[3]);
          reinterpret_cast<uint4*>(sp)[1] = make_uint4(pack[4], pack[5], pack[6], pack[7]);
        } else if constexpr (std::is_same_v<OutT, __half>) {
          uint32_t pack[8];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            uint32_t qw = q4[j];
            __half2 h01 = __floats2half2_rn(
                (static_cast<float>((qw >> 0) & 0xFFu) - T::kCentre) * us,
                (static_cast<float>((qw >> 8) & 0xFFu) - T::kCentre) * us);
            __half2 h23 = __floats2half2_rn(
                (static_cast<float>((qw >> 16) & 0xFFu) - T::kCentre) * us,
                (static_cast<float>((qw >> 24) & 0xFFu) - T::kCentre) * us);
            pack[2 * j + 0] = *reinterpret_cast<const uint32_t*>(&h01);
            pack[2 * j + 1] = *reinterpret_cast<const uint32_t*>(&h23);
          }
          reinterpret_cast<uint4*>(sp)[0] = make_uint4(pack[0], pack[1], pack[2], pack[3]);
          reinterpret_cast<uint4*>(sp)[1] = make_uint4(pack[4], pack[5], pack[6], pack[7]);
        } else {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            uint32_t qw = q4[j];
            float4 f4 = make_float4(
                (static_cast<float>((qw >> 0) & 0xFFu) - T::kCentre) * us,
                (static_cast<float>((qw >> 8) & 0xFFu) - T::kCentre) * us,
                (static_cast<float>((qw >> 16) & 0xFFu) - T::kCentre) * us,
                (static_cast<float>((qw >> 24) & 0xFFu) - T::kCentre) * us);
            reinterpret_cast<float4*>(sp)[j] = f4;
          }
        }
      }
      __syncwarp();
      // Coalesced 32-lane global stores: 1x STG.128 per 256-elem piece (BF16/FP16), 2x (FP32).
      int n_pcs = (p0 + 1 < n_full) ? 2 : 1;
      for (int pc = 0; pc < n_pcs; ++pc) {
        OutT* dp = dst_row + ((p0 + pc) << 8);
        const OutT* sp = &s_out[warp_id][pc][0];
        if constexpr (sizeof(OutT) == 2) {
          if (dst_aligned16) {
            reinterpret_cast<uint4*>(dp)[lane] = reinterpret_cast<const uint4*>(sp)[lane];
          } else {
#pragma unroll
            for (int t = 0; t < 8; ++t) dp[lane + t * 32] = sp[lane + t * 32];
          }
        } else {
          if (dst_aligned16) {
            reinterpret_cast<float4*>(dp)[lane] = reinterpret_cast<const float4*>(sp)[lane];
            reinterpret_cast<float4*>(dp)[lane + 32] = reinterpret_cast<const float4*>(sp)[lane + 32];
          } else {
#pragma unroll
            for (int t = 0; t < 8; ++t) dp[lane + t * 32] = sp[lane + t * 32];
          }
        }
      }
      __syncwarp();
      raw_cur = raw_nxt;
    }
  }

  if (rem > 0) {
    const uint32_t* tw = w_row + n_full * T::kW;
    int tail_steps = rem / T::kV;
    for (int t = lane; t < tail_steps; t += 32) {
      uint8_t qv[16];
      decode_ring_step_general<CodeId>(tw, tail_steps, t, qv);
      int64_t base_c = (n_full << 8) + static_cast<int64_t>(t) * T::kV;
#pragma unroll
      for (int v = 0; v < T::kV; ++v) {
        float val = ((static_cast<float>(qv[v]) - T::kCentre) * unit) * sc;
        store_f32(dst_row, base_c + v, val);
      }
    }
  }
}

// Vectorized on-the-fly int8row LM-head GEMV (M <= 8, 0 temp VRAM, 128-bit uint4 weight loads).
template <typename InT, typename OutT, int MStatic, bool MExact>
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
  bool x_aligned = ((reinterpret_cast<uintptr_t>(x) & ((sizeof(InT) == 4) ? 15u : 7u)) == 0u);
  float acc[MStatic];
#pragma unroll
  for (int m = 0; m < MStatic; ++m) acc[m] = 0.0f;

  if ((d & 3) == 0 && (reinterpret_cast<uintptr_t>(w_row) & 3u) == 0u) {
    // 128B/warp coalesced uint32_t weight loads + vectorized x loads (beats uint4 on M=1..8).
    const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(w_row);
    int64_t d4 = d >> 2;
    for (int64_t k4 = lane; k4 < d4; k4 += 32) {
      uint32_t pw = w_u32[k4] ^ 0x80808080u;
      float w0 = static_cast<float>(static_cast<int8_t>((pw >> 0) & 0xFFu));
      float w1 = static_cast<float>(static_cast<int8_t>((pw >> 8) & 0xFFu));
      float w2 = static_cast<float>(static_cast<int8_t>((pw >> 16) & 0xFFu));
      float w3 = static_cast<float>(static_cast<int8_t>((pw >> 24) & 0xFFu));
      int64_t k = k4 << 2;
#pragma unroll
      for (int m = 0; m < MStatic; ++m) {
        if (MExact || m < M_dyn) {
          float x0, x1, x2, x3;
          load_f32x4(x + static_cast<int64_t>(m) * d + k, x0, x1, x2, x3, x_aligned);
          float a = acc[m];
          a = fmaf(w0, x0, a);
          a = fmaf(w1, x1, a);
          a = fmaf(w2, x2, a);
          a = fmaf(w3, x3, a);
          acc[m] = a;
        }
      }
    }
  } else {
    for (int64_t k = lane; k < d; k += 32) {
      float wv = static_cast<float>(static_cast<int>(w_row[k]) - 128);
#pragma unroll
      for (int m = 0; m < MStatic; ++m) {
        if (MExact || m < M_dyn) {
          acc[m] = fmaf(wv, load_f32(x, static_cast<int64_t>(m) * d + k), acc[m]);
        }
      }
    }
  }

  float sc = (lane == 0) ? __half2float(scales[r]) : 0.0f;
#pragma unroll
  for (int m = 0; m < MStatic; ++m) {
    if (MExact || m < M_dyn) {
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

// ============================================================================
// Zero-SMEM Direct-LDG packedrow LM-head GEMV V3 (M <= 2, 0 temp VRAM, 0 barriers!).
// 4 warps/CTA (128T), 1 warp per vocab row: half 0 = even 256-val pieces, half 1 = odd,
// 2-stage register prefetch, 128-bit uint4 x loads for BF16/FP16!
// ============================================================================
template <typename InT>
__device__ __forceinline__ void load_x16_dot_q4(
    const InT* __restrict__ xp,
    const uint32_t q4[4],
    float centre,
    bool x_aligned16,
    bool x_aligned_vec4,
    float& acc) {
  if constexpr (std::is_same_v<InT, __nv_bfloat16>) {
    if (x_aligned16) {
      uint4 u0 = __ldg(reinterpret_cast<const uint4*>(xp));
      uint4 u1 = __ldg(reinterpret_cast<const uint4*>(xp) + 1);
      uint32_t xs[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint32_t qw = q4[j];
        float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xs[2 * j]));
        float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xs[2 * j + 1]));
        acc = fmaf(static_cast<float>(static_cast<uint8_t>(qw)) - centre, x01.x, acc);
        acc = fmaf(static_cast<float>(static_cast<uint8_t>(qw >> 8)) - centre, x01.y, acc);
        acc = fmaf(static_cast<float>(static_cast<uint8_t>(qw >> 16)) - centre, x23.x, acc);
        acc = fmaf(static_cast<float>(static_cast<uint8_t>(qw >> 24)) - centre, x23.y, acc);
      }
      return;
    }
  } else if constexpr (std::is_same_v<InT, __half>) {
    if (x_aligned16) {
      uint4 u0 = __ldg(reinterpret_cast<const uint4*>(xp));
      uint4 u1 = __ldg(reinterpret_cast<const uint4*>(xp) + 1);
      uint32_t xs[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint32_t qw = q4[j];
        float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(&xs[2 * j]));
        float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(&xs[2 * j + 1]));
        acc = fmaf(static_cast<float>(static_cast<uint8_t>(qw)) - centre, x01.x, acc);
        acc = fmaf(static_cast<float>(static_cast<uint8_t>(qw >> 8)) - centre, x01.y, acc);
        acc = fmaf(static_cast<float>(static_cast<uint8_t>(qw >> 16)) - centre, x23.x, acc);
        acc = fmaf(static_cast<float>(static_cast<uint8_t>(qw >> 24)) - centre, x23.y, acc);
      }
      return;
    }
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint32_t qw = q4[j];
    float x0, x1, x2, x3;
    load_f32x4(xp + (j << 2), x0, x1, x2, x3, x_aligned_vec4);
    acc = fmaf(static_cast<float>(static_cast<uint8_t>(qw)) - centre, x0, acc);
    acc = fmaf(static_cast<float>(static_cast<uint8_t>(qw >> 8)) - centre, x1, acc);
    acc = fmaf(static_cast<float>(static_cast<uint8_t>(qw >> 16)) - centre, x2, acc);
    acc = fmaf(static_cast<float>(static_cast<uint8_t>(qw >> 24)) - centre, x3, acc);
  }
}

template <int CodeId, typename InT, int MStatic, bool MExact, bool Aligned8>
__global__ __launch_bounds__(128, (MStatic <= 2) ? 8 : ((MStatic <= 4) ? 4 : 2))
void packedrow_gemv_v3_kernel(
    const InT* __restrict__ x,            // [M, d]
    const uint32_t* __restrict__ streams, // [R, row_words]
    const __half* __restrict__ scales,    // [R]
    void* __restrict__ out_ptr,           // [M, R]
    int out_dtype_code,
    int M_dyn,
    int64_t R,
    int64_t d,
    int64_t row_words,
    float unit) {
  using T = FitqCodeTraits<CodeId>;
  int64_t r_out = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31;
  if (r_out >= R) return;

  int half_id = lane >> 4;
  int r = lane & 15;
  const uint32_t* w_row = streams + r_out * row_words;
  bool x_aligned16 = ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) && ((d & 7) == 0);
  bool x_aligned_vec4 = ((reinterpret_cast<uintptr_t>(x) & ((sizeof(InT) == 4) ? 15u : 7u)) == 0u) && ((d & 3) == 0);

  float acc[MStatic];
#pragma unroll
  for (int m = 0; m < MStatic; ++m) acc[m] = 0.0f;

  int64_t n_full = d >> 8;
  int rem = static_cast<int>(d & 255);

  if (n_full > 0) {
    int64_t p_cur = min(static_cast<int64_t>(half_id), n_full - 1);
    FitqRawTile<CodeId> raw_cur = load_raw_tile_ldg<CodeId, Aligned8>(w_row + p_cur * T::kW, r);

    for (int64_t p0 = 0; p0 < n_full; p0 += 2) {
      FitqRawTile<CodeId> raw_nxt{};
      if (p0 + 2 < n_full) {
        int64_t p_nx = min(p0 + 2 + half_id, n_full - 1);
        raw_nxt = load_raw_tile_ldg<CodeId, Aligned8>(w_row + p_nx * T::kW, r);
      }
      uint32_t q4[4];
      decode_raw_tile_shfl<CodeId, false, 0xFFFFFFFFu>(raw_cur, r, q4);
      int64_t p = p0 + half_id;
      if (p < n_full) {
        int64_t col = (p << 8) + (r << 4);
#pragma unroll
        for (int m = 0; m < MStatic; ++m) {
          if (MExact || m < M_dyn) {
            load_x16_dot_q4<InT>(
                x + static_cast<int64_t>(m) * d + col, q4, T::kCentre, x_aligned16, x_aligned_vec4, acc[m]);
          }
        }
      }
      raw_cur = raw_nxt;
    }
  }

  if (rem > 0) {
    const uint32_t* tw = w_row + n_full * T::kW;
    int tail_steps = rem / T::kV;
    for (int t = lane; t < tail_steps; t += 32) {
      uint8_t qv[16];
      decode_ring_step_general<CodeId>(tw, tail_steps, t, qv);
      int64_t base_c = (n_full << 8) + static_cast<int64_t>(t) * T::kV;
#pragma unroll
      for (int q = 0; q < T::kV / 4; ++q) {
        float w0 = static_cast<float>(qv[4 * q + 0]) - T::kCentre;
        float w1 = static_cast<float>(qv[4 * q + 1]) - T::kCentre;
        float w2 = static_cast<float>(qv[4 * q + 2]) - T::kCentre;
        float w3 = static_cast<float>(qv[4 * q + 3]) - T::kCentre;
        int64_t col = base_c + (q << 2);
#pragma unroll
        for (int m = 0; m < MStatic; ++m) {
          if (MExact || m < M_dyn) {
            float x0, x1, x2, x3;
            load_f32x4(x + static_cast<int64_t>(m) * d + col, x0, x1, x2, x3, x_aligned_vec4);
            float a = acc[m];
            a = fmaf(w0, x0, a);
            a = fmaf(w1, x1, a);
            a = fmaf(w2, x2, a);
            a = fmaf(w3, x3, a);
            acc[m] = a;
          }
        }
      }
    }
  }

  float sc = (lane == 0) ? __half2float(scales[r_out]) : 0.0f;
#pragma unroll
  for (int m = 0; m < MStatic; ++m) {
    if (MExact || m < M_dyn) {
      float a = acc[m];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        a += __shfl_xor_sync(0xFFFFFFFFu, a, off);
      }
      if (lane == 0) {
        store_f32_dyn(out_ptr, out_dtype_code, static_cast<int64_t>(m) * R + r_out, (a * unit) * sc);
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
  if ((reinterpret_cast<uintptr_t>(a_c.data_ptr()) & 15u) != 0u) {
    a_c = a_c.clone();
  }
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

  c10::cuda::CUDAGuard device_guard(a_c.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  int sm_count = get_cached_sm_count(a_c.device().index());

  int W_code = static_cast<int>(w_c.size(2));
  int n_blocks = (W_code >= 16) ? static_cast<int>(num_nt) : static_cast<int>((num_nt + 1) / 2);
  int cta_splits = 1, global_sk = 1;
  choose_split_k_v3(
      static_cast<int>(M), n_blocks, num_kb, static_cast<int>(num_kt), W_code, sm_count,
      cta_splits, global_sk);

  auto out = torch::empty({M, N}, opts.dtype(out_dtype));
  torch::Tensor partial;
  float* partial_ptr = nullptr;
  if (global_sk > 1) {
    partial = torch::empty({global_sk, M, N}, opts.dtype(torch::kFloat32));
    partial_ptr = partial.data_ptr<float>();
  }

  int out_dt = scalar_type_to_code(out_dtype);
  float unit_f = static_cast<float>(unit);
  dim3 grid(static_cast<unsigned int>(n_blocks), static_cast<unsigned int>(global_sk));
  float centre_eff = 0.0f;

  auto launch = [&](auto m_tag, auto exact_tag, auto cs_tag) {
    constexpr int kM = decltype(m_tag)::value;
    constexpr bool kExact = decltype(exact_tag)::value;
    constexpr int kCS = decltype(cs_tag)::value;
    FITQ_DISPATCH_CODE(code_id, {
      centre_eff = FitqCodeTraits<kCode>::kCentreEff;
      packed_gemv_v3_kernel<kCode, kM, kExact, kCS><<<grid, 32 * kCS, 0, stream>>>(
          a_c.data_ptr<int8_t>(), sc_c.data_ptr<float>(), st_c.data_ptr<float>(),
          reinterpret_cast<const uint32_t*>(w_c.data_ptr()), sr_c.data_ptr<float>(),
          out.data_ptr(), partial_ptr, out_dt,
          static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
          num_kb, kt_per_kb, global_sk, unit_f);
    });
  };

  if (M == 1) {
    if (cta_splits == 1) launch(std::integral_constant<int, 1>{}, std::true_type{}, std::integral_constant<int, 1>{});
    else if (cta_splits == 4) launch(std::integral_constant<int, 1>{}, std::true_type{}, std::integral_constant<int, 4>{});
    else launch(std::integral_constant<int, 1>{}, std::true_type{}, std::integral_constant<int, 8>{});
  } else if (M == 2) {
    if (cta_splits == 1) launch(std::integral_constant<int, 2>{}, std::true_type{}, std::integral_constant<int, 1>{});
    else launch(std::integral_constant<int, 2>{}, std::true_type{}, std::integral_constant<int, 4>{});
  } else if (M <= 4) {
    if (cta_splits == 1) launch(std::integral_constant<int, 4>{}, std::false_type{}, std::integral_constant<int, 1>{});
    else launch(std::integral_constant<int, 4>{}, std::false_type{}, std::integral_constant<int, 4>{});
  } else {
    if (cta_splits == 1) launch(std::integral_constant<int, 8>{}, std::false_type{}, std::integral_constant<int, 1>{});
    else launch(std::integral_constant<int, 8>{}, std::false_type{}, std::integral_constant<int, 4>{});
  }

  if (global_sk > 1) {
    launch_splitk_reduce(
        partial, sr_c, st_c.data_ptr<float>(), out,
        static_cast<int>(M), static_cast<int>(N), global_sk, unit_f, centre_eff, out_dtype, stream);
  }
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

  c10::cuda::CUDAGuard device_guard(a_c.device());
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
  c10::cuda::CUDAGuard device_guard(w_c.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  dim3 grid(static_cast<unsigned int>(num_nt), static_cast<unsigned int>(num_kt));
  FITQ_DISPATCH_CODE(code_id, {
    dequant_packed_slice_kernel<kCode, float><<<grid, 16, 0, stream>>>(
        reinterpret_cast<const uint32_t*>(w_c.data_ptr()),
        sr_c.data_ptr<float>(),
        w_out.data_ptr<float>(),
        0,
        static_cast<int>(num_nt),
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
  TORCH_CHECK(x.is_cuda() && streams.is_cuda() && s_row.is_cuda(),
              "packed_a16_matmul: inputs must be CUDA");
  auto x_c = x.contiguous();
  auto w_c = streams.contiguous();
  auto sr_c = s_row.contiguous();
  int64_t M = x_c.size(0);
  int64_t K = x_c.size(1);
  int64_t num_kt = w_c.size(0);
  int64_t num_nt = w_c.size(1);
  int64_t N = num_nt * 16;
  TORCH_CHECK(num_kt * 16 == K, "packed_a16_matmul: K mismatch between x and streams");

  auto out = torch::empty({M, N}, sr_c.options().dtype(out_dtype));
  if (M == 0 || N == 0) return out;

  c10::cuda::CUDAGuard device_guard(x_c.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  if (M <= 4) {
    int sm_count = get_cached_sm_count(x_c.device().index());
    int n_blocks = static_cast<int>((num_nt + 3) / 4);
    int W_code = static_cast<int>(w_c.size(2));
    int split_k = choose_split_k_global(
        static_cast<int>(M), n_blocks, static_cast<int>(num_kt), static_cast<int>(num_kt), W_code, sm_count);

    torch::Tensor partial;
    float* partial_ptr = nullptr;
    if (split_k > 1) {
      partial = torch::empty({split_k, M, N}, sr_c.options().dtype(torch::kFloat32));
      partial_ptr = partial.data_ptr<float>();
    }

    int in_dt = scalar_type_to_code(x_c.scalar_type());
    int out_dt = scalar_type_to_code(out_dtype);
    float unit_f = static_cast<float>(unit);
    dim3 grid(static_cast<unsigned int>(n_blocks), static_cast<unsigned int>(split_k));

    auto launch = [&](auto m_tag, auto exact_tag) {
      constexpr int kM = decltype(m_tag)::value;
      constexpr bool kExact = decltype(exact_tag)::value;
      FITQ_DISPATCH_CODE(code_id, {
        packed_a16_gemv_v3_kernel<kCode, kM, kExact><<<grid, 64, 0, stream>>>(
            x_c.data_ptr(), in_dt,
            reinterpret_cast<const uint32_t*>(w_c.data_ptr()),
            sr_c.data_ptr<float>(),
            out.data_ptr(), partial_ptr, out_dt,
            static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
            split_k, unit_f);
      });
    };

    if (M == 1) launch(std::integral_constant<int, 1>{}, std::true_type{});
    else if (M == 2) launch(std::integral_constant<int, 2>{}, std::true_type{});
    else launch(std::integral_constant<int, 4>{}, std::false_type{});

    if (split_k > 1) {
      launch_splitk_reduce(
          partial, sr_c, nullptr, out,
          static_cast<int>(M), static_cast<int>(N), split_k, unit_f, 0.0f, out_dtype, stream);
    }
    return out;
  }

  // M > 4: L2-friendly <= 16 MB chunked-N dequant + cuBLAS GEMM (zero full-[N, K] OOM).
  c10::ScalarType compute_dtype =
      (out_dtype == torch::kFloat32 || x_c.scalar_type() == torch::kFloat32)
          ? torch::kFloat32
          : x_c.scalar_type();
  auto x_mat = (x_c.scalar_type() == compute_dtype) ? x_c : x_c.to(compute_dtype);
  int64_t elem_bytes = (compute_dtype == torch::kFloat32) ? 4 : 2;
  int64_t chunk_nt = std::clamp<int64_t>((16LL << 20) / (16 * K * elem_bytes), 1, num_nt);
  auto w_buf = torch::empty({chunk_nt * 16, K}, sr_c.options().dtype(compute_dtype));
  float unit_f = static_cast<float>(unit);

  for (int64_t nt0 = 0; nt0 < num_nt; nt0 += chunk_nt) {
    int64_t cnt = std::min<int64_t>(chunk_nt, num_nt - nt0);
    auto w_slice = w_buf.slice(0, 0, cnt * 16);
    dim3 dgrid(static_cast<unsigned int>(cnt), static_cast<unsigned int>(num_kt));
    FITQ_DISPATCH_CODE(code_id, {
      if (compute_dtype == torch::kFloat32) {
        dequant_packed_slice_kernel<kCode, float><<<dgrid, 16, 0, stream>>>(
            reinterpret_cast<const uint32_t*>(w_c.data_ptr()), sr_c.data_ptr<float>(),
            w_slice.data_ptr<float>(), static_cast<int>(nt0), static_cast<int>(num_nt),
            static_cast<int>(K), unit_f);
      } else if (compute_dtype == torch::kBFloat16) {
        dequant_packed_slice_kernel<kCode, __nv_bfloat16><<<dgrid, 16, 0, stream>>>(
            reinterpret_cast<const uint32_t*>(w_c.data_ptr()), sr_c.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(w_slice.data_ptr<at::BFloat16>()),
            static_cast<int>(nt0), static_cast<int>(num_nt), static_cast<int>(K), unit_f);
      } else if (compute_dtype == torch::kFloat16) {
        dequant_packed_slice_kernel<kCode, __half><<<dgrid, 16, 0, stream>>>(
            reinterpret_cast<const uint32_t*>(w_c.data_ptr()), sr_c.data_ptr<float>(),
            reinterpret_cast<__half*>(w_slice.data_ptr<at::Half>()),
            static_cast<int>(nt0), static_cast<int>(num_nt), static_cast<int>(K), unit_f);
      } else {
        TORCH_CHECK(false, "packed_a16_matmul: unsupported compute_dtype ", compute_dtype);
      }
    });

    auto out_slice = out.slice(1, nt0 * 16, (nt0 + cnt) * 16);
    if (out_dtype == compute_dtype) {
      torch::mm_out(out_slice, x_mat, w_slice.t());
    } else {
      out_slice.copy_(torch::mm(x_mat, w_slice.t()).to(out_dtype));
    }
  }
  return out;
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

  if (M == 0 || N == 0) {
    return torch::empty({M, N}, sr_c.options().dtype(out_dtype));
  }

  if (M >= 5) {
    auto maybe_out = plain8_a8_mma_try(a_c, sc_c, w_c, sr_c, eff_a8, out_dtype);
    if (maybe_out.has_value()) {
      return *maybe_out;
    }
  }

  if (M > kGemvMaxM) {
    auto out = torch::empty({M, N}, sr_c.options().dtype(out_dtype));
    for (int64_t m0 = 0; m0 < M; m0 += kGemvMaxM) {
      int64_t m1 = std::min<int64_t>(M, m0 + kGemvMaxM);
      out.slice(0, m0, m1).copy_(
          plain8_a8_matmul(a_c.slice(0, m0, m1), sc_c.slice(0, m0, m1), w_c, sr_c, a8_block_size, out_dtype));
    }
    return out;
  }

  c10::cuda::CUDAGuard device_guard(a_c.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  int sm_count = get_cached_sm_count(a_c.device().index());

  constexpr int kWarpsPerBlock = 4;
  int n_blocks = static_cast<int>((N + kWarpsPerBlock - 1) / kWarpsPerBlock);
  int num_kt = static_cast<int>(std::max<int64_t>(1, K / 16));
  int split_k = choose_split_k_global(static_cast<int>(M), n_blocks, num_kb, num_kt, 64, sm_count);
  if ((K & 3) != 0) split_k = 1;

  auto out = torch::empty({M, N}, sr_c.options().dtype(out_dtype));
  torch::Tensor partial;
  float* partial_ptr = nullptr;
  if (split_k > 1) {
    partial = torch::empty({split_k, M, N}, sr_c.options().dtype(torch::kFloat32));
    partial_ptr = partial.data_ptr<float>();
  }

  int out_dt = scalar_type_to_code(out_dtype);
  dim3 grid(static_cast<unsigned int>(n_blocks), static_cast<unsigned int>(split_k));
  dim3 block(kWarpsPerBlock * 32);

  auto launch = [&](auto m_tag) {
    constexpr int kM = decltype(m_tag)::value;
    plain8_a8_gemv_kernel<kM><<<grid, block, 0, stream>>>(
        a_c.data_ptr<int8_t>(), sc_c.data_ptr<float>(), w_c.data_ptr<uint8_t>(),
        sr_c.data_ptr<float>(), out.data_ptr(), partial_ptr, out_dt,
        static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
        num_kb, static_cast<int>(eff_a8), split_k);
  };

  if (M == 1) launch(std::integral_constant<int, 1>{});
  else if (M <= 2) launch(std::integral_constant<int, 2>{});
  else if (M <= 4) launch(std::integral_constant<int, 4>{});
  else launch(std::integral_constant<int, 8>{});

  if (split_k > 1) {
    launch_splitk_reduce(
        partial, sr_c, nullptr, out,
        static_cast<int>(M), static_cast<int>(N), split_k, 1.0f, 0.0f, out_dtype, stream);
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
  if (M == 0 || N == 0) return out;

  c10::cuda::CUDAGuard device_guard(x_c.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  if (M <= kGemvMaxM) {
    int sm_count = get_cached_sm_count(x_c.device().index());
    constexpr int kWarpsPerBlock = 4;
    int n_blocks = static_cast<int>((N + kWarpsPerBlock - 1) / kWarpsPerBlock);
    int num_kt = static_cast<int>(std::max<int64_t>(1, K / 16));
    int split_k = choose_split_k_global(static_cast<int>(M), n_blocks, num_kt, num_kt, 64, sm_count);

    torch::Tensor partial;
    float* partial_ptr = nullptr;
    if (split_k > 1) {
      partial = torch::empty({split_k, M, N}, sr_c.options().dtype(torch::kFloat32));
      partial_ptr = partial.data_ptr<float>();
    }

    int in_dt = scalar_type_to_code(x_c.scalar_type());
    int out_dt = scalar_type_to_code(out_dtype);
    dim3 grid(static_cast<unsigned int>(n_blocks), static_cast<unsigned int>(split_k));
    dim3 block(kWarpsPerBlock * 32);

    auto launch = [&](auto m_tag) {
      constexpr int kM = decltype(m_tag)::value;
      plain8_a16_gemv_kernel<kM><<<grid, block, 0, stream>>>(
          x_c.data_ptr(), in_dt, w_c.data_ptr<uint8_t>(), sr_c.data_ptr<float>(),
          out.data_ptr(), partial_ptr, out_dt,
          static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), split_k);
    };

    if (M == 1) launch(std::integral_constant<int, 1>{});
    else if (M <= 2) launch(std::integral_constant<int, 2>{});
    else if (M <= 4) launch(std::integral_constant<int, 4>{});
    else launch(std::integral_constant<int, 8>{});

    if (split_k > 1) {
      launch_splitk_reduce(
          partial, sr_c, nullptr, out,
          static_cast<int>(M), static_cast<int>(N), split_k, 1.0f, 0.0f, out_dtype, stream);
    }
    return out;
  }

  // M > 2: L2-resident <= 16 MiB chunked-N vectorized dequant + cuBLAS Tensor Core GEMM.
  c10::ScalarType compute_dtype =
      (out_dtype == torch::kFloat32 || x_c.scalar_type() == torch::kFloat32)
          ? torch::kFloat32
          : x_c.scalar_type();
  auto x_mat = (x_c.scalar_type() == compute_dtype) ? x_c : x_c.to(compute_dtype);
  int64_t elem_bytes = (compute_dtype == torch::kFloat32) ? 4 : 2;
  int64_t chunk_n = std::clamp<int64_t>((16LL << 20) / (K * elem_bytes), 256, N);
  if (chunk_n > 256 && chunk_n < N) chunk_n &= ~127LL;
  auto w_buf = torch::empty({chunk_n, K}, sr_c.options().dtype(compute_dtype));
  const uint8_t* q_ptr = w_c.data_ptr<uint8_t>();
  const float* sr_ptr = sr_c.data_ptr<float>();

  for (int64_t n0 = 0; n0 < N; n0 += chunk_n) {
    int64_t cnt = std::min<int64_t>(chunk_n, N - n0);
    auto w_slice = w_buf.slice(0, 0, cnt);
    if (compute_dtype == torch::kFloat32) {
      launch_dequant_u8_slice<float, float>(
          q_ptr + n0 * K, sr_ptr + n0, w_slice.data_ptr<float>(), cnt, K, stream);
    } else if (compute_dtype == torch::kBFloat16) {
      launch_dequant_u8_slice<float, __nv_bfloat16>(
          q_ptr + n0 * K, sr_ptr + n0,
          reinterpret_cast<__nv_bfloat16*>(w_slice.data_ptr<at::BFloat16>()), cnt, K, stream);
    } else if (compute_dtype == torch::kFloat16) {
      launch_dequant_u8_slice<float, __half>(
          q_ptr + n0 * K, sr_ptr + n0,
          reinterpret_cast<__half*>(w_slice.data_ptr<at::Half>()), cnt, K, stream);
    } else {
      TORCH_CHECK(false, "plain8_a16_matmul: unsupported compute_dtype ", compute_dtype);
    }

    auto out_slice = out.slice(1, n0, n0 + cnt);
    if (out_dtype == compute_dtype) {
      torch::mm_out(out_slice, x_mat, w_slice.t());
    } else {
      out_slice.copy_(torch::mm(x_mat, w_slice.t()).to(out_dtype));
    }
  }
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
    c10::cuda::CUDAGuard device_guard(w_c.device());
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

namespace {

template <int CodeId, typename OutT>
void launch_packedrow_rows_v3(
    const int64_t* idx_ptr,
    const uint32_t* w_ptr,
    const __half* sc_ptr,
    OutT* out_ptr,
    int64_t num_out_rows,
    int64_t R,
    int64_t d,
    int64_t rw,
    float unit_f,
    cudaStream_t stream) {
  constexpr int kWarpsPerBlock = 4;
  unsigned int blocks = static_cast<unsigned int>((num_out_rows + kWarpsPerBlock - 1) / kWarpsPerBlock);
  bool aligned8 = ((rw & 1) == 0) && ((reinterpret_cast<uintptr_t>(w_ptr) & 7u) == 0u);
  if (aligned8) {
    packedrow_rows_v3_kernel<CodeId, OutT, true><<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
        idx_ptr, w_ptr, sc_ptr, out_ptr, num_out_rows, R, d, rw, unit_f);
  } else {
    packedrow_rows_v3_kernel<CodeId, OutT, false><<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
        idx_ptr, w_ptr, sc_ptr, out_ptr, num_out_rows, R, d, rw, unit_f);
  }
}

}  // namespace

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
    c10::cuda::CUDAGuard device_guard(w_c.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    float unit_f = static_cast<float>(unit);
    FITQ_DISPATCH_CODE(code_id, {
      if (out_dtype == torch::kFloat32) {
        launch_packedrow_rows_v3<kCode, float>(
            idx_flat.data_ptr<int64_t>(), reinterpret_cast<const uint32_t*>(w_c.data_ptr()),
            reinterpret_cast<const __half*>(sc_c.data_ptr<at::Half>()),
            out_flat.data_ptr<float>(), num_tokens, R, d, rw, unit_f, stream);
      } else if (out_dtype == torch::kBFloat16) {
        launch_packedrow_rows_v3<kCode, __nv_bfloat16>(
            idx_flat.data_ptr<int64_t>(), reinterpret_cast<const uint32_t*>(w_c.data_ptr()),
            reinterpret_cast<const __half*>(sc_c.data_ptr<at::Half>()),
            reinterpret_cast<__nv_bfloat16*>(out_flat.data_ptr<at::BFloat16>()),
            num_tokens, R, d, rw, unit_f, stream);
      } else if (out_dtype == torch::kFloat16) {
        launch_packedrow_rows_v3<kCode, __half>(
            idx_flat.data_ptr<int64_t>(), reinterpret_cast<const uint32_t*>(w_c.data_ptr()),
            reinterpret_cast<const __half*>(sc_c.data_ptr<at::Half>()),
            reinterpret_cast<__half*>(out_flat.data_ptr<at::Half>()),
            num_tokens, R, d, rw, unit_f, stream);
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
    c10::cuda::CUDAGuard device_guard(w_c.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    float unit_f = static_cast<float>(unit);
    FITQ_DISPATCH_CODE(code_id, {
      if (out_dtype == torch::kFloat32) {
        launch_packedrow_rows_v3<kCode, float>(
            nullptr, reinterpret_cast<const uint32_t*>(w_c.data_ptr()),
            reinterpret_cast<const __half*>(sc_c.data_ptr<at::Half>()),
            out.data_ptr<float>(), R, R, d, rw, unit_f, stream);
      } else if (out_dtype == torch::kBFloat16) {
        launch_packedrow_rows_v3<kCode, __nv_bfloat16>(
            nullptr, reinterpret_cast<const uint32_t*>(w_c.data_ptr()),
            reinterpret_cast<const __half*>(sc_c.data_ptr<at::Half>()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            R, R, d, rw, unit_f, stream);
      } else if (out_dtype == torch::kFloat16) {
        launch_packedrow_rows_v3<kCode, __half>(
            nullptr, reinterpret_cast<const uint32_t*>(w_c.data_ptr()),
            reinterpret_cast<const __half*>(sc_c.data_ptr<at::Half>()),
            reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
            R, R, d, rw, unit_f, stream);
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

    auto launch_m = [&](auto* x_ptr, auto* o_ptr, auto m_tag, auto exact_tag) {
      using InT = std::remove_const_t<std::remove_pointer_t<decltype(x_ptr)>>;
      using OutT = std::remove_pointer_t<decltype(o_ptr)>;
      constexpr int kM = decltype(m_tag)::value;
      constexpr bool kExact = decltype(exact_tag)::value;
      int8row_gemv_kernel<InT, OutT, kM, kExact><<<grid, block, 0, stream>>>(
          x_ptr, w_c.data_ptr<uint8_t>(),
          reinterpret_cast<const __half*>(sc_c.data_ptr<at::Half>()),
          o_ptr, static_cast<int>(M), R, d);
    };

    auto dispatch_m = [&](auto* x_ptr, auto* o_ptr) {
      if (M == 1) launch_m(x_ptr, o_ptr, std::integral_constant<int, 1>{}, std::true_type{});
      else if (M == 2) launch_m(x_ptr, o_ptr, std::integral_constant<int, 2>{}, std::true_type{});
      else if (M <= 4) launch_m(x_ptr, o_ptr, std::integral_constant<int, 4>{}, std::false_type{});
      else launch_m(x_ptr, o_ptr, std::integral_constant<int, 8>{}, std::false_type{});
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

  // M > 2: L2-resident <= 16 MiB chunked vocab dequant + cuBLAS Tensor Core GEMM!
  c10::ScalarType compute_dtype =
      (out_dtype == torch::kFloat32) ? torch::kFloat32 : x_c.scalar_type();
  auto x_mat = (x_c.scalar_type() == compute_dtype) ? x_c : x_c.to(compute_dtype);
  int64_t elem_bytes = (compute_dtype == torch::kFloat32) ? 4 : 2;
  int64_t chunk_r = std::clamp<int64_t>((16LL << 20) / (d * elem_bytes), 256, R);
  if (chunk_r > 256 && chunk_r < R) chunk_r &= ~127LL;
  auto w_buf = torch::empty({chunk_r, d}, x_c.options().dtype(compute_dtype));

  const uint8_t* q_ptr = w_c.data_ptr<uint8_t>();
  const __half* sc_ptr = reinterpret_cast<const __half*>(sc_c.data_ptr<at::Half>());

  for (int64_t r0 = 0; r0 < R; r0 += chunk_r) {
    int64_t r1 = std::min<int64_t>(R, r0 + chunk_r);
    int64_t chunk = r1 - r0;
    auto w_slice = w_buf.slice(0, 0, chunk);
    if (compute_dtype == torch::kFloat32) {
      launch_dequant_u8_slice<__half, float>(
          q_ptr + r0 * d, sc_ptr + r0, w_slice.data_ptr<float>(), chunk, d, stream);
    } else if (compute_dtype == torch::kBFloat16) {
      launch_dequant_u8_slice<__half, __nv_bfloat16>(
          q_ptr + r0 * d, sc_ptr + r0,
          reinterpret_cast<__nv_bfloat16*>(w_slice.data_ptr<at::BFloat16>()), chunk, d, stream);
    } else if (compute_dtype == torch::kFloat16) {
      launch_dequant_u8_slice<__half, __half>(
          q_ptr + r0 * d, sc_ptr + r0,
          reinterpret_cast<__half*>(w_slice.data_ptr<at::Half>()), chunk, d, stream);
    } else {
      TORCH_CHECK(false, "int8row_matmul: unsupported compute dtype ", compute_dtype);
    }

    auto out_slice = out.slice(1, r0, r1);
    if (out_dtype == compute_dtype) {
      torch::mm_out(out_slice, x_mat, w_slice.t());
    } else {
      out_slice.copy_(torch::mm(x_mat, w_slice.t()).to(out_dtype));
    }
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
    int out_dt = scalar_type_to_code(out_dtype);
    float unit_f = static_cast<float>(unit);
    constexpr int kWarpsPerBlock = 4;
    unsigned int blocks = static_cast<unsigned int>((R + kWarpsPerBlock - 1) / kWarpsPerBlock);
    bool aligned8 = ((rw & 1) == 0) && ((reinterpret_cast<uintptr_t>(w_c.data_ptr()) & 7u) == 0u);

    auto launch_in = [&](auto* x_ptr, auto m_tag, auto exact_tag) {
      using InT = std::remove_const_t<std::remove_pointer_t<decltype(x_ptr)>>;
      constexpr int kM = decltype(m_tag)::value;
      constexpr bool kExact = decltype(exact_tag)::value;
      FITQ_DISPATCH_CODE(code_id, {
        TORCH_CHECK((d % FitqCodeTraits<kCode>::kV) == 0,
                    "packedrow_matmul: d=", d, " not divisible by V=", FitqCodeTraits<kCode>::kV);
        if (aligned8) {
          packedrow_gemv_v3_kernel<kCode, InT, kM, kExact, true><<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
              x_ptr, reinterpret_cast<const uint32_t*>(w_c.data_ptr()),
              reinterpret_cast<const __half*>(sc_c.data_ptr<at::Half>()),
              out.data_ptr(), out_dt, static_cast<int>(M), R, d, rw, unit_f);
        } else {
          packedrow_gemv_v3_kernel<kCode, InT, kM, kExact, false><<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
              x_ptr, reinterpret_cast<const uint32_t*>(w_c.data_ptr()),
              reinterpret_cast<const __half*>(sc_c.data_ptr<at::Half>()),
              out.data_ptr(), out_dt, static_cast<int>(M), R, d, rw, unit_f);
        }
      });
    };

    auto dispatch_m = [&](auto* x_ptr) {
      if (M == 1) launch_in(x_ptr, std::integral_constant<int, 1>{}, std::true_type{});
      else if (M == 2) launch_in(x_ptr, std::integral_constant<int, 2>{}, std::true_type{});
      else if (M <= 4) launch_in(x_ptr, std::integral_constant<int, 4>{}, std::false_type{});
      else launch_in(x_ptr, std::integral_constant<int, 8>{}, std::false_type{});
    };

    if (x_c.scalar_type() == torch::kBFloat16) dispatch_m(reinterpret_cast<const __nv_bfloat16*>(x_c.data_ptr<at::BFloat16>()));
    else if (x_c.scalar_type() == torch::kFloat16) dispatch_m(reinterpret_cast<const __half*>(x_c.data_ptr<at::Half>()));
    else if (x_c.scalar_type() == torch::kFloat32) dispatch_m(x_c.data_ptr<float>());
    else TORCH_CHECK(false, "packedrow_matmul: unsupported x dtype ", x_c.scalar_type());
    return out;
  }

  // M > 8: L2-resident <= 16 MiB chunked vocab dequant + cuBLAS Tensor Core GEMM!
  c10::ScalarType compute_dtype =
      (out_dtype == torch::kFloat32) ? torch::kFloat32 : x_c.scalar_type();
  auto x_mat = (x_c.scalar_type() == compute_dtype) ? x_c : x_c.to(compute_dtype);
  int64_t elem_bytes = (compute_dtype == torch::kFloat32) ? 4 : 2;
  int64_t chunk_r = std::clamp<int64_t>((16LL << 20) / (d * elem_bytes), 256, R);
  if (chunk_r > 256 && chunk_r < R) chunk_r &= ~127LL;
  auto w_buf = torch::empty({chunk_r, d}, x_c.options().dtype(compute_dtype));
  float unit_f = static_cast<float>(unit);

  for (int64_t r0 = 0; r0 < R; r0 += chunk_r) {
    int64_t r1 = std::min<int64_t>(R, r0 + chunk_r);
    int64_t chunk = r1 - r0;
    auto w_slice = w_buf.slice(0, 0, chunk);
    const uint32_t* w_sub = reinterpret_cast<const uint32_t*>(w_c.data_ptr()) + r0 * rw;
    const __half* sc_sub = reinterpret_cast<const __half*>(sc_c.data_ptr<at::Half>()) + r0;
    FITQ_DISPATCH_CODE(code_id, {
      TORCH_CHECK((d % FitqCodeTraits<kCode>::kV) == 0,
                  "packedrow_matmul: d=", d, " not divisible by V=", FitqCodeTraits<kCode>::kV);
      if (compute_dtype == torch::kFloat32) {
        launch_packedrow_rows_v3<kCode, float>(
            nullptr, w_sub, sc_sub, w_slice.data_ptr<float>(), chunk, chunk, d, rw, unit_f, stream);
      } else if (compute_dtype == torch::kBFloat16) {
        launch_packedrow_rows_v3<kCode, __nv_bfloat16>(
            nullptr, w_sub, sc_sub,
            reinterpret_cast<__nv_bfloat16*>(w_slice.data_ptr<at::BFloat16>()),
            chunk, chunk, d, rw, unit_f, stream);
      } else if (compute_dtype == torch::kFloat16) {
        launch_packedrow_rows_v3<kCode, __half>(
            nullptr, w_sub, sc_sub,
            reinterpret_cast<__half*>(w_slice.data_ptr<at::Half>()),
            chunk, chunk, d, rw, unit_f, stream);
      } else {
        TORCH_CHECK(false, "packedrow_matmul: unsupported compute dtype ", compute_dtype);
      }
    });
    auto out_slice = out.slice(1, r0, r1);
    if (out_dtype == compute_dtype) {
      torch::mm_out(out_slice, x_mat, w_slice.t());
    } else {
      out_slice.copy_(torch::mm(x_mat, w_slice.t()).to(out_dtype));
    }
  }
  return out;
}

}  // namespace vllm_fitq
