// SPDX-License-Identifier: Apache-2.0
// Independent FITQ 2.0 Regime B (prefill & batch-decode) sm_80+ INT8 Tensor Core GEMM
// and plain8_a8 INT8 Tensor Core GEMM (P1 V3):
// - 128x128x64 (8 warps, 2x4) & 64x128x64 (8 warps, 2x4, 16W/SM) + 32x64 & 16x64 (4 warps)
// - 3-stage A + 2-stage B + 2-stage W for packed (1 barrier/BK=64, 100% race-free)
// - 4-stage A + 4-stage B for plain8_a8 128x128 (64 KB opt-in smem)
// - Even-aligned ldmatrix.x4 B lane mapping (0 IMAD.MOV shuffles) + ^32u XOR k_sub=1
// - Hardware RZ init (mma_m16n8k32_s8_zero) + unrolled k64_per_kb==2 with interleaved
//   per-mi I2F+FFMA FP32 flush overlap + warp-private 0-barrier epilogue
// - Literal 0xFFFFFFFFu shuffle mask in decode_W_to_B (0 VOTEU/MATCH/BRA.DIV)
#include "fitq2_decode.cuh"
#include "fitq2_device_tuning.cuh"
#include "fitq2_ops.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace vllm_fitq {
namespace {

template <auto KernelFn>
void ensure_optin_smem(int device_idx, size_t smem_bytes) {
  if (smem_bytes <= 49152) return;
  static int configured[64] = {0};
  int bytes_i = static_cast<int>(smem_bytes);
  if (device_idx >= 0 && device_idx < 64 && configured[device_idx] >= bytes_i) {
    return;
  }
  cudaError_t err = cudaFuncSetAttribute(
      KernelFn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes_i);
  TORCH_CHECK(err == cudaSuccess,
              "cudaFuncSetAttribute(MaxDynamicSharedMemorySize=", bytes_i,
              ") failed: ", cudaGetErrorString(err));
  if (device_idx >= 0 && device_idx < 64) {
    configured[device_idx] = bytes_i;
  }
}

int mma_dtype_to_code(c10::ScalarType dt) {
  if (dt == torch::kFloat32) return 0;
  if (dt == torch::kBFloat16) return 1;
  if (dt == torch::kFloat16) return 2;
  TORCH_CHECK(false, "packed_gemm_mma: unsupported out_dtype ", dt);
}

__device__ __forceinline__ void store_elem(float* p, int64_t i, float v) { p[i] = v; }
__device__ __forceinline__ void store_elem(__half* p, int64_t i, float v) { p[i] = __float2half_rn(v); }
__device__ __forceinline__ void store_elem(__nv_bfloat16* p, int64_t i, float v) { p[i] = __float2bfloat16_rn(v); }

__device__ __forceinline__ int swizzle_c16(int row, int col16) {
  return col16 ^ ((row >> 1) & 3);
}

__device__ __forceinline__ void mma_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void mma_cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

__device__ __forceinline__ void cp_async_cg_16_addr(
    uint32_t dst_s, const void* src_gmem, int src_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst_s), "l"(src_gmem), "r"(src_bytes));
#else
  (void)dst_s; (void)src_gmem; (void)src_bytes;
#endif
}

__device__ __forceinline__ void cp_async_cg_16_full_addr(
    uint32_t dst_s, const void* src_gmem) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               :: "r"(dst_s), "l"(src_gmem));
#else
  (void)dst_s; (void)src_gmem;
#endif
}

__device__ __forceinline__ void cp_async_ca_8_addr(
    uint32_t dst_s, const void* src_gmem) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n"
               :: "r"(dst_s), "l"(src_gmem));
#else
  (void)dst_s; (void)src_gmem;
#endif
}

__device__ __forceinline__ void ldmatrix_x4_addr(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(smem_addr));
#elif defined(__CUDA_ARCH__)
#error "vllm-fitq MMA kernels require sm_80 or newer (__CUDA_ARCH__ >= 800)"
#else
  (void)r0; (void)r1; (void)r2; (void)r3; (void)smem_addr;
#endif
}

__device__ __forceinline__ void mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__)
#error "vllm-fitq MMA kernels require sm_80 or newer (__CUDA_ARCH__ >= 800)"
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void mma_m16n8k32_s8_zero(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {0, 0, 0, 0};\n"
      : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__)
#error "vllm-fitq MMA kernels require sm_80 or newer (__CUDA_ARCH__ >= 800)"
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

template <int kBM, int kBN>
struct MmaTileConfigV3;

template <>
struct MmaTileConfigV3<16, 64> {
  static constexpr int kNumWarps = 4, kThreads = 128, kMinBlocks = 4;
  static constexpr int kWN = 4, kMI = 1, kNIPairs = 1;  // 16 x 16 per warp
};
template <>
struct MmaTileConfigV3<32, 64> {
  static constexpr int kNumWarps = 4, kThreads = 128, kMinBlocks = 4;
  static constexpr int kWN = 2, kMI = 1, kNIPairs = 2;  // 16 x 32 per warp
};
template <>
struct MmaTileConfigV3<64, 64> {
  static constexpr int kNumWarps = 4, kThreads = 128, kMinBlocks = 2;
  static constexpr int kWN = 2, kMI = 2, kNIPairs = 2;  // 32 x 32 per warp (3-4 CTAs/SM, 0 spills!)
};
template <>
struct MmaTileConfigV3<128, 64> {
  static constexpr int kNumWarps = 4, kThreads = 128, kMinBlocks = 2;
  static constexpr int kWN = 2, kMI = 4, kNIPairs = 2;  // 64 x 32 per warp (2 CTAs/SM -> 0 barrier bubbles!)
};

// Shared memory layout for FITQ packed MMA V4 (<= 40 KB static even for 128x64 FQ6!).
// 3-stage A + 2-stage B + 2-stage W (100% race-free!).
template <int CodeId, int kBM, int kBN>
struct alignas(128) FitqMmaSmemV3 {
  using T = FitqCodeTraits<CodeId>;
  static constexpr int kNumWarps = MmaTileConfigV3<kBM, kBN>::kNumWarps;
  static constexpr int kWPad = (T::kW <= 16) ? 16 : ((T::kW + 3) & ~3);
  union {
    struct {
      uint4 A[3][kBM][4];
      uint4 B[2][kBN][4];
      uint32_t W[2][kNumWarps][4][kWPad];
    } main;
    float epi_f32[kNumWarps][16][40];
    uint16_t epi_b16[kNumWarps][16][40];
  };
};

// Shared memory layout for plain8_a8 MMA V4 (3-stage <= 36 KB static -> 2 CTAs/SM = 72 KB!).
template <int kBM, int kBN>
struct alignas(128) Plain8MmaSmemV3 {
  static constexpr int kNumWarps = MmaTileConfigV3<kBM, kBN>::kNumWarps;
  static constexpr int kStages = 3;
  union {
    struct {
      uint4 A[kStages][kBM][4];
      uint4 B[kStages][kBN][4];
    } main;
    float epi_f32[kNumWarps][16][40];
    uint16_t epi_b16[kNumWarps][16][40];
  };
};

// Unified warp-private 0-CTA-barrier epilogue for ALL 4 tiles (kWarpCols = kNIPairs * 16 in {16, 32}).
template <int kMI, int kNIPairs, bool kHasFactoredCentre, typename SmemT>
__device__ __forceinline__ void mma_store_epilogue_v3(
    SmemT& smem,
    const float acc_f[kMI][kNIPairs * 2][4],
    const float* __restrict__ s_row,
    const float* __restrict__ s_tok,
    void* __restrict__ out_ptr,
    float* __restrict__ partials_ptr,
    int out_dtype_code,
    int block_m,
    int block_n,
    int warp_id,
    int warp_m,
    int warp_n,
    int lane,
    int split_id,
    int M,
    int N,
    float unit,
    float centre_eff) {
  constexpr int kNI = kNIPairs * 2;
  constexpr int kWarpCols = kNIPairs * 16;  // 16 or 32
  constexpr int kF4PerRow = kWarpCols / 4;  // 4 or 8
  constexpr int kU4PerRow = kWarpCols / 8;  // 2 or 4
  constexpr int kF4Steps = (16 * kF4PerRow) / 32;  // 2 or 4
  constexpr int kU4Steps = (16 * kU4PerRow) / 32;  // 1 or 2
  int gid = lane >> 2;
  int tid4 = lane & 3;
  int gn_warp_base = block_n + warp_n;

  float rs0[kNI], rs1[kNI];
  if (partials_ptr == nullptr) {
#pragma unroll
    for (int ni = 0; ni < kNI; ++ni) {
      int gn0 = gn_warp_base + (ni << 3) + (tid4 << 1);
      rs0[ni] = (gn0 < N) ? (s_row[gn0] * unit) : 0.0f;
      rs1[ni] = (gn0 + 1 < N) ? (s_row[gn0 + 1] * unit) : 0.0f;
    }
  }

  bool vec_f32_ok = ((N & 3) == 0) &&
                    ((reinterpret_cast<uintptr_t>(partials_ptr ? static_cast<void*>(partials_ptr) : out_ptr) & 15u) == 0u);
  bool vec_b16_ok = ((N & 7) == 0) && ((reinterpret_cast<uintptr_t>(out_ptr) & 15u) == 0u);
  int64_t split_base = static_cast<int64_t>(split_id) * M * N;

#pragma unroll
  for (int mi = 0; mi < kMI; ++mi) {
    int m_tile_base = block_m + warp_m + mi * 16;
    int gm0 = m_tile_base + gid;
    int gm1 = gm0 + 8;

    if (partials_ptr != nullptr) {
#pragma unroll
      for (int ni = 0; ni < kNI; ++ni) {
        int col = (ni << 3) + (tid4 << 1);
        *reinterpret_cast<float2*>(&smem.epi_f32[warp_id][gid][col]) =
            make_float2(acc_f[mi][ni][0], acc_f[mi][ni][1]);
        *reinterpret_cast<float2*>(&smem.epi_f32[warp_id][gid + 8][col]) =
            make_float2(acc_f[mi][ni][2], acc_f[mi][ni][3]);
      }
      __syncwarp();
      if (vec_f32_ok) {
#pragma unroll
        for (int s = 0; s < kF4Steps; ++s) {
          int idx = lane + s * 32;
          int lr = idx / kF4PerRow;
          int lc4 = idx - lr * kF4PerRow;
          int gm = m_tile_base + lr;
          int gn = gn_warp_base + (lc4 << 2);
          if (gm < M && gn < N) {
            *reinterpret_cast<float4*>(partials_ptr + split_base + static_cast<int64_t>(gm) * N + gn) =
                *reinterpret_cast<const float4*>(&smem.epi_f32[warp_id][lr][lc4 << 2]);
          }
        }
      } else {
        for (int idx = lane; idx < 16 * kWarpCols; idx += 32) {
          int lr = idx / kWarpCols;
          int lc = idx - lr * kWarpCols;
          int gm = m_tile_base + lr;
          int gn = gn_warp_base + lc;
          if (gm < M && gn < N) {
            partials_ptr[split_base + static_cast<int64_t>(gm) * N + gn] = smem.epi_f32[warp_id][lr][lc];
          }
        }
      }
    } else {
      float st0 = 0.0f, st1 = 0.0f;
      if constexpr (kHasFactoredCentre) {
        st0 = (gm0 < M) ? s_tok[gm0] : 0.0f;
        st1 = (gm1 < M) ? s_tok[gm1] : 0.0f;
      }
      if (out_dtype_code == 0) {
#pragma unroll
        for (int ni = 0; ni < kNI; ++ni) {
          int col = (ni << 3) + (tid4 << 1);
          float v0 = kHasFactoredCentre ? (rs0[ni] * fmaf(-centre_eff, st0, acc_f[mi][ni][0])) : (rs0[ni] * acc_f[mi][ni][0]);
          float v1 = kHasFactoredCentre ? (rs1[ni] * fmaf(-centre_eff, st0, acc_f[mi][ni][1])) : (rs1[ni] * acc_f[mi][ni][1]);
          float v2 = kHasFactoredCentre ? (rs0[ni] * fmaf(-centre_eff, st1, acc_f[mi][ni][2])) : (rs0[ni] * acc_f[mi][ni][2]);
          float v3 = kHasFactoredCentre ? (rs1[ni] * fmaf(-centre_eff, st1, acc_f[mi][ni][3])) : (rs1[ni] * acc_f[mi][ni][3]);
          *reinterpret_cast<float2*>(&smem.epi_f32[warp_id][gid][col]) = make_float2(v0, v1);
          *reinterpret_cast<float2*>(&smem.epi_f32[warp_id][gid + 8][col]) = make_float2(v2, v3);
        }
        __syncwarp();
        float* out_f = reinterpret_cast<float*>(out_ptr);
        if (vec_f32_ok) {
#pragma unroll
          for (int s = 0; s < kF4Steps; ++s) {
            int idx = lane + s * 32;
            int lr = idx / kF4PerRow;
            int lc4 = idx - lr * kF4PerRow;
            int gm = m_tile_base + lr;
            int gn = gn_warp_base + (lc4 << 2);
            if (gm < M && gn < N) {
              *reinterpret_cast<float4*>(out_f + static_cast<int64_t>(gm) * N + gn) =
                  *reinterpret_cast<const float4*>(&smem.epi_f32[warp_id][lr][lc4 << 2]);
            }
          }
        } else {
          for (int idx = lane; idx < 16 * kWarpCols; idx += 32) {
            int lr = idx / kWarpCols;
            int lc = idx - lr * kWarpCols;
            int gm = m_tile_base + lr;
            int gn = gn_warp_base + lc;
            if (gm < M && gn < N) {
              out_f[static_cast<int64_t>(gm) * N + gn] = smem.epi_f32[warp_id][lr][lc];
            }
          }
        }
      } else {
#pragma unroll
        for (int ni = 0; ni < kNI; ++ni) {
          int col = (ni << 3) + (tid4 << 1);
          float v0 = kHasFactoredCentre ? (rs0[ni] * fmaf(-centre_eff, st0, acc_f[mi][ni][0])) : (rs0[ni] * acc_f[mi][ni][0]);
          float v1 = kHasFactoredCentre ? (rs1[ni] * fmaf(-centre_eff, st0, acc_f[mi][ni][1])) : (rs1[ni] * acc_f[mi][ni][1]);
          float v2 = kHasFactoredCentre ? (rs0[ni] * fmaf(-centre_eff, st1, acc_f[mi][ni][2])) : (rs0[ni] * acc_f[mi][ni][2]);
          float v3 = kHasFactoredCentre ? (rs1[ni] * fmaf(-centre_eff, st1, acc_f[mi][ni][3])) : (rs1[ni] * acc_f[mi][ni][3]);
          uint32_t p01, p23;
          if (out_dtype_code == 1) {
            __nv_bfloat162 b01 = __floats2bfloat162_rn(v0, v1);
            __nv_bfloat162 b23 = __floats2bfloat162_rn(v2, v3);
            p01 = *reinterpret_cast<const uint32_t*>(&b01);
            p23 = *reinterpret_cast<const uint32_t*>(&b23);
          } else {
            __half2 h01 = __floats2half2_rn(v0, v1);
            __half2 h23 = __floats2half2_rn(v2, v3);
            p01 = *reinterpret_cast<const uint32_t*>(&h01);
            p23 = *reinterpret_cast<const uint32_t*>(&h23);
          }
          *reinterpret_cast<uint32_t*>(&smem.epi_b16[warp_id][gid][col]) = p01;
          *reinterpret_cast<uint32_t*>(&smem.epi_b16[warp_id][gid + 8][col]) = p23;
        }
        __syncwarp();
        uint16_t* out_16 = reinterpret_cast<uint16_t*>(out_ptr);
        if (vec_b16_ok) {
#pragma unroll
          for (int s = 0; s < kU4Steps; ++s) {
            int idx = lane + s * 32;
            int lr = idx / kU4PerRow;
            int lc8 = idx - lr * kU4PerRow;
            int gm = m_tile_base + lr;
            int gn = gn_warp_base + (lc8 << 3);
            if (gm < M && gn < N) {
              *reinterpret_cast<uint4*>(out_16 + static_cast<int64_t>(gm) * N + gn) =
                  *reinterpret_cast<const uint4*>(&smem.epi_b16[warp_id][lr][lc8 << 3]);
            }
          }
        } else {
          for (int idx = lane; idx < 16 * kWarpCols; idx += 32) {
            int lr = idx / kWarpCols;
            int lc = idx - lr * kWarpCols;
            int gm = m_tile_base + lr;
            int gn = gn_warp_base + lc;
            if (gm < M && gn < N) {
              out_16[static_cast<int64_t>(gm) * N + gn] = smem.epi_b16[warp_id][lr][lc];
            }
          }
        }
      }
    }
    if (mi + 1 < kMI) __syncwarp();
  }
}

// ============================================================================
// High-throughput FITQ 2.0 INT8 Tensor Core MMA Kernel (V3).
// ============================================================================
template <int CodeId, int kBM, int kBN>
__global__ __launch_bounds__(MmaTileConfigV3<kBM, kBN>::kThreads, MmaTileConfigV3<kBM, kBN>::kMinBlocks)
void packed_gemm_mma_v3_kernel(
    const int8_t* __restrict__ a_i8,      // [M, K] (16B aligned, K % 64 == 0)
    const float* __restrict__ scale,      // [M, num_kb]
    const float* __restrict__ s_tok,      // [M]
    const uint32_t* __restrict__ streams, // [num_kt, num_nt, W]
    const float* __restrict__ s_row,      // [N]
    void* __restrict__ out_ptr,           // [M, N]
    float* __restrict__ partials_ptr,     // [split_k, M, N] or nullptr
    int out_dtype_code,
    int M,
    int N,
    int K,
    int num_kb,
    int k64_per_kb,
    int split_k,
    float unit) {
  using T = FitqCodeTraits<CodeId>;
  using Cfg = MmaTileConfigV3<kBM, kBN>;
  using Smem = FitqMmaSmemV3<CodeId, kBM, kBN>;
  constexpr int kThreads = Cfg::kThreads;
  constexpr int kMI = Cfg::kMI;
  constexpr int kNIPairs = Cfg::kNIPairs;
  constexpr int kNI = kNIPairs * 2;
  constexpr int kASteps = (kBM * 4 + kThreads - 1) / kThreads;  // 1 (16/32/64), 2 (128x128)
  constexpr bool kW16 = ((T::kW & 3) == 0);
  constexpr int kWVec = kW16 ? (T::kW >> 2) : (T::kW >> 1);
  constexpr int kWTotal = 4 * kWVec;
  constexpr int kWSteps = (kWTotal + 31) / 32;  // 1 (W<=32) or 2 (W=36..48)

  extern __shared__ __align__(128) uint8_t smem_raw[];
  Smem& smem = *reinterpret_cast<Smem*>(smem_raw);
  static_assert((sizeof(smem.main.A[0]) % 64u) == 0u &&
                    (sizeof(smem.main.A) % 64u) == 0u &&
                    (sizeof(smem.main.B[0]) % 64u) == 0u,
                "A and B smem stages must be 64B-aligned for ^32u XOR trick");

  int tid = threadIdx.x;
  int warp_id = tid >> 5;
  int lane = tid & 31;
  int gid = lane >> 2;

  int num_m_tiles = (M + kBM - 1) / kBM;
  int num_n_tiles = (N + kBN - 1) / kBN;
  constexpr int kGroupM = 8;
  int cta_id = static_cast<int>(blockIdx.x);
  int split_id = static_cast<int>(blockIdx.y);
  int width = kGroupM * num_n_tiles;
  int group_id = cta_id / width;
  int first_m = group_id * kGroupM;
  int group_size_m = min(num_m_tiles - first_m, kGroupM);
  int in_group = cta_id - group_id * width;
  int tile_m = first_m + (in_group % group_size_m);
  int tile_n = in_group / group_size_m;

  int block_m = tile_m * kBM;
  int block_n = tile_n * kBN;
  int nt_base = block_n >> 4;
  int num_nt = N >> 4;

  int warp_m = (warp_id / Cfg::kWN) * (kMI * 16);
  int warp_n = (warp_id % Cfg::kWN) * (kNIPairs * 16);

  int total_k64 = num_kb * k64_per_kb;
  int ks_start, ks_end, kb_start, kb_end;
  if (num_kb > 1) {
    kb_start = (split_id * num_kb) / split_k;
    kb_end = ((split_id + 1) * num_kb) / split_k;
    ks_start = kb_start * k64_per_kb;
    ks_end = kb_end * k64_per_kb;
  } else {
    kb_start = 0;
    kb_end = 1;
    ks_start = (split_id * total_k64) / split_k;
    ks_end = ((split_id + 1) * total_k64) / split_k;
  }
  int total_steps = ks_end - ks_start;

  constexpr uint32_t kAStageBytes = static_cast<uint32_t>(sizeof(smem.main.A[0]));
  constexpr uint32_t kBStageBytes = static_cast<uint32_t>(sizeof(smem.main.B[0]));
  constexpr uint32_t kWStageBytes = static_cast<uint32_t>(sizeof(smem.main.W[0]));
  static_assert((kAStageBytes % 64u) == 0u && (kBStageBytes % 64u) == 0u,
                "Stage byte strides must be 64B-aligned for ^32u XOR trick");

  uint32_t a_cp_smem0[kASteps];
  const int8_t* a_cp_gmem0[kASteps];
  int a_cp_bytes[kASteps];
#pragma unroll
  for (int u = 0; u < kASteps; ++u) {
    int idx = tid + u * kThreads;
    if (kBM * 4 >= kThreads || idx < kBM * 4) {
      int am = idx >> 2;
      int ak16 = idx & 3;
      int gm = block_m + am;
      bool valid = (gm < M);
      a_cp_smem0[u] = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.main.A[0][am][swizzle_c16(am, ak16)]));
      a_cp_gmem0[u] = valid ? (a_i8 + static_cast<int64_t>(gm) * K + (static_cast<int64_t>(ks_start) << 6) + (ak16 << 4)) : a_i8;
      a_cp_bytes[u] = valid ? 16 : 0;
    } else {
      a_cp_smem0[u] = 0u;
      a_cp_gmem0[u] = a_i8;
      a_cp_bytes[u] = 0;
    }
  }

  int64_t kt_stride = static_cast<int64_t>(num_nt) * T::kW;
  int my_nt = nt_base + warp_id;
  bool nt_valid = (my_nt < num_nt);
  uint32_t w_cp_smem0[kWSteps];
  const uint32_t* w_cp_gmem0[kWSteps];
  const uint32_t* w_nt_base =
      streams + (static_cast<int64_t>(ks_start) << 2) * kt_stride + static_cast<int64_t>(my_nt) * T::kW;
#pragma unroll
  for (int u = 0; u < kWSteps; ++u) {
    int idx = lane + u * 32;
    if (nt_valid && (idx < kWTotal)) {
      int kt_l = idx / kWVec;
      int v = idx - kt_l * kWVec;
      int word_off = kW16 ? (v << 2) : (v << 1);
      w_cp_smem0[u] = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.main.W[0][warp_id][kt_l][word_off]));
      w_cp_gmem0[u] = w_nt_base + static_cast<int64_t>(kt_l) * kt_stride + word_off;
    } else {
      w_cp_smem0[u] = 0u;
      w_cp_gmem0[u] = streams;
    }
  }
  int64_t w_step_stride = kt_stride << 2;

  // Precompute ldmatrix.x4 shared addresses for k_sub=0 ONLY; k_sub=1 is simply addr ^ 32u!
  // B uses even-aligned lane mapping so ldmatrix.x4 returns (r0,r1)=N0 and (r2,r3)=N1 (0 IMAD.MOV!).
  uint32_t a_ldm0[kMI];
#pragma unroll
  for (int mi = 0; mi < kMI; ++mi) {
    int a_r = warp_m + mi * 16 + (lane & 15);
    int c0 = lane >> 4;
    a_ldm0[mi] = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.main.A[0][a_r][swizzle_c16(a_r, c0)]));
  }
  uint32_t b_ldm0[kNIPairs];
#pragma unroll
  for (int p = 0; p < kNIPairs; ++p) {
    int b_r = warp_n + p * 16 + ((lane >> 4) << 3) + (lane & 7);
    int c_half = (lane >> 3) & 1;
    b_ldm0[p] = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.main.B[0][b_r][swizzle_c16(b_r, c_half)]));
  }

  int half = lane >> 4;
  int tile_r = lane & 15;
  int bn_row = (warp_id << 4) + tile_r;
  int b_swz_0 = swizzle_c16(bn_row, half);
  int b_swz_1 = swizzle_c16(bn_row, 2 + half);

  float acc_f[kMI][kNI][4];
  int32_t acc_i[kMI][kNI][4];
#pragma unroll
  for (int mi = 0; mi < kMI; ++mi) {
#pragma unroll
    for (int ni = 0; ni < kNI; ++ni) {
      acc_f[mi][ni][0] = 0.0f; acc_f[mi][ni][1] = 0.0f; acc_f[mi][ni][2] = 0.0f; acc_f[mi][ni][3] = 0.0f;
      acc_i[mi][ni][0] = 0;    acc_i[mi][ni][1] = 0;    acc_i[mi][ni][2] = 0;    acc_i[mi][ni][3] = 0;
    }
  }

  auto issue_cp_async_A_W = [&](uint32_t a_stg_off, uint32_t w_stg_off, int step_rel) {
    int64_t a_byte_delta = static_cast<int64_t>(step_rel) << 6;
#pragma unroll
    for (int u = 0; u < kASteps; ++u) {
      if (kBM * 4 >= kThreads || (tid + u * kThreads) < kBM * 4) {
        const int8_t* src = (a_cp_bytes[u] != 0) ? (a_cp_gmem0[u] + a_byte_delta) : a_i8;
        cp_async_cg_16_addr(a_cp_smem0[u] + a_stg_off, src, a_cp_bytes[u]);
      }
    }
    int64_t w_word_delta = static_cast<int64_t>(step_rel) * w_step_stride;
#pragma unroll
    for (int u = 0; u < kWSteps; ++u) {
      if (w_cp_smem0[u] != 0u) {
        if constexpr (kW16) {
          cp_async_cg_16_full_addr(w_cp_smem0[u] + w_stg_off, w_cp_gmem0[u] + w_word_delta);
        } else {
          cp_async_ca_8_addr(w_cp_smem0[u] + w_stg_off, w_cp_gmem0[u] + w_word_delta);
        }
      }
    }
  };

  auto decode_W_to_B = [&](int w_stage, int b_stage) {
    uint4 out0, out1;
    if (nt_valid) {
      uint32_t q4_0[4], q4_1[4];
      decode_tile_row_shfl<CodeId, true>(smem.main.W[w_stage][warp_id][half], tile_r, 0xFFFFFFFFu, q4_0);
      decode_tile_row_shfl<CodeId, true>(smem.main.W[w_stage][warp_id][2 + half], tile_r, 0xFFFFFFFFu, q4_1);
      out0 = make_uint4(q4_0[0], q4_0[1], q4_0[2], q4_0[3]);
      out1 = make_uint4(q4_1[0], q4_1[1], q4_1[2], q4_1[3]);
    } else {
      out0 = make_uint4(0u, 0u, 0u, 0u);
      out1 = make_uint4(0u, 0u, 0u, 0u);
    }
    smem.main.B[b_stage][bn_row][b_swz_0] = out0;
    smem.main.B[b_stage][bn_row][b_swz_1] = out1;
  };

  // Hold b_frag[kNIPairs][4] (4 or 8 regs) and double-buffer a_buf[2][4] (8 regs) across mi=0..kMI-1.
  auto mma_k32 = [&](uint32_t a_stg_off, uint32_t b_stg_off, auto zero_tag, auto xor_tag) {
    constexpr bool kZero = decltype(zero_tag)::value;
    constexpr uint32_t kXor = decltype(xor_tag)::value ? 32u : 0u;
    uint32_t bf[kNIPairs][4];
#pragma unroll
    for (int p = 0; p < kNIPairs; ++p) {
      ldmatrix_x4_addr(bf[p][0], bf[p][1], bf[p][2], bf[p][3], (b_ldm0[p] + b_stg_off) ^ kXor);
    }
    uint32_t ab[2][4];
    ldmatrix_x4_addr(ab[0][0], ab[0][1], ab[0][2], ab[0][3], (a_ldm0[0] + a_stg_off) ^ kXor);
#pragma unroll
    for (int mi = 0; mi < kMI; ++mi) {
      int c = mi & 1;
      if (mi + 1 < kMI) {
        ldmatrix_x4_addr(ab[c ^ 1][0], ab[c ^ 1][1], ab[c ^ 1][2], ab[c ^ 1][3],
                         (a_ldm0[mi + 1] + a_stg_off) ^ kXor);
      }
#pragma unroll
      for (int p = 0; p < kNIPairs; ++p) {
        if constexpr (kZero) {
          mma_m16n8k32_s8_zero(
              acc_i[mi][2 * p + 0][0], acc_i[mi][2 * p + 0][1],
              acc_i[mi][2 * p + 0][2], acc_i[mi][2 * p + 0][3],
              ab[c][0], ab[c][1], ab[c][2], ab[c][3], bf[p][0], bf[p][1]);
          mma_m16n8k32_s8_zero(
              acc_i[mi][2 * p + 1][0], acc_i[mi][2 * p + 1][1],
              acc_i[mi][2 * p + 1][2], acc_i[mi][2 * p + 1][3],
              ab[c][0], ab[c][1], ab[c][2], ab[c][3], bf[p][2], bf[p][3]);
        } else {
          mma_m16n8k32_s8(
              acc_i[mi][2 * p + 0][0], acc_i[mi][2 * p + 0][1],
              acc_i[mi][2 * p + 0][2], acc_i[mi][2 * p + 0][3],
              ab[c][0], ab[c][1], ab[c][2], ab[c][3], bf[p][0], bf[p][1]);
          mma_m16n8k32_s8(
              acc_i[mi][2 * p + 1][0], acc_i[mi][2 * p + 1][1],
              acc_i[mi][2 * p + 1][2], acc_i[mi][2 * p + 1][3],
              ab[c][0], ab[c][1], ab[c][2], ab[c][3], bf[p][2], bf[p][3]);
        }
      }
    }
  };

  if (total_steps > 0) {
    issue_cp_async_A_W(0u, 0u, 0);
    mma_cp_async_commit();
    if (total_steps > 1) {
      issue_cp_async_A_W(kAStageBytes, kWStageBytes, 1);
    }
    mma_cp_async_commit();

    mma_cp_async_wait<1>();
    __syncwarp();
    decode_W_to_B(0, 0);
    __syncthreads();

    uint32_t a_cur_off = 0u, a_nxt_off = kAStageBytes, a_load_off = 2u * kAStageBytes;

    // Fast path for standard Block-128 (k64_per_kb == 2, num_kb > 1):
    // 0 sub_k branches, hardware RZ init on step0/k_sub=0, compile-time B/W stages,
    // and per-mi interleaved I2F+FFMA FP32 flush overlapping Tensor Core & FP32 pipes!
    if (k64_per_kb == 2 && num_kb > 1) {
      for (int kb = kb_start; kb < kb_end; ++kb) {
        int step0 = (kb - kb_start) << 1;

        // ---- step0 (b_cur=0, w_load=0, w_nxt=1, b_nxt=1) ----
        if (step0 + 2 < total_steps) {
          issue_cp_async_A_W(a_load_off, 0u, step0 + 2);
        }
        mma_cp_async_commit();

        mma_k32(a_cur_off, 0u, std::true_type{}, std::false_type{});

        // step0 + 1 < total_steps is ALWAYS true because total_steps = 2*(kb_end - kb_start).
        mma_cp_async_wait<1>();
        __syncwarp();
        decode_W_to_B(1, 1);

        mma_k32(a_cur_off, 0u, std::false_type{}, std::true_type{});
        __syncthreads();

        uint32_t ta0 = a_cur_off; a_cur_off = a_nxt_off; a_nxt_off = a_load_off; a_load_off = ta0;

        // ---- step1 (b_cur=1, w_load=1, w_nxt=0, b_nxt=0) ----
        float sc0[kMI], sc1[kMI];
#pragma unroll
        for (int mi = 0; mi < kMI; ++mi) {
          int gm0 = block_m + warp_m + mi * 16 + gid;
          sc0[mi] = (gm0 < M) ? scale[static_cast<int64_t>(gm0) * num_kb + kb] : 0.0f;
          sc1[mi] = (gm0 + 8 < M) ? scale[static_cast<int64_t>(gm0 + 8) * num_kb + kb] : 0.0f;
        }

        if (step0 + 3 < total_steps) {
          issue_cp_async_A_W(a_load_off, kWStageBytes, step0 + 3);
        }
        mma_cp_async_commit();

        mma_k32(a_cur_off, kBStageBytes, std::false_type{}, std::false_type{});

        if (kb + 1 < kb_end) {
          mma_cp_async_wait<1>();
          __syncwarp();
          decode_W_to_B(0, 0);
        }

        // k_sub = 1 with per-mi interleaved I2F + FFMA flush (100% IEEE-754 exact).
        {
          uint32_t bf[kNIPairs][4];
#pragma unroll
          for (int p = 0; p < kNIPairs; ++p) {
            ldmatrix_x4_addr(bf[p][0], bf[p][1], bf[p][2], bf[p][3], (b_ldm0[p] + kBStageBytes) ^ 32u);
          }
          uint32_t ab[2][4];
          ldmatrix_x4_addr(ab[0][0], ab[0][1], ab[0][2], ab[0][3], (a_ldm0[0] + a_cur_off) ^ 32u);
#pragma unroll
          for (int mi = 0; mi < kMI; ++mi) {
            int c = mi & 1;
            if (mi + 1 < kMI) {
              ldmatrix_x4_addr(ab[c ^ 1][0], ab[c ^ 1][1], ab[c ^ 1][2], ab[c ^ 1][3],
                               (a_ldm0[mi + 1] + a_cur_off) ^ 32u);
            }
#pragma unroll
            for (int p = 0; p < kNIPairs; ++p) {
              mma_m16n8k32_s8(
                  acc_i[mi][2 * p + 0][0], acc_i[mi][2 * p + 0][1],
                  acc_i[mi][2 * p + 0][2], acc_i[mi][2 * p + 0][3],
                  ab[c][0], ab[c][1], ab[c][2], ab[c][3], bf[p][0], bf[p][1]);
              mma_m16n8k32_s8(
                  acc_i[mi][2 * p + 1][0], acc_i[mi][2 * p + 1][1],
                  acc_i[mi][2 * p + 1][2], acc_i[mi][2 * p + 1][3],
                  ab[c][0], ab[c][1], ab[c][2], ab[c][3], bf[p][2], bf[p][3]);
            }
#pragma unroll
            for (int ni = 0; ni < kNI; ++ni) {
              acc_f[mi][ni][0] = fmaf(static_cast<float>(acc_i[mi][ni][0]), sc0[mi], acc_f[mi][ni][0]);
              acc_f[mi][ni][1] = fmaf(static_cast<float>(acc_i[mi][ni][1]), sc0[mi], acc_f[mi][ni][1]);
              acc_f[mi][ni][2] = fmaf(static_cast<float>(acc_i[mi][ni][2]), sc1[mi], acc_f[mi][ni][2]);
              acc_f[mi][ni][3] = fmaf(static_cast<float>(acc_i[mi][ni][3]), sc1[mi], acc_f[mi][ni][3]);
            }
          }
        }
        __syncthreads();

        uint32_t ta1 = a_cur_off; a_cur_off = a_nxt_off; a_nxt_off = a_load_off; a_load_off = ta1;
      }
    } else {
      // General path: arbitrary k64_per_kb or per-row scale (num_kb == 1).
      int sub_k = 0;
      int kb = kb_start;
      int b_cur = 0;
      uint32_t b_cur_off = 0u;
      uint32_t w_load_off = 0u;

      for (int step = 0; step < total_steps; ++step) {
        int b_nxt = b_cur ^ 1;
        if (step + 2 < total_steps) {
          issue_cp_async_A_W(a_load_off, w_load_off, step + 2);
        }
        mma_cp_async_commit();

        mma_k32(a_cur_off, b_cur_off, std::false_type{}, std::false_type{});

        if (step + 1 < total_steps) {
          mma_cp_async_wait<1>();
          __syncwarp();
          decode_W_to_B(b_nxt, b_nxt);
        }

        mma_k32(a_cur_off, b_cur_off, std::false_type{}, std::true_type{});

        ++sub_k;
        if (sub_k == k64_per_kb || (num_kb == 1 && step == total_steps - 1)) {
#pragma unroll
          for (int mi = 0; mi < kMI; ++mi) {
            int gm0 = block_m + warp_m + mi * 16 + gid;
            int gm1 = gm0 + 8;
            float sc0 = (gm0 < M) ? scale[static_cast<int64_t>(gm0) * num_kb + kb] : 0.0f;
            float sc1 = (gm1 < M) ? scale[static_cast<int64_t>(gm1) * num_kb + kb] : 0.0f;
#pragma unroll
            for (int ni = 0; ni < kNI; ++ni) {
              acc_f[mi][ni][0] = fmaf(static_cast<float>(acc_i[mi][ni][0]), sc0, acc_f[mi][ni][0]);
              acc_f[mi][ni][1] = fmaf(static_cast<float>(acc_i[mi][ni][1]), sc0, acc_f[mi][ni][1]);
              acc_f[mi][ni][2] = fmaf(static_cast<float>(acc_i[mi][ni][2]), sc1, acc_f[mi][ni][2]);
              acc_f[mi][ni][3] = fmaf(static_cast<float>(acc_i[mi][ni][3]), sc1, acc_f[mi][ni][3]);
              acc_i[mi][ni][0] = 0; acc_i[mi][ni][1] = 0; acc_i[mi][ni][2] = 0; acc_i[mi][ni][3] = 0;
            }
          }
          sub_k = 0;
          if (num_kb > 1) ++kb;
        }
        __syncthreads();

        uint32_t ta = a_cur_off; a_cur_off = a_nxt_off; a_nxt_off = a_load_off; a_load_off = ta;
        b_cur = b_nxt;
        b_cur_off ^= kBStageBytes;
        w_load_off ^= kWStageBytes;
      }
    }
    mma_cp_async_wait<0>();
  }

  mma_store_epilogue_v3<kMI, kNIPairs, true>(
      smem, acc_f, s_row, s_tok, out_ptr, partials_ptr, out_dtype_code,
      block_m, block_n, warp_id, warp_m, warp_n, lane, split_id,
      M, N, unit, T::kCentreEff);
}

// ============================================================================
// Dedicated plain8_a8 INT8 Tensor Core MMA Kernel (V3: 128x128 8W 4-stage +
// even-pair ldmatrix + ^32u XOR + RZ init + interleaved I2F+FFMA flush).
// ============================================================================
template <int kBM, int kBN>
__global__ __launch_bounds__(MmaTileConfigV3<kBM, kBN>::kThreads, MmaTileConfigV3<kBM, kBN>::kMinBlocks)
void plain8_a8_mma_v3_kernel(
    const int8_t* __restrict__ a_i8,
    const float* __restrict__ scale,
    const uint8_t* __restrict__ q_u8,
    const float* __restrict__ s_row,
    void* __restrict__ out_ptr,
    float* __restrict__ partials_ptr,
    int out_dtype_code,
    int M,
    int N,
    int K,
    int num_kb,
    int k64_per_kb,
    int split_k) {
  using Cfg = MmaTileConfigV3<kBM, kBN>;
  using Smem = Plain8MmaSmemV3<kBM, kBN>;
  constexpr int kThreads = Cfg::kThreads;
  constexpr int kStages = Smem::kStages;
  constexpr int kMI = Cfg::kMI;
  constexpr int kNIPairs = Cfg::kNIPairs;
  constexpr int kNI = kNIPairs * 2;
  constexpr int kASteps = (kBM * 4 + kThreads - 1) / kThreads;
  constexpr int kBSteps = (kBN * 4 + kThreads - 1) / kThreads;  // 2 for all 4 tiles!

  extern __shared__ __align__(128) uint8_t smem_raw[];
  Smem& smem = *reinterpret_cast<Smem*>(smem_raw);
  static_assert((sizeof(smem.main.A[0]) % 64u) == 0u &&
                    (sizeof(smem.main.A) % 64u) == 0u &&
                    (sizeof(smem.main.B[0]) % 64u) == 0u,
                "A and B smem stages must be 64B-aligned for ^32u XOR trick");

  int tid = threadIdx.x;
  int warp_id = tid >> 5;
  int lane = tid & 31;
  int gid = lane >> 2;

  int num_m_tiles = (M + kBM - 1) / kBM;
  int num_n_tiles = (N + kBN - 1) / kBN;
  constexpr int kGroupM = 8;
  int cta_id = static_cast<int>(blockIdx.x);
  int split_id = static_cast<int>(blockIdx.y);
  int width = kGroupM * num_n_tiles;
  int group_id = cta_id / width;
  int first_m = group_id * kGroupM;
  int group_size_m = min(num_m_tiles - first_m, kGroupM);
  int in_group = cta_id - group_id * width;
  int tile_m = first_m + (in_group % group_size_m);
  int tile_n = in_group / group_size_m;

  int block_m = tile_m * kBM;
  int block_n = tile_n * kBN;
  int warp_m = (warp_id / Cfg::kWN) * (kMI * 16);
  int warp_n = (warp_id % Cfg::kWN) * (kNIPairs * 16);

  int total_k64 = num_kb * k64_per_kb;
  int ks_start, ks_end, kb_start, kb_end;
  if (num_kb > 1) {
    kb_start = (split_id * num_kb) / split_k;
    kb_end = ((split_id + 1) * num_kb) / split_k;
    ks_start = kb_start * k64_per_kb;
    ks_end = kb_end * k64_per_kb;
  } else {
    kb_start = 0;
    kb_end = 1;
    ks_start = (split_id * total_k64) / split_k;
    ks_end = ((split_id + 1) * total_k64) / split_k;
  }
  int total_steps = ks_end - ks_start;

  constexpr uint32_t kAStageBytes = static_cast<uint32_t>(sizeof(smem.main.A[0]));
  constexpr uint32_t kBStageBytes = static_cast<uint32_t>(sizeof(smem.main.B[0]));

  uint32_t a_cp_smem0[kASteps];
  const int8_t* a_cp_gmem0[kASteps];
  int a_cp_bytes[kASteps];
#pragma unroll
  for (int u = 0; u < kASteps; ++u) {
    int idx = tid + u * kThreads;
    if (kBM * 4 >= kThreads || idx < kBM * 4) {
      int am = idx >> 2;
      int ak16 = idx & 3;
      int gm = block_m + am;
      bool valid = (gm < M);
      a_cp_smem0[u] = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.main.A[0][am][swizzle_c16(am, ak16)]));
      a_cp_gmem0[u] = valid ? (a_i8 + static_cast<int64_t>(gm) * K + (static_cast<int64_t>(ks_start) << 6) + (ak16 << 4)) : a_i8;
      a_cp_bytes[u] = valid ? 16 : 0;
    } else {
      a_cp_smem0[u] = 0u;
      a_cp_gmem0[u] = a_i8;
      a_cp_bytes[u] = 0;
    }
  }

  uint32_t b_cp_smem0[kBSteps];
  const uint8_t* b_cp_gmem0[kBSteps];
  int b_cp_bytes[kBSteps];
#pragma unroll
  for (int u = 0; u < kBSteps; ++u) {
    int idx = tid + u * kThreads;
    int bn = idx >> 2;
    int bk16 = idx & 3;
    int gn = block_n + bn;
    bool valid = (gn < N);
    b_cp_smem0[u] = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.main.B[0][bn][swizzle_c16(bn, bk16)]));
    b_cp_gmem0[u] = valid ? (q_u8 + static_cast<int64_t>(gn) * K + (static_cast<int64_t>(ks_start) << 6) + (bk16 << 4)) : q_u8;
    b_cp_bytes[u] = valid ? 16 : 0;
  }

  uint32_t a_ldm0[kMI];
#pragma unroll
  for (int mi = 0; mi < kMI; ++mi) {
    int a_r = warp_m + mi * 16 + (lane & 15);
    int c0 = lane >> 4;
    a_ldm0[mi] = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.main.A[0][a_r][swizzle_c16(a_r, c0)]));
  }
  uint32_t b_ldm0[kNIPairs];
#pragma unroll
  for (int p = 0; p < kNIPairs; ++p) {
    int b_r = warp_n + p * 16 + ((lane >> 4) << 3) + (lane & 7);
    int c_half = (lane >> 3) & 1;
    b_ldm0[p] = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.main.B[0][b_r][swizzle_c16(b_r, c_half)]));
  }

  float acc_f[kMI][kNI][4];
  int32_t acc_i[kMI][kNI][4];
#pragma unroll
  for (int mi = 0; mi < kMI; ++mi) {
#pragma unroll
    for (int ni = 0; ni < kNI; ++ni) {
      acc_f[mi][ni][0] = 0.0f; acc_f[mi][ni][1] = 0.0f; acc_f[mi][ni][2] = 0.0f; acc_f[mi][ni][3] = 0.0f;
      acc_i[mi][ni][0] = 0;    acc_i[mi][ni][1] = 0;    acc_i[mi][ni][2] = 0;    acc_i[mi][ni][3] = 0;
    }
  }

  auto issue_cp_async_A_B = [&](uint32_t a_stg_off, uint32_t b_stg_off, int step_rel) {
    int64_t delta = static_cast<int64_t>(step_rel) << 6;
#pragma unroll
    for (int u = 0; u < kASteps; ++u) {
      if (kBM * 4 >= kThreads || (tid + u * kThreads) < kBM * 4) {
        const int8_t* src = (a_cp_bytes[u] != 0) ? (a_cp_gmem0[u] + delta) : a_i8;
        cp_async_cg_16_addr(a_cp_smem0[u] + a_stg_off, src, a_cp_bytes[u]);
      }
    }
#pragma unroll
    for (int u = 0; u < kBSteps; ++u) {
      const uint8_t* src = (b_cp_bytes[u] != 0) ? (b_cp_gmem0[u] + delta) : q_u8;
      cp_async_cg_16_addr(b_cp_smem0[u] + b_stg_off, src, b_cp_bytes[u]);
    }
  };

  auto mma_k32_p8 = [&](uint32_t a_stg_off, uint32_t b_stg_off, auto zero_tag, auto xor_tag) {
    constexpr bool kZero = decltype(zero_tag)::value;
    constexpr uint32_t kXor = decltype(xor_tag)::value ? 32u : 0u;
    uint32_t bf[kNIPairs][4];
#pragma unroll
    for (int p = 0; p < kNIPairs; ++p) {
      ldmatrix_x4_addr(bf[p][0], bf[p][1], bf[p][2], bf[p][3], (b_ldm0[p] + b_stg_off) ^ kXor);
      bf[p][0] ^= 0x80808080u;
      bf[p][1] ^= 0x80808080u;
      bf[p][2] ^= 0x80808080u;
      bf[p][3] ^= 0x80808080u;
    }
    uint32_t ab[2][4];
    ldmatrix_x4_addr(ab[0][0], ab[0][1], ab[0][2], ab[0][3], (a_ldm0[0] + a_stg_off) ^ kXor);
#pragma unroll
    for (int mi = 0; mi < kMI; ++mi) {
      int c = mi & 1;
      if (mi + 1 < kMI) {
        ldmatrix_x4_addr(ab[c ^ 1][0], ab[c ^ 1][1], ab[c ^ 1][2], ab[c ^ 1][3],
                         (a_ldm0[mi + 1] + a_stg_off) ^ kXor);
      }
#pragma unroll
      for (int p = 0; p < kNIPairs; ++p) {
        if constexpr (kZero) {
          mma_m16n8k32_s8_zero(
              acc_i[mi][2 * p + 0][0], acc_i[mi][2 * p + 0][1],
              acc_i[mi][2 * p + 0][2], acc_i[mi][2 * p + 0][3],
              ab[c][0], ab[c][1], ab[c][2], ab[c][3], bf[p][0], bf[p][1]);
          mma_m16n8k32_s8_zero(
              acc_i[mi][2 * p + 1][0], acc_i[mi][2 * p + 1][1],
              acc_i[mi][2 * p + 1][2], acc_i[mi][2 * p + 1][3],
              ab[c][0], ab[c][1], ab[c][2], ab[c][3], bf[p][2], bf[p][3]);
        } else {
          mma_m16n8k32_s8(
              acc_i[mi][2 * p + 0][0], acc_i[mi][2 * p + 0][1],
              acc_i[mi][2 * p + 0][2], acc_i[mi][2 * p + 0][3],
              ab[c][0], ab[c][1], ab[c][2], ab[c][3], bf[p][0], bf[p][1]);
          mma_m16n8k32_s8(
              acc_i[mi][2 * p + 1][0], acc_i[mi][2 * p + 1][1],
              acc_i[mi][2 * p + 1][2], acc_i[mi][2 * p + 1][3],
              ab[c][0], ab[c][1], ab[c][2], ab[c][3], bf[p][2], bf[p][3]);
        }
      }
    }
  };

  auto stage_off_a = [](int stg) -> uint32_t {
    return static_cast<uint32_t>(stg) * kAStageBytes;
  };
  auto stage_off_b = [](int stg) -> uint32_t {
    return static_cast<uint32_t>(stg) * kBStageBytes;
  };
  auto next_stg = [](int s) -> int {
    if constexpr (kStages == 4) return (s + 1) & 3;
    else return (s == 2) ? 0 : (s + 1);
  };

  if (total_steps > 0) {
#pragma unroll
    for (int s = 0; s < kStages - 1; ++s) {
      if (s < total_steps) {
        issue_cp_async_A_B(stage_off_a(s), stage_off_b(s), s);
      }
      mma_cp_async_commit();
    }
    mma_cp_async_wait<kStages - 2>();
    __syncthreads();

    int stg_cur = 0;
    int stg_load = kStages - 1;

    if (k64_per_kb == 2 && num_kb > 1) {
      for (int kb = kb_start; kb < kb_end; ++kb) {
        int step0 = (kb - kb_start) << 1;

        // ---- step0 ----
        if (step0 + (kStages - 1) < total_steps) {
          issue_cp_async_A_B(stage_off_a(stg_load), stage_off_b(stg_load), step0 + (kStages - 1));
        }
        mma_cp_async_commit();

        uint32_t ao0 = stage_off_a(stg_cur);
        uint32_t bo0 = stage_off_b(stg_cur);
        mma_k32_p8(ao0, bo0, std::true_type{}, std::false_type{});
        mma_k32_p8(ao0, bo0, std::false_type{}, std::true_type{});

        mma_cp_async_wait<kStages - 2>();
        __syncthreads();
        stg_cur = next_stg(stg_cur);
        stg_load = next_stg(stg_load);

        // ---- step1 ----
        float sc0[kMI], sc1[kMI];
#pragma unroll
        for (int mi = 0; mi < kMI; ++mi) {
          int gm0 = block_m + warp_m + mi * 16 + gid;
          sc0[mi] = (gm0 < M) ? scale[static_cast<int64_t>(gm0) * num_kb + kb] : 0.0f;
          sc1[mi] = (gm0 + 8 < M) ? scale[static_cast<int64_t>(gm0 + 8) * num_kb + kb] : 0.0f;
        }

        if (step0 + kStages < total_steps) {
          issue_cp_async_A_B(stage_off_a(stg_load), stage_off_b(stg_load), step0 + kStages);
        }
        mma_cp_async_commit();

        uint32_t ao1 = stage_off_a(stg_cur);
        uint32_t bo1 = stage_off_b(stg_cur);
        mma_k32_p8(ao1, bo1, std::false_type{}, std::false_type{});

        // k_sub = 1 + interleaved per-mi I2F + FFMA flush.
        {
          uint32_t bf[kNIPairs][4];
#pragma unroll
          for (int p = 0; p < kNIPairs; ++p) {
            ldmatrix_x4_addr(bf[p][0], bf[p][1], bf[p][2], bf[p][3], (b_ldm0[p] + bo1) ^ 32u);
            bf[p][0] ^= 0x80808080u;
            bf[p][1] ^= 0x80808080u;
            bf[p][2] ^= 0x80808080u;
            bf[p][3] ^= 0x80808080u;
          }
          uint32_t ab[2][4];
          ldmatrix_x4_addr(ab[0][0], ab[0][1], ab[0][2], ab[0][3], (a_ldm0[0] + ao1) ^ 32u);
#pragma unroll
          for (int mi = 0; mi < kMI; ++mi) {
            int c = mi & 1;
            if (mi + 1 < kMI) {
              ldmatrix_x4_addr(ab[c ^ 1][0], ab[c ^ 1][1], ab[c ^ 1][2], ab[c ^ 1][3],
                               (a_ldm0[mi + 1] + ao1) ^ 32u);
            }
#pragma unroll
            for (int p = 0; p < kNIPairs; ++p) {
              mma_m16n8k32_s8(
                  acc_i[mi][2 * p + 0][0], acc_i[mi][2 * p + 0][1],
                  acc_i[mi][2 * p + 0][2], acc_i[mi][2 * p + 0][3],
                  ab[c][0], ab[c][1], ab[c][2], ab[c][3], bf[p][0], bf[p][1]);
              mma_m16n8k32_s8(
                  acc_i[mi][2 * p + 1][0], acc_i[mi][2 * p + 1][1],
                  acc_i[mi][2 * p + 1][2], acc_i[mi][2 * p + 1][3],
                  ab[c][0], ab[c][1], ab[c][2], ab[c][3], bf[p][2], bf[p][3]);
            }
#pragma unroll
            for (int ni = 0; ni < kNI; ++ni) {
              acc_f[mi][ni][0] = fmaf(static_cast<float>(acc_i[mi][ni][0]), sc0[mi], acc_f[mi][ni][0]);
              acc_f[mi][ni][1] = fmaf(static_cast<float>(acc_i[mi][ni][1]), sc0[mi], acc_f[mi][ni][1]);
              acc_f[mi][ni][2] = fmaf(static_cast<float>(acc_i[mi][ni][2]), sc1[mi], acc_f[mi][ni][2]);
              acc_f[mi][ni][3] = fmaf(static_cast<float>(acc_i[mi][ni][3]), sc1[mi], acc_f[mi][ni][3]);
            }
          }
        }

        if (kb + 1 < kb_end) {
          mma_cp_async_wait<kStages - 2>();
        }
        __syncthreads();
        stg_cur = next_stg(stg_cur);
        stg_load = next_stg(stg_load);
      }
    } else {
      int sub_k = 0;
      int kb = kb_start;
      for (int step = 0; step < total_steps; ++step) {
        if (step + (kStages - 1) < total_steps) {
          issue_cp_async_A_B(stage_off_a(stg_load), stage_off_b(stg_load), step + (kStages - 1));
        }
        mma_cp_async_commit();

        uint32_t ao = stage_off_a(stg_cur);
        uint32_t bo = stage_off_b(stg_cur);
        mma_k32_p8(ao, bo, std::false_type{}, std::false_type{});
        mma_k32_p8(ao, bo, std::false_type{}, std::true_type{});

        ++sub_k;
        if (sub_k == k64_per_kb || (num_kb == 1 && step == total_steps - 1)) {
#pragma unroll
          for (int mi = 0; mi < kMI; ++mi) {
            int gm0 = block_m + warp_m + mi * 16 + gid;
            int gm1 = gm0 + 8;
            float sc0 = (gm0 < M) ? scale[static_cast<int64_t>(gm0) * num_kb + kb] : 0.0f;
            float sc1 = (gm1 < M) ? scale[static_cast<int64_t>(gm1) * num_kb + kb] : 0.0f;
#pragma unroll
            for (int ni = 0; ni < kNI; ++ni) {
              acc_f[mi][ni][0] = fmaf(static_cast<float>(acc_i[mi][ni][0]), sc0, acc_f[mi][ni][0]);
              acc_f[mi][ni][1] = fmaf(static_cast<float>(acc_i[mi][ni][1]), sc0, acc_f[mi][ni][1]);
              acc_f[mi][ni][2] = fmaf(static_cast<float>(acc_i[mi][ni][2]), sc1, acc_f[mi][ni][2]);
              acc_f[mi][ni][3] = fmaf(static_cast<float>(acc_i[mi][ni][3]), sc1, acc_f[mi][ni][3]);
              acc_i[mi][ni][0] = 0; acc_i[mi][ni][1] = 0; acc_i[mi][ni][2] = 0; acc_i[mi][ni][3] = 0;
            }
          }
          sub_k = 0;
          if (num_kb > 1) ++kb;
        }

        if (step + 1 < total_steps) {
          mma_cp_async_wait<kStages - 2>();
        }
        __syncthreads();
        stg_cur = next_stg(stg_cur);
        stg_load = next_stg(stg_load);
      }
    }
    mma_cp_async_wait<0>();
  }

  mma_store_epilogue_v3<kMI, kNIPairs, false>(
      smem, acc_f, s_row, nullptr, out_ptr, partials_ptr, out_dtype_code,
      block_m, block_n, warp_id, warp_m, warp_n, lane, split_id,
      M, N, 1.0f, 0.0f);
}

// Legacy BK=32 fallback (only used when K % 64 == 32 or eff_a8 % 64 == 32 or unaligned).
template <int CodeId, typename OutT>
__global__ void packed_gemm_mma_bk32_fallback_kernel(
    const int8_t* __restrict__ a_i8,
    const float* __restrict__ scale,
    const float* __restrict__ s_tok,
    const uint32_t* __restrict__ streams,
    const float* __restrict__ s_row,
    OutT* __restrict__ out,
    int M,
    int N,
    int K,
    int num_kb,
    int k32_per_kb,
    float unit) {
  using T = FitqCodeTraits<CodeId>;
  constexpr int kBM = 64, kBN = 64, kSmStride = 9;
  __shared__ uint32_t smem_A[kBM][kSmStride];
  __shared__ uint32_t smem_B[kBN][kSmStride];
  alignas(16) __shared__ uint32_t smem_W[4][2][48];

  int tid = threadIdx.x;
  int warp_id = tid >> 5;
  int lane = tid & 31;
  int gid = lane >> 2;
  int tid4 = lane & 3;

  int num_n_tiles = (N + 63) / 64;
  int tile_m = static_cast<int>(blockIdx.x) / num_n_tiles;
  int tile_n = static_cast<int>(blockIdx.x) - tile_m * num_n_tiles;
  int block_m = tile_m * kBM;
  int block_n = tile_n * kBN;
  int nt_base = block_n >> 4;
  int num_nt = N >> 4;

  int warp_m = (warp_id >> 1) * 32;
  int warp_n = (warp_id & 1) * 32;

  float acc_f[2][4][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int ni = 0; ni < 4; ++ni)
      acc_f[mi][ni][0] = acc_f[mi][ni][1] = acc_f[mi][ni][2] = acc_f[mi][ni][3] = 0.0f;

  const uint32_t* a_u32 = reinterpret_cast<const uint32_t*>(a_i8);
  int k_u32_stride = K >> 2;
  int64_t kt_stride = static_cast<int64_t>(num_nt) * T::kW;
  int my_nt = nt_base + warp_id;
  int half_id = lane >> 4;
  int tile_r = lane & 15;

  for (int kb = 0; kb < num_kb; ++kb) {
    int32_t acc_i[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
      for (int ni = 0; ni < 4; ++ni)
        acc_i[mi][ni][0] = acc_i[mi][ni][1] = acc_i[mi][ni][2] = acc_i[mi][ni][3] = 0;

    int kt_kb_base = kb * (k32_per_kb * 2);
    for (int ks = 0; ks < k32_per_kb; ++ks) {
      int kt0 = kt_kb_base + ks * 2;
      int k_u32_off = kt0 << 2;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        int elem = tid + u * 128;
        int am = elem >> 3;
        int ak = elem & 7;
        int gm = block_m + am;
        smem_A[am][ak] = (gm < M) ? a_u32[static_cast<int64_t>(gm) * k_u32_stride + k_u32_off + ak] : 0u;
      }
      if (my_nt < num_nt) {
        const uint32_t* src0 = streams + static_cast<int64_t>(kt0) * kt_stride + static_cast<int64_t>(my_nt) * T::kW;
        const uint32_t* src1 = src0 + kt_stride;
#pragma unroll
        for (int i = lane; i < T::kW; i += 32) {
          smem_W[warp_id][0][i] = src0[i];
          smem_W[warp_id][1][i] = src1[i];
        }
        __syncwarp();
        uint32_t q4[4];
        decode_tile_row_shfl<CodeId, true>(smem_W[warp_id][half_id], tile_r, 0xFFFFFFFFu, q4);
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

      uint32_t a_frag[2][4], b_frag[4][2];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        int r0 = warp_m + mi * 16 + gid;
        a_frag[mi][0] = smem_A[r0][tid4];
        a_frag[mi][1] = smem_A[r0 + 8][tid4];
        a_frag[mi][2] = smem_A[r0][4 + tid4];
        a_frag[mi][3] = smem_A[r0 + 8][4 + tid4];
      }
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        int bn_r = warp_n + ni * 8 + gid;
        b_frag[ni][0] = smem_B[bn_r][tid4];
        b_frag[ni][1] = smem_B[bn_r][4 + tid4];
      }
#pragma unroll
      for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
          mma_m16n8k32_s8(
              acc_i[mi][ni][0], acc_i[mi][ni][1], acc_i[mi][ni][2], acc_i[mi][ni][3],
              a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
              b_frag[ni][0], b_frag[ni][1]);
      __syncthreads();
    }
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
        if (gm0 < M) store_elem(out, static_cast<int64_t>(gm0) * N + gn0, rs0 * fmaf(-T::kCentreEff, st0, acc_f[mi][ni][0]));
        if (gm1 < M) store_elem(out, static_cast<int64_t>(gm1) * N + gn0, rs0 * fmaf(-T::kCentreEff, st1, acc_f[mi][ni][2]));
      }
      if (gn1 < N) {
        float rs1 = s_row[gn1] * unit;
        if (gm0 < M) store_elem(out, static_cast<int64_t>(gm0) * N + gn1, rs1 * fmaf(-T::kCentreEff, st0, acc_f[mi][ni][1]));
        if (gm1 < M) store_elem(out, static_cast<int64_t>(gm1) * N + gn1, rs1 * fmaf(-T::kCentreEff, st1, acc_f[mi][ni][3]));
      }
    }
  }
}

// Vectorized 1D deterministic Split-K reduction kernel.
template <typename OutT>
__global__ void mma_splitk_reduce_vec4_kernel(
    const float* __restrict__ partials,
    const float* __restrict__ s_row,
    const float* __restrict__ s_tok,
    OutT* __restrict__ out,
    int64_t M,
    int64_t N,
    int split_k,
    float unit,
    float centre_eff) {
  int64_t n4 = N >> 2;
  int64_t total_vec = M * n4;
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_vec) return;

  int64_t m = idx / n4;
  int64_t c4 = idx - m * n4;
  int64_t n0 = c4 << 2;
  int64_t stride = M * N;
  int64_t base = m * N + n0;

  float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll 4
  for (int s = 0; s < split_k; ++s) {
    float4 p = *reinterpret_cast<const float4*>(partials + static_cast<int64_t>(s) * stride + base);
    sum.x += p.x;
    sum.y += p.y;
    sum.z += p.z;
    sum.w += p.w;
  }

  float4 sr = *reinterpret_cast<const float4*>(s_row + n0);
  float v0, v1, v2, v3;
  if (s_tok != nullptr) {
    float st = s_tok[m];
    v0 = (sr.x * unit) * fmaf(-centre_eff, st, sum.x);
    v1 = (sr.y * unit) * fmaf(-centre_eff, st, sum.y);
    v2 = (sr.z * unit) * fmaf(-centre_eff, st, sum.z);
    v3 = (sr.w * unit) * fmaf(-centre_eff, st, sum.w);
  } else {
    v0 = (sr.x * unit) * sum.x;
    v1 = (sr.y * unit) * sum.y;
    v2 = (sr.z * unit) * sum.z;
    v3 = (sr.w * unit) * sum.w;
  }

  if constexpr (std::is_same_v<OutT, float>) {
    *reinterpret_cast<float4*>(out + base) = make_float4(v0, v1, v2, v3);
  } else if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
    __nv_bfloat162 b01 = __floats2bfloat162_rn(v0, v1);
    __nv_bfloat162 b23 = __floats2bfloat162_rn(v2, v3);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&b01);
    u.y = *reinterpret_cast<const uint32_t*>(&b23);
    *reinterpret_cast<uint2*>(out + base) = u;
  } else {
    __half2 h01 = __floats2half2_rn(v0, v1);
    __half2 h23 = __floats2half2_rn(v2, v3);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&h01);
    u.y = *reinterpret_cast<const uint32_t*>(&h23);
    *reinterpret_cast<uint2*>(out + base) = u;
  }
}

template <typename OutT>
__global__ void mma_splitk_reduce_scalar_kernel(
    const float* __restrict__ partials,
    const float* __restrict__ s_row,
    const float* __restrict__ s_tok,
    OutT* __restrict__ out,
    int64_t M,
    int64_t N,
    int split_k,
    float unit,
    float centre_eff) {
  int64_t total = M * N;
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  int64_t m = idx / N;
  int64_t n = idx - m * N;
  int64_t stride = total;
  float sum = 0.0f;
#pragma unroll 4
  for (int s = 0; s < split_k; ++s) {
    sum += partials[static_cast<int64_t>(s) * stride + idx];
  }
  float rs = s_row[n] * unit;
  float val = (s_tok != nullptr) ? (rs * fmaf(-centre_eff, s_tok[m], sum)) : (rs * sum);
  store_elem(out, idx, val);
}

void launch_mma_splitk_reduce(
    const torch::Tensor& partials,
    const torch::Tensor& s_row,
    const float* s_tok_ptr,
    torch::Tensor& out,
    int64_t M,
    int64_t N,
    int split_k,
    float unit,
    float centre_eff,
    c10::ScalarType out_dtype,
    cudaStream_t stream) {
  bool vec4_ok = ((N & 3) == 0) &&
                 ((reinterpret_cast<uintptr_t>(partials.data_ptr()) & 15u) == 0u) &&
                 ((reinterpret_cast<uintptr_t>(s_row.data_ptr()) & 15u) == 0u) &&
                 ((reinterpret_cast<uintptr_t>(out.data_ptr()) & ((out_dtype == torch::kFloat32) ? 15u : 7u)) == 0u);
  int threads = 256;
  if (vec4_ok) {
    int64_t total_vec = M * (N >> 2);
    unsigned int blocks = static_cast<unsigned int>((total_vec + threads - 1) / threads);
    if (out_dtype == torch::kFloat32) {
      mma_splitk_reduce_vec4_kernel<float><<<blocks, threads, 0, stream>>>(
          partials.data_ptr<float>(), s_row.data_ptr<float>(), s_tok_ptr,
          out.data_ptr<float>(), M, N, split_k, unit, centre_eff);
    } else if (out_dtype == torch::kBFloat16) {
      mma_splitk_reduce_vec4_kernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(
          partials.data_ptr<float>(), s_row.data_ptr<float>(), s_tok_ptr,
          reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), M, N, split_k, unit, centre_eff);
    } else {
      mma_splitk_reduce_vec4_kernel<__half><<<blocks, threads, 0, stream>>>(
          partials.data_ptr<float>(), s_row.data_ptr<float>(), s_tok_ptr,
          reinterpret_cast<__half*>(out.data_ptr<at::Half>()), M, N, split_k, unit, centre_eff);
    }
  } else {
    int64_t total = M * N;
    unsigned int blocks = static_cast<unsigned int>((total + threads - 1) / threads);
    if (out_dtype == torch::kFloat32) {
      mma_splitk_reduce_scalar_kernel<float><<<blocks, threads, 0, stream>>>(
          partials.data_ptr<float>(), s_row.data_ptr<float>(), s_tok_ptr,
          out.data_ptr<float>(), M, N, split_k, unit, centre_eff);
    } else if (out_dtype == torch::kBFloat16) {
      mma_splitk_reduce_scalar_kernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(
          partials.data_ptr<float>(), s_row.data_ptr<float>(), s_tok_ptr,
          reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), M, N, split_k, unit, centre_eff);
    } else {
      mma_splitk_reduce_scalar_kernel<__half><<<blocks, threads, 0, stream>>>(
          partials.data_ptr<float>(), s_row.data_ptr<float>(), s_tok_ptr,
          reinterpret_cast<__half*>(out.data_ptr<at::Half>()), M, N, split_k, unit, centre_eff);
    }
  }
}

// Portable host-metadata-only Split-K selector for INT8 Tensor Core MMA.
// Scores candidate split_k values using only host-known (M, N, K, num_kb, num_sms)
// by balancing num_kb-divisibility (straggler K-chunk waste), resident wave tail
// efficiency (`ceil(total_ctas / (num_sms * ctas_per_sm))`), SM concurrency, and
// Split-K reduction traffic (100% CUDA Graph capture safe).
int choose_mma_split_k(
    int64_t M, int64_t N, int kBM, int kBN, int num_kb, int total_k64, int num_sms) {
  int num_m_tiles = static_cast<int>((M + kBM - 1) / kBM);
  int num_n_tiles = static_cast<int>((N + kBN - 1) / kBN);
  int base_ctas = num_m_tiles * num_n_tiles;
  int ctas_per_sm = (kBM <= 32) ? 4 : 2;
  int wave_cap = std::max(1, num_sms * ctas_per_sm);
  int k_units = (num_kb > 1) ? num_kb : total_k64;

  if (base_ctas <= 0 || num_sms <= 0 || total_k64 < 8 || base_ctas >= wave_cap * 2) {
    return 1;
  }

  int max_by_k = std::min(k_units, total_k64 / 4);
  int max_by_mem = static_cast<int>(
      std::max<int64_t>(1, (32LL << 20) / std::max<int64_t>(1, M * N * 4)));
  int max_sk = std::max(1, std::min({16, max_by_k, max_by_mem}));
  if (max_sk <= 1) {
    return 1;
  }

  static constexpr double kUtilSmallM[5] = {0.0, 0.45, 0.75, 0.90, 1.00};
  static constexpr double kUtilLargeM[3] = {0.0, 0.80, 1.00};
  const double* util = (kBM <= 32) ? kUtilSmallM : kUtilLargeM;
  double k_fixed = (num_kb > 1) ? 1.5 : 3.0;
  double K_elems = static_cast<double>(total_k64) * 64.0;
  double gemm_bytes = std::max(1.0, 0.5 * K_elems * static_cast<double>(N) +
                                        static_cast<double>(M) * K_elems);

  int best_sk = 1;
  double best_cost = 1e30;
  for (int sk = 1; sk <= max_sk; ++sk) {
    int total_ctas = base_ctas * sk;
    int waves = (total_ctas + wave_cap - 1) / wave_cap;
    double wave_eff =
        static_cast<double>(total_ctas) / static_cast<double>(waves * wave_cap);
    int full_waves = total_ctas / wave_cap;
    int rem = total_ctas % wave_cap;
    int rem_c = (rem > 0) ? ((rem + num_sms - 1) / num_sms) : 0;

    int max_k = (k_units + sk - 1) / sk;
    double k_eff = static_cast<double>(k_units) / static_cast<double>(sk * max_k);
    bool non_div = (num_kb > 1) && ((num_kb % sk) != 0);
    double div_pen = non_div ? (1.06 / k_eff) : 1.0;

    double sm_peak =
        static_cast<double>(full_waves) * (static_cast<double>(ctas_per_sm) / util[ctas_per_sm]);
    if (rem_c > 0) {
      sm_peak += static_cast<double>(rem_c) / util[rem_c];
    }
    double sm_avg = static_cast<double>(total_ctas) / static_cast<double>(num_sms);
    double eff_work = (0.70 * sm_peak + 0.30 * sm_avg) * (static_cast<double>(max_k) + k_fixed);

    double red_bytes = static_cast<double>(sk) * static_cast<double>(M) *
                       static_cast<double>(N) * 8.0;
    double red_pen =
        (sk == 1)
            ? 1.0
            : (1.05 + 0.35 * (red_bytes / gemm_bytes) + 0.005 * static_cast<double>(sk));
    double tail_pen = 1.0 + 0.12 * (1.0 - wave_eff);

    double cost = eff_work * div_pen * red_pen * tail_pen;
    if (cost < best_cost) {
      best_cost = cost;
      best_sk = sk;
    }
  }
  return best_sk;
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
  int64_t W_code = w_c.size(2);
  int64_t N = num_nt * 16;
  TORCH_CHECK(num_kt * 16 == K, "packed_gemm_mma: K mismatch");

  int64_t eff_a8 = (a8_block_size <= 0) ? K : a8_block_size;
  if ((K % 32) != 0 || (eff_a8 % 32) != 0) {
    return packed_gemv(a_c, sc_c, st_c, w_c, sr_c, code_id, unit, a8_block_size, out_dtype);
  }

  auto out = torch::empty({M, N}, sr_c.options().dtype(out_dtype));
  if (M == 0 || N == 0) return out;

  c10::cuda::CUDAGuard device_guard(a_c.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  float unit_f = static_cast<float>(unit);

  bool a_aligned16 = ((reinterpret_cast<uintptr_t>(a_c.data_ptr()) & 15u) == 0u);
  bool w_aligned = ((W_code & 3) == 0)
                       ? ((reinterpret_cast<uintptr_t>(w_c.data_ptr()) & 15u) == 0u)
                       : ((reinterpret_cast<uintptr_t>(w_c.data_ptr()) & 7u) == 0u);
  bool use_bk64 = ((K % 64) == 0) && ((eff_a8 % 64) == 0) && a_aligned16 && w_aligned;

  if (!use_bk64) {
    int num_kb = static_cast<int>(K / eff_a8);
    int k32_per_kb = static_cast<int>(eff_a8 / 32);
    unsigned int total_tiles = static_cast<unsigned int>(((M + 63) / 64) * ((N + 63) / 64));
    FITQ_DISPATCH_CODE(code_id, {
      if (out_dtype == torch::kFloat32) {
        packed_gemm_mma_bk32_fallback_kernel<kCode, float><<<total_tiles, 128, 0, stream>>>(
            a_c.data_ptr<int8_t>(), sc_c.data_ptr<float>(), st_c.data_ptr<float>(),
            reinterpret_cast<const uint32_t*>(w_c.data_ptr()), sr_c.data_ptr<float>(),
            out.data_ptr<float>(), static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
            num_kb, k32_per_kb, unit_f);
      } else if (out_dtype == torch::kBFloat16) {
        packed_gemm_mma_bk32_fallback_kernel<kCode, __nv_bfloat16><<<total_tiles, 128, 0, stream>>>(
            a_c.data_ptr<int8_t>(), sc_c.data_ptr<float>(), st_c.data_ptr<float>(),
            reinterpret_cast<const uint32_t*>(w_c.data_ptr()), sr_c.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
            num_kb, k32_per_kb, unit_f);
      } else if (out_dtype == torch::kFloat16) {
        packed_gemm_mma_bk32_fallback_kernel<kCode, __half><<<total_tiles, 128, 0, stream>>>(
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

  int num_kb = static_cast<int>(K / eff_a8);
  int k64_per_kb = static_cast<int>(eff_a8 / 64);
  int total_k64 = num_kb * k64_per_kb;
  int dev_idx = a_c.device().index();
  int num_sms = fitq2_get_effective_sm_count(dev_idx);
  int out_dt = mma_dtype_to_code(out_dtype);

  int tile_mode = (M <= 16) ? 0 : ((M <= 32) ? 1 : ((M <= 64) ? 2 : 3));
  int kBM = (tile_mode == 0) ? 16 : ((tile_mode == 1) ? 32 : ((tile_mode == 2) ? 64 : 128));
  int kBN = 64;
  int split_k = choose_mma_split_k(M, N, kBM, kBN, num_kb, total_k64, num_sms);

  torch::Tensor partials;
  float* partials_ptr = nullptr;
  if (split_k > 1) {
    partials = torch::empty({split_k, M, N}, sr_c.options().dtype(torch::kFloat32));
    partials_ptr = partials.data_ptr<float>();
  }

  int64_t num_m_tiles = (M + kBM - 1) / kBM;
  int64_t num_n_tiles = (N + kBN - 1) / kBN;
  dim3 grid(static_cast<unsigned int>(num_m_tiles * num_n_tiles), static_cast<unsigned int>(split_k));
  float centre_eff = 0.0f;

  auto launch_tile = [&](auto bm_tag, auto bn_tag) {
    constexpr int kBMStatic = decltype(bm_tag)::value;
    constexpr int kBNStatic = decltype(bn_tag)::value;
    constexpr int kThreads = MmaTileConfigV3<kBMStatic, kBNStatic>::kThreads;
    FITQ_DISPATCH_CODE(code_id, {
      centre_eff = FitqCodeTraits<kCode>::kCentreEff;
      constexpr size_t smem_bytes = sizeof(FitqMmaSmemV3<kCode, kBMStatic, kBNStatic>);
      ensure_optin_smem<packed_gemm_mma_v3_kernel<kCode, kBMStatic, kBNStatic>>(dev_idx, smem_bytes);
      packed_gemm_mma_v3_kernel<kCode, kBMStatic, kBNStatic><<<grid, kThreads, smem_bytes, stream>>>(
          a_c.data_ptr<int8_t>(), sc_c.data_ptr<float>(), st_c.data_ptr<float>(),
          reinterpret_cast<const uint32_t*>(w_c.data_ptr()), sr_c.data_ptr<float>(),
          out.data_ptr(), partials_ptr, out_dt,
          static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
          num_kb, k64_per_kb, split_k, unit_f);
    });
  };

  if (tile_mode == 0) launch_tile(std::integral_constant<int, 16>{}, std::integral_constant<int, 64>{});
  else if (tile_mode == 1) launch_tile(std::integral_constant<int, 32>{}, std::integral_constant<int, 64>{});
  else if (tile_mode == 2) launch_tile(std::integral_constant<int, 64>{}, std::integral_constant<int, 64>{});
  else launch_tile(std::integral_constant<int, 128>{}, std::integral_constant<int, 64>{});

  if (split_k > 1) {
    launch_mma_splitk_reduce(
        partials, sr_c, st_c.data_ptr<float>(), out,
        M, N, split_k, unit_f, centre_eff, out_dtype, stream);
  }
  return out;
}

std::optional<torch::Tensor> plain8_a8_mma_try(
    const torch::Tensor& a_i8,
    const torch::Tensor& scale,
    const torch::Tensor& q_u8,
    const torch::Tensor& s_row,
    int64_t eff_a8,
    c10::ScalarType out_dtype) {
  int64_t M = a_i8.size(0);
  int64_t K = a_i8.size(1);
  int64_t N = q_u8.size(0);
  if ((K % 64) != 0 || (eff_a8 % 64) != 0) return std::nullopt;
  if (((reinterpret_cast<uintptr_t>(a_i8.data_ptr()) & 15u) != 0u) ||
      ((reinterpret_cast<uintptr_t>(q_u8.data_ptr()) & 15u) != 0u)) {
    return std::nullopt;
  }

  c10::cuda::CUDAGuard device_guard(a_i8.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  int num_kb = static_cast<int>(K / eff_a8);
  int k64_per_kb = static_cast<int>(eff_a8 / 64);
  int total_k64 = num_kb * k64_per_kb;
  int dev_idx = a_i8.device().index();
  int num_sms = fitq2_get_effective_sm_count(dev_idx);
  int out_dt = mma_dtype_to_code(out_dtype);

  int tile_mode = (M <= 16) ? 0 : ((M <= 32) ? 1 : ((M <= 64) ? 2 : 3));
  int kBM = (tile_mode == 0) ? 16 : ((tile_mode == 1) ? 32 : ((tile_mode == 2) ? 64 : 128));
  int kBN = 64;
  int split_k = choose_mma_split_k(M, N, kBM, kBN, num_kb, total_k64, num_sms);

  auto out = torch::empty({M, N}, s_row.options().dtype(out_dtype));
  torch::Tensor partials;
  float* partials_ptr = nullptr;
  if (split_k > 1) {
    partials = torch::empty({split_k, M, N}, s_row.options().dtype(torch::kFloat32));
    partials_ptr = partials.data_ptr<float>();
  }

  int64_t num_m_tiles = (M + kBM - 1) / kBM;
  int64_t num_n_tiles = (N + kBN - 1) / kBN;
  dim3 grid(static_cast<unsigned int>(num_m_tiles * num_n_tiles), static_cast<unsigned int>(split_k));

  auto launch_tile = [&](auto bm_tag, auto bn_tag) {
    constexpr int kBMStatic = decltype(bm_tag)::value;
    constexpr int kBNStatic = decltype(bn_tag)::value;
    constexpr int kThreads = MmaTileConfigV3<kBMStatic, kBNStatic>::kThreads;
    constexpr size_t smem_bytes = sizeof(Plain8MmaSmemV3<kBMStatic, kBNStatic>);
    ensure_optin_smem<plain8_a8_mma_v3_kernel<kBMStatic, kBNStatic>>(dev_idx, smem_bytes);
    plain8_a8_mma_v3_kernel<kBMStatic, kBNStatic><<<grid, kThreads, smem_bytes, stream>>>(
        a_i8.data_ptr<int8_t>(), scale.data_ptr<float>(), q_u8.data_ptr<uint8_t>(),
        s_row.data_ptr<float>(), out.data_ptr(), partials_ptr, out_dt,
        static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
        num_kb, k64_per_kb, split_k);
  };

  if (tile_mode == 0) launch_tile(std::integral_constant<int, 16>{}, std::integral_constant<int, 64>{});
  else if (tile_mode == 1) launch_tile(std::integral_constant<int, 32>{}, std::integral_constant<int, 64>{});
  else if (tile_mode == 2) launch_tile(std::integral_constant<int, 64>{}, std::integral_constant<int, 64>{});
  else launch_tile(std::integral_constant<int, 128>{}, std::integral_constant<int, 64>{});

  if (split_k > 1) {
    launch_mma_splitk_reduce(
        partials, s_row, nullptr, out,
        M, N, split_k, 1.0f, 0.0f, out_dtype, stream);
  }
  return out;
}

}  // namespace vllm_fitq
