// SPDX-License-Identifier: Apache-2.0
// Independent FITQ 2.0 Grouped MoE Kernels (uniform, mixed-code, unrotated A16, plain8 A8/A16).
// Consumes vLLM moe_align_block_size tensors with native padded-slot skip,
// zero host sync, and 100% CUDA Graph compatibility.
//
// P1 optimizations:
// - Zero-spill compile-time MaxSlots {1,2,4,8,16} unrolling + warp-ballot slot compaction.
// - CTA-internal Split-K (kNtsPerCta=2, kSplits=8, 256 threads) + warp-local 2-stage cp.async
//   (16B .cg / 8B .ca for W%4==2 & M2 offsets) + __shfl_sync decode (`decode_tile_row_shfl`).
// - 3D grid (num_n_ctas, min(blocks, 65535), ceil(blocks/65535)) eliminating int64 div.
// - Upgraded MoE Prefill MMA: BM=64, BN=128, BK=64, 8 warps, 2-stage cp.async, conflict-free
//   16B XOR swizzle (`c ^ ((r >> 1) & 3)`), ldmatrix.x4, and vectorized 2-elem epilogue stores.
#include "fitq2_decode.cuh"
#include "fitq2_device_tuning.cuh"
#include "fitq2_ops.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>

namespace vllm_fitq {
namespace {

__device__ __forceinline__ float load_moe_f32(const float* p, int64_t i) { return p[i]; }
__device__ __forceinline__ float load_moe_f32(const __half* p, int64_t i) { return __half2float(p[i]); }
__device__ __forceinline__ float load_moe_f32(const __nv_bfloat16* p, int64_t i) { return __bfloat162float(p[i]); }

__device__ __forceinline__ void store_moe(float* p, int64_t i, float v) { p[i] = v; }
__device__ __forceinline__ void store_moe(__half* p, int64_t i, float v) { p[i] = __float2half_rn(v); }
__device__ __forceinline__ void store_moe(__nv_bfloat16* p, int64_t i, float v) { p[i] = __float2bfloat16_rn(v); }

__device__ __forceinline__ void load_moe_f32x4(
    const float* __restrict__ p, float& v0, float& v1, float& v2, float& v3, bool aligned) {
  if (aligned) {
    float4 f = *reinterpret_cast<const float4*>(p);
    v0 = f.x; v1 = f.y; v2 = f.z; v3 = f.w;
  } else {
    v0 = p[0]; v1 = p[1]; v2 = p[2]; v3 = p[3];
  }
}

__device__ __forceinline__ void load_moe_f32x4(
    const __nv_bfloat16* __restrict__ p, float& v0, float& v1, float& v2, float& v3, bool aligned) {
  if (aligned) {
    uint2 u = *reinterpret_cast<const uint2*>(p);
    float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    v0 = f01.x; v1 = f01.y; v2 = f23.x; v3 = f23.y;
  } else {
    v0 = __bfloat162float(p[0]); v1 = __bfloat162float(p[1]);
    v2 = __bfloat162float(p[2]); v3 = __bfloat162float(p[3]);
  }
}

__device__ __forceinline__ void load_moe_f32x4(
    const __half* __restrict__ p, float& v0, float& v1, float& v2, float& v3, bool aligned) {
  if (aligned) {
    uint2 u = *reinterpret_cast<const uint2*>(p);
    float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    v0 = f01.x; v1 = f01.y; v2 = f23.x; v3 = f23.y;
  } else {
    v0 = __half2float(p[0]); v1 = __half2float(p[1]);
    v2 = __half2float(p[2]); v3 = __half2float(p[3]);
  }
}

__device__ __forceinline__ void load_moe_f32x4_dyn(
    const void* __restrict__ base, int dtype_code, int64_t off,
    float& v0, float& v1, float& v2, float& v3, bool aligned) {
  if (dtype_code == 1) {
    load_moe_f32x4(reinterpret_cast<const __nv_bfloat16*>(base) + off, v0, v1, v2, v3, aligned);
  } else if (dtype_code == 2) {
    load_moe_f32x4(reinterpret_cast<const __half*>(base) + off, v0, v1, v2, v3, aligned);
  } else {
    load_moe_f32x4(reinterpret_cast<const float*>(base) + off, v0, v1, v2, v3, aligned);
  }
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

__device__ __forceinline__ void store_moe_pair_dyn(
    void* p, int dtype_code, int64_t idx_even, float v0, float v1) {
  if (dtype_code == 1) {
    *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(p) + idx_even) =
        __floats2bfloat162_rn(v0, v1);
  } else if (dtype_code == 2) {
    *reinterpret_cast<__half2*>(reinterpret_cast<__half*>(p) + idx_even) =
        __floats2half2_rn(v0, v1);
  } else {
    *reinterpret_cast<float2*>(reinterpret_cast<float*>(p) + idx_even) =
        make_float2(v0, v1);
  }
}

int moe_dtype_to_code(c10::ScalarType dt) {
  if (dt == torch::kFloat32) return 0;
  if (dt == torch::kBFloat16) return 1;
  if (dt == torch::kFloat16) return 2;
  TORCH_CHECK(false, "Unsupported MoE float dtype: ", dt);
}

struct MoeAuxStreamState {
  cudaStream_t stream = nullptr;
  cudaEvent_t ev_fork = nullptr;
  cudaEvent_t ev_join = nullptr;
};

MoeAuxStreamState& get_moe_aux_stream(int device_idx, cudaStream_t cur_stream) {
  (void)cur_stream;
  static MoeAuxStreamState states[64];
  TORCH_CHECK(device_idx >= 0 && device_idx < 64, "Invalid CUDA device index: ", device_idx);
  auto& st = states[device_idx];
  if (st.stream == nullptr) {
    // Relax capture mode during one-time non-blocking stream/event creation so aux_stream
    // can never silently degrade to nullptr if eager warmup ran only at block_size == 64.
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    cudaError_t ex_err = cudaThreadExchangeStreamCaptureMode(&mode);
    cudaError_t e1 = cudaStreamCreateWithFlags(&st.stream, cudaStreamNonBlocking);
    cudaError_t e2 = (e1 == cudaSuccess)
                         ? cudaEventCreateWithFlags(&st.ev_fork, cudaEventDisableTiming)
                         : e1;
    cudaError_t e3 = (e2 == cudaSuccess)
                         ? cudaEventCreateWithFlags(&st.ev_join, cudaEventDisableTiming)
                         : e2;
    if (ex_err == cudaSuccess) {
      cudaThreadExchangeStreamCaptureMode(&mode);
    }
    TORCH_CHECK(e1 == cudaSuccess && e2 == cudaSuccess && e3 == cudaSuccess,
                "moe: aux stream/event creation failed");
  }
  return st;
}

dim3 make_moe_grid3d(int num_n_ctas, int64_t num_blocks_max) {
  unsigned int gy = static_cast<unsigned int>(std::min<int64_t>(num_blocks_max, 65535));
  unsigned int gz = static_cast<unsigned int>((num_blocks_max + 65534) / 65535);
  return dim3(static_cast<unsigned int>(num_n_ctas), gy, gz);
}

// ---- Ampere+ PTX helpers (guarded for sm_80+) ----
__device__ __forceinline__ int moe_swz16(int r, int c) {
  return c ^ ((r >> 1) & 3);
}

__device__ __forceinline__ int moe_swz8(int r, int c) {
  return c ^ (r & 7);
}

__device__ __forceinline__ int moe_swz2(int r, int c) {
  return c ^ ((r >> 2) & 1);
}

__device__ __forceinline__ void moe_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void moe_cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

__device__ __forceinline__ void moe_ldmatrix_x4_addr(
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

__device__ __forceinline__ void moe_mma_m16n8k32_s8_zero(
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

// Warp-0 16-lane ballot compaction for 16-slot sub-chunks in MoE decode kernels.
__device__ __forceinline__ void compact_moe_slots_16(
    int tid,
    int m_base,
    int sub_m,
    int block_size,
    int num_valid_slots,
    int a_row_div,
    const int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ s_slots,
    int32_t* __restrict__ s_arows,
    int& s_valid_cnt) {
  if (tid < 16) {
    int idx = sub_m + tid;
    int32_t slot = (idx < block_size) ? sorted_token_ids[m_base + idx] : -1;
    bool ok = (slot >= 0 && slot < num_valid_slots);
    unsigned mask = __ballot_sync(0x0000FFFFu, ok);
    if (ok) {
      int pos = __popc(mask & ((1u << tid) - 1u));
      s_slots[pos] = slot;
      s_arows[pos] = (a_row_div > 1) ? (slot / a_row_div) : slot;
    }
    if (tid == 0) {
      s_valid_cnt = __popc(mask);
    }
    int valid_cnt = __popc(mask);
    int first_arow = (valid_cnt > 0) ? __shfl_sync(0x0000FFFFu, (ok && (__popc(mask & ((1u << tid) - 1u)) == 0)) ? ((a_row_div > 1) ? (slot / a_row_div) : slot) : 0, __ffs(mask) - 1, 16) : 0;
    if (tid >= valid_cnt) {
      s_arows[tid] = first_arow;
    }
  }
}

// Warp-0 4-lane ballot compaction for decode blocks with block_size <= 4.
__device__ __forceinline__ void compact_moe_slots_4(
    int tid,
    int m_base,
    int block_size,
    int num_valid_slots,
    int a_row_div,
    const int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ s_slots,
    int32_t* __restrict__ s_arows,
    int& s_valid_cnt) {
  if (tid < 4) {
    int32_t slot = (tid < block_size) ? sorted_token_ids[m_base + tid] : -1;
    bool ok = (slot >= 0 && slot < num_valid_slots);
    unsigned mask = __ballot_sync(0x0000000Fu, ok);
    int valid_cnt = __popc(mask);
    int32_t arow = ok ? ((a_row_div > 1) ? (slot / a_row_div) : slot) : 0;
    if (ok) {
      int pos = __popc(mask & ((1u << tid) - 1u));
      s_slots[pos] = slot;
      s_arows[pos] = arow;
    }
    if (tid == 0) {
      s_valid_cnt = valid_cnt;
    }
    int first_arow = (valid_cnt > 0)
        ? __shfl_sync(0x0000000Fu, arow, __ffs(mask) - 1, 4)
        : 0;
    if (tid >= valid_cnt) {
      s_arows[tid] = first_arow;
    }
  }
}

// Warp-0 16-lane ballot compaction for sparse blocks (1 <= valid_cnt <= 2) in block_size=16 hybrid dispatch.
__device__ __forceinline__ void compact_moe_slots_16_le2(
    int tid,
    int m_base,
    int num_valid_slots,
    int a_row_div,
    const int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ s_slots,
    int32_t* __restrict__ s_arows,
    int& s_valid_cnt) {
  if (tid < 16) {
    int32_t slot = sorted_token_ids[m_base + tid];
    bool ok = (slot >= 0 && slot < num_valid_slots);
    unsigned mask = __ballot_sync(0x0000FFFFu, ok);
    int valid_cnt = __popc(mask);
    if (tid == 0) {
      s_valid_cnt = valid_cnt;
    }
    if (valid_cnt >= 1 && valid_cnt <= 2 && ok) {
      int pos = __popc(mask & ((1u << tid) - 1u));
      s_slots[pos] = slot;
      s_arows[pos] = (a_row_div > 1) ? (slot / a_row_div) : slot;
    }
  }
}

// ============================================================================
// 1. MoE Decode Packed A8 Kernel V4:
//    Zero-SMEM Direct-LDG + 2-Stage Register Prefetch + hoisted a_row_ptr for
//    all MaxSlots in {1,2,4} + overlapped/pipelined a_u4 loads + unified
//    fallback + kBlock4 fast-path + kSingleNt even/odd half-warp K-split +
//    adaptive kSplits in {1, 2, 4} + tight L1-I-cache-resident mixed bands.
// ============================================================================
template <int CodeId, int kSplits, int MaxSlots, bool ExactSlots, bool kSingleNt, bool kIsMixed, bool kFastB128, int kRedSlots = 4>
__device__ __forceinline__ void moe_packed_gemv_chunk(
    const uint4* __restrict__ a_u4,
    const float* __restrict__ scale,
    const float* __restrict__ s_tok,
    const uint32_t* __restrict__ nt_base_ptr,
    const float* __restrict__ topk_weights,
    void* __restrict__ out_ptr,
    int out_dtype_code,
    const int32_t* __restrict__ s_slots,
    const int32_t* __restrict__ s_arows,
    float* __restrict__ smem_red,
    int slot_off,
    int chunk_cnt,
    int N,
    int num_kb,
    int kt_per_kb,
    int k_u4_stride,
    int64_t kt_stride,
    int warp_id,
    int split_id,
    int lane,
    int half_id,
    int r,
    bool warp_has_nt,
    bool active_lane,
    int n_row,
    float rs) {
  using T = FitqCodeTraits<CodeId>;

  float acc_f[MaxSlots];
#pragma unroll
  for (int i = 0; i < MaxSlots; ++i) acc_f[i] = 0.0f;

  if (warp_has_nt) {
    // Hoist 64-bit activation row pointers for ALL MaxSlots in {1, 2, 4}
    // (zero inner-loop LDS and zero inner-loop IMAD64).
    const uint4* a_row_ptr[MaxSlots];
    int32_t arows_lo[MaxSlots <= 2 ? MaxSlots : 1];
#pragma unroll
    for (int i = 0; i < MaxSlots; ++i) {
      int32_t ar = (ExactSlots || i < chunk_cnt) ? s_arows[slot_off + i] : s_arows[slot_off];
      a_row_ptr[i] = a_u4 + static_cast<int64_t>(ar) * k_u4_stride;
      if constexpr (MaxSlots <= 2) {
        arows_lo[i] = ar;
      }
    }
    auto get_arow = [&](int i) -> int32_t {
      if constexpr (MaxSlots <= 2) {
        return arows_lo[i];
      } else {
        // s_arows[slot_off + i] is pre-clamped to valid first_arow by compact_moe_slots_{4,16}.
        return s_arows[slot_off + i];
      }
    };

    // Fast path: standard Block-128 (kt_per_kb == 8) with whole-kb splits -> continuous register prefetch.
    // When kFastB128 is true (guaranteed by host launch), compile away the fallback loop (~45% smaller I-cache).
    bool whole_kb = (kSplits == 1) || (num_kb >= kSplits);
    if (kFastB128 || (whole_kb && kt_per_kb == 8)) {
      int kb_start = (kSplits == 1) ? 0 : ((split_id * num_kb) / kSplits);
      int kb_end = (kSplits == 1) ? num_kb : (((split_id + 1) * num_kb) / kSplits);
      if (kb_start < kb_end) {
        constexpr int kSubCount = kSingleNt ? 4 : 8;
        int64_t step_stride = kSingleNt ? (kt_stride << 1) : kt_stride;
        int kt_init = (kb_start << 3) + (kSingleNt ? half_id : 0);
        const uint32_t* src_ptr = nt_base_ptr + static_cast<int64_t>(kt_init) * kt_stride;
        FitqRawTile<CodeId> raw_cur = load_raw_tile_ldg<CodeId, true>(src_ptr, r);
        src_ptr += step_stride;

        for (int kb = kb_start; kb < kb_end; ++kb) {
          int32_t blk_acc[MaxSlots];
#pragma unroll
          for (int i = 0; i < MaxSlots; ++i) blk_acc[i] = 0;
          int kt_kb = (kb << 3) + (kSingleNt ? half_id : 0);

          if constexpr (MaxSlots == 1) {
            auto step_m1 = [&](int sub) {
              FitqRawTile<CodeId> raw_nxt{};
              if (sub < (kSubCount - 1) || kb + 1 < kb_end) {
                raw_nxt = load_raw_tile_ldg<CodeId, true>(src_ptr, r);
                src_ptr += step_stride;
              }
              int kt_cur = kSingleNt ? (kt_kb + (sub << 1)) : (kt_kb + sub);
              uint4 a0 = __ldg(a_row_ptr[0] + kt_cur);
              uint32_t q4[4];
              decode_raw_tile_shfl<CodeId, true, 0xFFFFFFFFu>(raw_cur, r, q4);
              int32_t d = blk_acc[0];
              d = __dp4a(static_cast<int>(q4[0]), static_cast<int>(a0.x), d);
              d = __dp4a(static_cast<int>(q4[1]), static_cast<int>(a0.y), d);
              d = __dp4a(static_cast<int>(q4[2]), static_cast<int>(a0.z), d);
              d = __dp4a(static_cast<int>(q4[3]), static_cast<int>(a0.w), d);
              blk_acc[0] = d;
              raw_cur = raw_nxt;
            };
            if constexpr (kIsMixed && kRedSlots > 2) {
#pragma unroll 2
              for (int sub = 0; sub < kSubCount; ++sub) step_m1(sub);
            } else {
#pragma unroll 4
              for (int sub = 0; sub < kSubCount; ++sub) step_m1(sub);
            }
          } else if constexpr (MaxSlots == 2) {
#pragma unroll 2
            for (int sub = 0; sub < kSubCount; ++sub) {
              FitqRawTile<CodeId> raw_nxt{};
              if (sub < (kSubCount - 1) || kb + 1 < kb_end) {
                raw_nxt = load_raw_tile_ldg<CodeId, true>(src_ptr, r);
                src_ptr += step_stride;
              }
              int kt_cur = kSingleNt ? (kt_kb + (sub << 1)) : (kt_kb + sub);
              // Overlap both activation loads with trellis decode.
              uint4 a0 = __ldg(a_row_ptr[0] + kt_cur);
              uint4 a1 = __ldg(a_row_ptr[1] + kt_cur);
              uint32_t q4[4];
              decode_raw_tile_shfl<CodeId, true, 0xFFFFFFFFu>(raw_cur, r, q4);
              int32_t d0 = blk_acc[0];
              d0 = __dp4a(static_cast<int>(q4[0]), static_cast<int>(a0.x), d0);
              d0 = __dp4a(static_cast<int>(q4[1]), static_cast<int>(a0.y), d0);
              d0 = __dp4a(static_cast<int>(q4[2]), static_cast<int>(a0.z), d0);
              d0 = __dp4a(static_cast<int>(q4[3]), static_cast<int>(a0.w), d0);
              blk_acc[0] = d0;
              int32_t d1 = blk_acc[1];
              d1 = __dp4a(static_cast<int>(q4[0]), static_cast<int>(a1.x), d1);
              d1 = __dp4a(static_cast<int>(q4[1]), static_cast<int>(a1.y), d1);
              d1 = __dp4a(static_cast<int>(q4[2]), static_cast<int>(a1.z), d1);
              d1 = __dp4a(static_cast<int>(q4[3]), static_cast<int>(a1.w), d1);
              blk_acc[1] = d1;
              raw_cur = raw_nxt;
            }
          } else {
            // Software-pipelined MaxSlots==4: overlap a0,a1 with decode, a2 with dp4a(0),
            // and a3 with dp4a(1) (peak 3 live uint4s -> 0 spills across sm_80..sm_120).
#pragma unroll 1
            for (int sub = 0; sub < kSubCount; ++sub) {
              FitqRawTile<CodeId> raw_nxt{};
              if (sub < (kSubCount - 1) || kb + 1 < kb_end) {
                raw_nxt = load_raw_tile_ldg<CodeId, true>(src_ptr, r);
                src_ptr += step_stride;
              }
              int kt_cur = kSingleNt ? (kt_kb + (sub << 1)) : (kt_kb + sub);
              uint4 a0 = __ldg(a_row_ptr[0] + kt_cur);
              uint4 a1 = __ldg(a_row_ptr[1] + kt_cur);
              uint32_t q4[4];
              decode_raw_tile_shfl<CodeId, true, 0xFFFFFFFFu>(raw_cur, r, q4);
              uint4 a2 = __ldg(a_row_ptr[2] + kt_cur);
              int32_t d0 = blk_acc[0];
              d0 = __dp4a(static_cast<int>(q4[0]), static_cast<int>(a0.x), d0);
              d0 = __dp4a(static_cast<int>(q4[1]), static_cast<int>(a0.y), d0);
              d0 = __dp4a(static_cast<int>(q4[2]), static_cast<int>(a0.z), d0);
              d0 = __dp4a(static_cast<int>(q4[3]), static_cast<int>(a0.w), d0);
              blk_acc[0] = d0;
              uint4 a3 = __ldg(a_row_ptr[3] + kt_cur);
              int32_t d1 = blk_acc[1];
              d1 = __dp4a(static_cast<int>(q4[0]), static_cast<int>(a1.x), d1);
              d1 = __dp4a(static_cast<int>(q4[1]), static_cast<int>(a1.y), d1);
              d1 = __dp4a(static_cast<int>(q4[2]), static_cast<int>(a1.z), d1);
              d1 = __dp4a(static_cast<int>(q4[3]), static_cast<int>(a1.w), d1);
              blk_acc[1] = d1;
              int32_t d2 = blk_acc[2];
              d2 = __dp4a(static_cast<int>(q4[0]), static_cast<int>(a2.x), d2);
              d2 = __dp4a(static_cast<int>(q4[1]), static_cast<int>(a2.y), d2);
              d2 = __dp4a(static_cast<int>(q4[2]), static_cast<int>(a2.z), d2);
              d2 = __dp4a(static_cast<int>(q4[3]), static_cast<int>(a2.w), d2);
              blk_acc[2] = d2;
              int32_t d3 = blk_acc[3];
              d3 = __dp4a(static_cast<int>(q4[0]), static_cast<int>(a3.x), d3);
              d3 = __dp4a(static_cast<int>(q4[1]), static_cast<int>(a3.y), d3);
              d3 = __dp4a(static_cast<int>(q4[2]), static_cast<int>(a3.z), d3);
              d3 = __dp4a(static_cast<int>(q4[3]), static_cast<int>(a3.w), d3);
              blk_acc[3] = d3;
              raw_cur = raw_nxt;
            }
          }

          if constexpr (kSingleNt) {
#pragma unroll
            for (int i = 0; i < MaxSlots; ++i) {
              int32_t d_sum = blk_acc[i] + __shfl_xor_sync(0xFFFFFFFFu, blk_acc[i], 16);
              if (half_id == 0) {
                float sc = __ldg(scale + static_cast<int64_t>(get_arow(i)) * num_kb + kb);
                acc_f[i] = fmaf(static_cast<float>(d_sum), sc, acc_f[i]);
              }
            }
          } else {
#pragma unroll
            for (int i = 0; i < MaxSlots; ++i) {
              float sc = __ldg(scale + static_cast<int64_t>(get_arow(i)) * num_kb + kb);
              acc_f[i] = fmaf(static_cast<float>(blk_acc[i]), sc, acc_f[i]);
            }
          }
        }
      }
    } else if constexpr (!kFastB128) {
      // Unified single-instance fallback for non-block128 or sub-kb split-K (0 code duplication).
      int num_kt = num_kb * kt_per_kb;
      int kt_start, kt_end;
      if constexpr (kSplits == 1) {
        kt_start = 0;
        kt_end = num_kt;
      } else if (whole_kb) {
        kt_start = ((split_id * num_kb) / kSplits) * kt_per_kb;
        kt_end = (((split_id + 1) * num_kb) / kSplits) * kt_per_kb;
      } else {
        kt_start = (split_id * num_kt) / kSplits;
        kt_end = ((split_id + 1) * num_kt) / kSplits;
      }

      if (kt_start < kt_end) {
        int32_t blk_acc[MaxSlots];
#pragma unroll
        for (int i = 0; i < MaxSlots; ++i) blk_acc[i] = 0;
        constexpr int kStepKt = kSingleNt ? 2 : 1;
        int first_kt = kSingleNt ? (kt_start + half_id) : kt_start;
        int cur_kb = (first_kt < kt_end) ? (first_kt / kt_per_kb) : -1;

        for (int kt0 = kt_start; kt0 < kt_end; kt0 += kStepKt) {
          int kt = kSingleNt ? (kt0 + half_id) : kt0;
          bool in_rng = (!kSingleNt) || (kt < kt_end);
          int kt_safe = in_rng ? kt : (kt_end - 1);
          FitqRawTile<CodeId> raw =
              load_raw_tile_ldg<CodeId, true>(nt_base_ptr + static_cast<int64_t>(kt_safe) * kt_stride, r);
          uint32_t q4[4];
          decode_raw_tile_shfl<CodeId, true, 0xFFFFFFFFu>(raw, r, q4);
          if (in_rng) {
            int kb_here = kt / kt_per_kb;
            if (kb_here != cur_kb) {
#pragma unroll
              for (int i = 0; i < MaxSlots; ++i) {
                float sc = __ldg(scale + static_cast<int64_t>(get_arow(i)) * num_kb + cur_kb);
                acc_f[i] = fmaf(static_cast<float>(blk_acc[i]), sc, acc_f[i]);
                blk_acc[i] = 0;
              }
              cur_kb = kb_here;
            }
#pragma unroll
            for (int i = 0; i < MaxSlots; ++i) {
              uint4 a4 = __ldg(a_row_ptr[i] + kt);
              int32_t d = blk_acc[i];
              d = __dp4a(static_cast<int>(q4[0]), static_cast<int>(a4.x), d);
              d = __dp4a(static_cast<int>(q4[1]), static_cast<int>(a4.y), d);
              d = __dp4a(static_cast<int>(q4[2]), static_cast<int>(a4.z), d);
              d = __dp4a(static_cast<int>(q4[3]), static_cast<int>(a4.w), d);
              blk_acc[i] = d;
            }
          }
        }
        if (cur_kb >= 0) {
#pragma unroll
          for (int i = 0; i < MaxSlots; ++i) {
            float sc = __ldg(scale + static_cast<int64_t>(get_arow(i)) * num_kb + cur_kb);
            acc_f[i] = fmaf(static_cast<float>(blk_acc[i]), sc, acc_f[i]);
          }
        }
        if constexpr (kSingleNt) {
#pragma unroll
          for (int i = 0; i < MaxSlots; ++i) {
            acc_f[i] += __shfl_xor_sync(0xFFFFFFFFu, acc_f[i], 16);
          }
        }
      }
    }
  }

  if constexpr (kSplits == 1) {
    if (active_lane) {
#pragma unroll
      for (int i = 0; i < MaxSlots; ++i) {
        if (ExactSlots || i < chunk_cnt) {
          int32_t slot = s_slots[slot_off + i];
          int32_t arow = s_arows[slot_off + i];
          float val = rs * fmaf(-T::kCentreEff, s_tok[arow], acc_f[i]);
          if (topk_weights != nullptr) val *= topk_weights[slot];
          store_moe_dyn(out_ptr, out_dtype_code, static_cast<int64_t>(slot) * N + n_row, val);
        }
      }
    }
  } else {
    constexpr int kRedStride = kSingleNt ? 16 : 32;
    int red_col = kSingleNt ? r : lane;
    if (!kSingleNt || half_id == 0) {
#pragma unroll
      for (int i = 0; i < MaxSlots; ++i) {
        smem_red[(warp_id * kRedSlots + i) * kRedStride + red_col] = acc_f[i];
      }
    }
    __syncthreads();
    if (split_id == 0 && active_lane) {
#pragma unroll
      for (int i = 0; i < MaxSlots; ++i) {
        if (ExactSlots || i < chunk_cnt) {
          float sum;
          if constexpr (kSplits == 2) {
            int base_w = warp_id;  // split_id == 0 -> warp 0 (group 0) or warp 2 (group 1)
            sum = smem_red[(base_w * kRedSlots + i) * kRedStride + red_col]
                + smem_red[((base_w + 1) * kRedSlots + i) * kRedStride + red_col];
          } else {
            sum = smem_red[(0 * kRedSlots + i) * kRedStride + red_col]
                + smem_red[(1 * kRedSlots + i) * kRedStride + red_col]
                + smem_red[(2 * kRedSlots + i) * kRedStride + red_col]
                + smem_red[(3 * kRedSlots + i) * kRedStride + red_col];
          }
          int32_t slot = s_slots[slot_off + i];
          int32_t arow = s_arows[slot_off + i];
          float val = rs * fmaf(-T::kCentreEff, s_tok[arow], sum);
          if (topk_weights != nullptr) val *= topk_weights[slot];
          store_moe_dyn(out_ptr, out_dtype_code, static_cast<int64_t>(slot) * N + n_row, val);
        }
      }
    }
  }
}

template <int CodeId, int kSplits, bool kSingleNt, bool kIsMixed, bool kFastB128>
__device__ __forceinline__ void moe_packed_gemv_dispatch_slots(
    const uint4* __restrict__ a_u4,
    const float* __restrict__ scale,
    const float* __restrict__ s_tok,
    const uint32_t* __restrict__ exp_streams,
    const float* __restrict__ topk_weights,
    void* __restrict__ out_ptr,
    int out_dtype_code,
    const int32_t* __restrict__ s_slots,
    const int32_t* __restrict__ s_arows,
    float* __restrict__ smem_red,
    int slot_off,
    int chunk_cnt,
    int N,
    int num_kb,
    int kt_per_kb,
    int k_u4_stride,
    int num_nt,
    int nt_clamped,
    int warp_id,
    int split_id,
    int lane,
    int half_id,
    int r,
    bool warp_has_nt,
    bool active_lane,
    int n_row,
    float rs) {
  using T = FitqCodeTraits<CodeId>;
  int64_t kt_stride = static_cast<int64_t>(num_nt) * T::kW;
  const uint32_t* nt_base_ptr = exp_streams + static_cast<int64_t>(nt_clamped) * T::kW;
  if (chunk_cnt == 1) {
    moe_packed_gemv_chunk<CodeId, kSplits, 1, true, kSingleNt, kIsMixed, kFastB128>(
        a_u4, scale, s_tok, nt_base_ptr, topk_weights, out_ptr, out_dtype_code,
        s_slots, s_arows, smem_red, slot_off, chunk_cnt, N, num_kb, kt_per_kb,
        k_u4_stride, kt_stride, warp_id, split_id, lane, half_id, r,
        warp_has_nt, active_lane, n_row, rs);
  } else if (chunk_cnt == 2) {
    moe_packed_gemv_chunk<CodeId, kSplits, 2, true, kSingleNt, kIsMixed, kFastB128>(
        a_u4, scale, s_tok, nt_base_ptr, topk_weights, out_ptr, out_dtype_code,
        s_slots, s_arows, smem_red, slot_off, chunk_cnt, N, num_kb, kt_per_kb,
        k_u4_stride, kt_stride, warp_id, split_id, lane, half_id, r,
        warp_has_nt, active_lane, n_row, rs);
  } else {
    moe_packed_gemv_chunk<CodeId, kSplits, 4, false, kSingleNt, kIsMixed, kFastB128>(
        a_u4, scale, s_tok, nt_base_ptr, topk_weights, out_ptr, out_dtype_code,
        s_slots, s_arows, smem_red, slot_off, chunk_cnt, N, num_kb, kt_per_kb,
        k_u4_stride, kt_stride, warp_id, split_id, lane, half_id, r,
        warp_has_nt, active_lane, n_row, rs);
  }
}

template <int CodeId, int kSplits, bool kSingleNt, bool kIsMixed>
__device__ __forceinline__ void moe_packed_gemv_dispatch_sparse2(
    const uint4* __restrict__ a_u4,
    const float* __restrict__ scale,
    const float* __restrict__ s_tok,
    const uint32_t* __restrict__ exp_streams,
    const float* __restrict__ topk_weights,
    void* __restrict__ out_ptr,
    int out_dtype_code,
    const int32_t* __restrict__ s_slots,
    const int32_t* __restrict__ s_arows,
    float* __restrict__ smem_red,
    int valid_cnt,
    int N,
    int num_kb,
    int k_u4_stride,
    int num_nt,
    int nt_clamped,
    int warp_id,
    int split_id,
    int lane,
    int half_id,
    int r,
    bool warp_has_nt,
    bool active_lane,
    int n_row,
    float rs) {
  using T = FitqCodeTraits<CodeId>;
  int64_t kt_stride = static_cast<int64_t>(num_nt) * T::kW;
  const uint32_t* nt_base_ptr = exp_streams + static_cast<int64_t>(nt_clamped) * T::kW;
  if (valid_cnt == 1) {
    moe_packed_gemv_chunk<CodeId, kSplits, 1, true, kSingleNt, kIsMixed, true, 2>(
        a_u4, scale, s_tok, nt_base_ptr, topk_weights, out_ptr, out_dtype_code,
        s_slots, s_arows, smem_red, 0, 1, N, num_kb, 8,
        k_u4_stride, kt_stride, warp_id, split_id, lane, half_id, r,
        warp_has_nt, active_lane, n_row, rs);
  } else {
    moe_packed_gemv_chunk<CodeId, kSplits, 2, true, kSingleNt, kIsMixed, true, 2>(
        a_u4, scale, s_tok, nt_base_ptr, topk_weights, out_ptr, out_dtype_code,
        s_slots, s_arows, smem_red, 0, 2, N, num_kb, 8,
        k_u4_stride, kt_stride, warp_id, split_id, lane, half_id, r,
        warp_has_nt, active_lane, n_row, rs);
  }
}

template <int CodeId, int kSplits>
__global__ __launch_bounds__(128, 6)
void moe_packed_gemv_sparse16_kernel(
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
    void* __restrict__ out_ptr,
    int out_dtype_code,
    int E,
    int N,
    int K,
    int num_kb,
    int num_valid_slots,
    int a_row_div,
    int num_blocks_max,
    float unit,
    const int32_t* __restrict__ block_map = nullptr,
    const int32_t* __restrict__ num_mapped_blocks = nullptr) {
  using T = FitqCodeTraits<CodeId>;
  constexpr bool kSingleNt = (T::kW >= 16);
  constexpr int kGroups = 4 / kSplits;
  constexpr int kRedStride = kSingleNt ? 16 : 32;
  constexpr int kRedElems = (kSplits > 1) ? (4 * 2 * kRedStride) : 1;

  int bid_n = static_cast<int>(blockIdx.x);
  int bid_idx = static_cast<int>(blockIdx.y) + static_cast<int>(blockIdx.z) * 65535;
  if (bid_idx >= num_blocks_max) return;

  int bid_m;
  if (block_map != nullptr) {
    if (bid_idx >= num_mapped_blocks[0]) return;
    bid_m = block_map[bid_idx];
  } else {
    bid_m = bid_idx;
    if (bid_m * 16 >= num_tokens_post_padded[0]) return;
  }
  int m_base = bid_m * 16;

  int expert_id = expert_ids[bid_m];
  if (expert_id < 0 || expert_id >= E) return;
  if (expert_code_ids != nullptr && expert_code_ids[expert_id] != CodeId) return;

  int tid = threadIdx.x;
  __shared__ int32_t s_slots[2];
  __shared__ int32_t s_arows[2];
  __shared__ int s_valid_cnt;
  __shared__ float smem_red[kRedElems];

  compact_moe_slots_16_le2(
      tid, m_base, num_valid_slots, a_row_div,
      sorted_token_ids, s_slots, s_arows, s_valid_cnt);
  __syncthreads();
  int valid_cnt = s_valid_cnt;
  if (valid_cnt == 0 || valid_cnt > 2) return;

  int warp_id = tid >> 5;
  int group_id = (kSplits == 1) ? warp_id : ((kSplits == 2) ? (warp_id >> 1) : 0);
  int split_id = (kSplits == 1) ? 0 : ((kSplits == 2) ? (warp_id & 1) : warp_id);
  int lane = tid & 31;
  int half_id = lane >> 4;
  int r = lane & 15;

  int num_nt = N >> 4;
  bool warp_has_nt;
  int nt_clamped;
  bool active_lane;
  if constexpr (kSingleNt) {
    int my_nt = bid_n * kGroups + group_id;
    warp_has_nt = (my_nt < num_nt);
    nt_clamped = warp_has_nt ? my_nt : 0;
    active_lane = warp_has_nt && (half_id == 0);
  } else {
    int nt0 = (bid_n * kGroups + group_id) << 1;
    warp_has_nt = (nt0 < num_nt);
    nt_clamped = (nt0 + half_id < num_nt) ? (nt0 + half_id) : (warp_has_nt ? nt0 : 0);
    active_lane = warp_has_nt && ((nt0 + half_id) < num_nt);
  }
  int n_row = (nt_clamped << 4) + r;

  int64_t num_kt = K >> 4;
  int64_t kt_stride = static_cast<int64_t>(num_nt) * T::kW;
  const uint32_t* exp_streams =
      (expert_stream_offsets != nullptr)
          ? (streams + expert_stream_offsets[expert_id])
          : (streams + static_cast<int64_t>(expert_id) * num_kt * kt_stride);

  const float* exp_srow = s_row + static_cast<int64_t>(expert_id) * N;
  float rs = ((kSplits == 1 || split_id == 0) && active_lane) ? (exp_srow[n_row] * unit) : 0.0f;
  const uint4* a_u4 = reinterpret_cast<const uint4*>(a_i8);
  int k_u4_stride = K >> 4;

  moe_packed_gemv_dispatch_sparse2<CodeId, kSplits, kSingleNt, false>(
      a_u4, scale, s_tok, exp_streams, topk_weights, out_ptr, out_dtype_code,
      s_slots, s_arows, smem_red, valid_cnt, N, num_kb,
      k_u4_stride, num_nt, nt_clamped, warp_id, split_id, lane, half_id, r,
      warp_has_nt, active_lane, n_row, rs);
}

template <int CodeId, int kSplits, bool kBlock4>
__global__ __launch_bounds__(128, kBlock4 ? 6 : 4)
void moe_packed_gemv_kernel(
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
    void* __restrict__ out_ptr,
    int out_dtype_code,
    int E,
    int N,
    int K,
    int num_kb,
    int kt_per_kb,
    int num_valid_slots,
    int a_row_div,
    int block_size,
    int num_blocks_max,
    float unit) {
  using T = FitqCodeTraits<CodeId>;
  constexpr bool kSingleNt = (T::kW >= 16);
  constexpr int kGroups = 4 / kSplits;
  constexpr int kSlotSmem = kBlock4 ? 4 : 16;
  constexpr int kRedStride = kSingleNt ? 16 : 32;
  constexpr int kRedElems = (kSplits > 1) ? (4 * 4 * kRedStride) : 1;

  int bid_n = static_cast<int>(blockIdx.x);
  int bid_m = static_cast<int>(blockIdx.y) + static_cast<int>(blockIdx.z) * 65535;
  if (bid_m >= num_blocks_max) return;

  int total_padded = num_tokens_post_padded[0];
  int m_base = bid_m * block_size;
  if (m_base >= total_padded) return;

  int expert_id = expert_ids[bid_m];
  if (expert_id < 0 || expert_id >= E) return;
  if (expert_code_ids != nullptr && expert_code_ids[expert_id] != CodeId) return;

  int tid = threadIdx.x;
  int warp_id = tid >> 5;
  int group_id = (kSplits == 1) ? warp_id : ((kSplits == 2) ? (warp_id >> 1) : 0);
  int split_id = (kSplits == 1) ? 0 : ((kSplits == 2) ? (warp_id & 1) : warp_id);
  int lane = tid & 31;
  int half_id = lane >> 4;
  int r = lane & 15;

  int num_nt = N >> 4;
  bool warp_has_nt;
  int nt_clamped;
  bool active_lane;
  if constexpr (kSingleNt) {
    int my_nt = bid_n * kGroups + group_id;
    warp_has_nt = (my_nt < num_nt);
    nt_clamped = warp_has_nt ? my_nt : 0;
    active_lane = warp_has_nt && (half_id == 0);
  } else {
    int nt0 = (bid_n * kGroups + group_id) << 1;
    warp_has_nt = (nt0 < num_nt);
    nt_clamped = (nt0 + half_id < num_nt) ? (nt0 + half_id) : (warp_has_nt ? nt0 : 0);
    active_lane = warp_has_nt && ((nt0 + half_id) < num_nt);
  }
  int n_row = (nt_clamped << 4) + r;

  int64_t num_kt = K >> 4;
  int64_t kt_stride = static_cast<int64_t>(num_nt) * T::kW;
  const uint32_t* exp_streams =
      (expert_stream_offsets != nullptr)
          ? (streams + expert_stream_offsets[expert_id])
          : (streams + static_cast<int64_t>(expert_id) * num_kt * kt_stride);

  const float* exp_srow = s_row + static_cast<int64_t>(expert_id) * N;
  float rs = ((kSplits == 1 || split_id == 0) && active_lane) ? (exp_srow[n_row] * unit) : 0.0f;
  const uint4* a_u4 = reinterpret_cast<const uint4*>(a_i8);
  int k_u4_stride = K >> 4;

  __shared__ int32_t s_slots[kSlotSmem];
  __shared__ int32_t s_arows[kSlotSmem];
  __shared__ int s_valid_cnt;
  __shared__ float smem_red[kRedElems];

  if constexpr (kBlock4) {
    compact_moe_slots_4(
        tid, m_base, block_size, num_valid_slots, a_row_div,
        sorted_token_ids, s_slots, s_arows, s_valid_cnt);
    __syncthreads();
    int valid_cnt = s_valid_cnt;
    if (valid_cnt == 0) return;
    moe_packed_gemv_dispatch_slots<CodeId, kSplits, kSingleNt, false, true>(
        a_u4, scale, s_tok, exp_streams, topk_weights, out_ptr, out_dtype_code,
        s_slots, s_arows, smem_red, 0, valid_cnt, N, num_kb, kt_per_kb,
        k_u4_stride, num_nt, nt_clamped, warp_id, split_id, lane, half_id, r,
        warp_has_nt, active_lane, n_row, rs);
  } else {
    for (int sub_m = 0; sub_m < block_size; sub_m += 16) {
      compact_moe_slots_16(
          tid, m_base, sub_m, block_size, num_valid_slots, a_row_div,
          sorted_token_ids, s_slots, s_arows, s_valid_cnt);
      __syncthreads();

      int valid_cnt = s_valid_cnt;
      if (valid_cnt == 0) {
        __syncthreads();
        continue;
      }

      for (int v0 = 0; v0 < valid_cnt; v0 += 4) {
        int cnt = min(4, valid_cnt - v0);
        moe_packed_gemv_dispatch_slots<CodeId, kSplits, kSingleNt, false, false>(
            a_u4, scale, s_tok, exp_streams, topk_weights, out_ptr, out_dtype_code,
            s_slots, s_arows, smem_red, v0, cnt, N, num_kb, kt_per_kb,
            k_u4_stride, num_nt, nt_clamped, warp_id, split_id, lane, half_id, r,
            warp_has_nt, active_lane, n_row, rs);
        if constexpr (kSplits > 1) {
          if (v0 + 4 < valid_cnt) __syncthreads();
        }
      }
      __syncthreads();
    }
  }
}

// Fused single-launch mixed-code MoE kernels (shared band definitions for GEMV & MMA16).
// Every CTA serves exactly one expert_id -> expert_code_ids[expert_id] is CTA-uniform
// (zero warp/CTA divergence). Tight bands stay L1 I-cache resident with 0 spills.
struct FitqCodeUnits {
  float u[15];
};

enum FitqMixedBand : int {
  BAND_MID2   = 0,  // {FQ2P5, FQ3} (0x180)
  BAND_MID3   = 1,  // {FQ2P5, FQ3, FQ3P5}
  BAND_CORE4  = 2,  // {FQ2, FQ3, FQ3P5, FQ4}
  BAND_HI3    = 3,  // {FQ3P5, FQ4, FQ4P5}
  BAND_AUDIO3 = 4,  // {FQ3, FQ4, FQ6}
  BAND_MID8   = 5,  // {FQ1P5, FQ1P75, FQ2, FQ2P5, FQ3, FQ3P5, FQ4, FQ4P5}
  BAND_LOW8   = 6,  // {FQ0P5, FQ0P75, FQ1, FQ1P25, FQ1P5, FQ1P75, FQ2, FQ2P5}
  BAND_HIGH5  = 7,  // {FQ4, FQ4P5, FQ5, FQ5P5, FQ6}
};

constexpr uint32_t kBandMid2Mask =
    (1u << FQ2P5) | (1u << FQ3);
constexpr uint32_t kBandMid3Mask =
    (1u << FQ2P5) | (1u << FQ3) | (1u << FQ3P5);
constexpr uint32_t kBandCore4Mask =
    (1u << FQ2) | (1u << FQ3) | (1u << FQ3P5) | (1u << FQ4);
constexpr uint32_t kBandHi3Mask =
    (1u << FQ3P5) | (1u << FQ4) | (1u << FQ4P5);
constexpr uint32_t kBandAudio3Mask =
    (1u << FQ3) | (1u << FQ4) | (1u << FQ6);
constexpr uint32_t kBandMid8Mask =
    (1u << FQ1P5) | (1u << FQ1P75) | (1u << FQ2) | (1u << FQ2P5) |
    (1u << FQ3) | (1u << FQ3P5) | (1u << FQ4) | (1u << FQ4P5);
constexpr uint32_t kBandLow8Mask =
    (1u << FQ0P5) | (1u << FQ0P75) | (1u << FQ1) | (1u << FQ1P25) |
    (1u << FQ1P5) | (1u << FQ1P75) | (1u << FQ2) | (1u << FQ2P5);
constexpr uint32_t kBandHigh5Mask =
    (1u << FQ4) | (1u << FQ4P5) | (1u << FQ5) | (1u << FQ5P5) | (1u << FQ6);

template <int BandId>
__host__ __device__ __forceinline__ constexpr uint32_t moe_band_mask() {
  if constexpr (BandId == BAND_MID2) return kBandMid2Mask;
  else if constexpr (BandId == BAND_MID3) return kBandMid3Mask;
  else if constexpr (BandId == BAND_CORE4) return kBandCore4Mask;
  else if constexpr (BandId == BAND_HI3) return kBandHi3Mask;
  else if constexpr (BandId == BAND_AUDIO3) return kBandAudio3Mask;
  else if constexpr (BandId == BAND_MID8) return kBandMid8Mask;
  else if constexpr (BandId == BAND_LOW8) return kBandLow8Mask;
  else return kBandHigh5Mask;
}

template <int BandId>
__host__ __device__ __forceinline__ constexpr bool moe_band_is_single_nt() {
  return (BandId != BAND_MID8 && BandId != BAND_LOW8);
}

template <int BandId, bool kBlock4>
__host__ __device__ __forceinline__ constexpr int moe_band_gemv_min_blocks() {
  if constexpr (BandId == BAND_MID2) {
    return kBlock4 ? 6 : 4;
  } else if constexpr (BandId == BAND_MID3 || BandId == BAND_HI3) {
    return kBlock4 ? 6 : 4;
  } else if constexpr (BandId == BAND_CORE4 || BandId == BAND_AUDIO3) {
    return kBlock4 ? 5 : 3;
  } else if constexpr (BandId == BAND_MID8) {
    return kBlock4 ? 4 : 2;
  } else {
    return kBlock4 ? 3 : 2;
  }
}

template <int BandId, int kSplits>
__global__ __launch_bounds__(128, (BandId == BAND_CORE4) ? 5 : 6)
void moe_packed_gemv_sparse16_mixed_band_kernel(
    const int8_t* __restrict__ a_i8,
    const float* __restrict__ scale,
    const float* __restrict__ s_tok,
    const uint32_t* __restrict__ streams_flat,
    const int64_t* __restrict__ expert_stream_offsets,
    const int32_t* __restrict__ expert_code_ids,
    const float* __restrict__ s_row,
    const int32_t* __restrict__ sorted_token_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_tokens_post_padded,
    const float* __restrict__ topk_weights,
    void* __restrict__ out_ptr,
    int out_dtype_code,
    int E,
    int N,
    int K,
    int num_kb,
    int num_valid_slots,
    int a_row_div,
    int num_blocks_max,
    FitqCodeUnits units,
    const int32_t* __restrict__ block_map = nullptr,
    const int32_t* __restrict__ num_mapped_blocks = nullptr) {
  constexpr bool kSingleNt = moe_band_is_single_nt<BandId>();
  constexpr int kGroups = 4 / kSplits;
  constexpr int kRedStride = kSingleNt ? 16 : 32;
  constexpr int kRedElems = (kSplits > 1) ? (4 * 2 * kRedStride) : 1;

  int bid_n = static_cast<int>(blockIdx.x);
  int bid_idx = static_cast<int>(blockIdx.y) + static_cast<int>(blockIdx.z) * 65535;
  if (bid_idx >= num_blocks_max) return;

  int bid_m;
  if (block_map != nullptr) {
    if (bid_idx >= num_mapped_blocks[0]) return;
    bid_m = block_map[bid_idx];
  } else {
    bid_m = bid_idx;
    if (bid_m * 16 >= num_tokens_post_padded[0]) return;
  }
  int m_base = bid_m * 16;

  int expert_id = expert_ids[bid_m];
  if (expert_id < 0 || expert_id >= E) return;

  int cid = expert_code_ids[expert_id];
  if (cid < 0 || cid >= 15 || ((moe_band_mask<BandId>() & (1u << cid)) == 0u)) return;

  int tid = threadIdx.x;
  __shared__ int32_t s_slots[2];
  __shared__ int32_t s_arows[2];
  __shared__ int s_valid_cnt;
  __shared__ float smem_red[kRedElems];

  compact_moe_slots_16_le2(
      tid, m_base, num_valid_slots, a_row_div,
      sorted_token_ids, s_slots, s_arows, s_valid_cnt);
  __syncthreads();
  int valid_cnt = s_valid_cnt;
  if (valid_cnt == 0 || valid_cnt > 2) return;

  int warp_id = tid >> 5;
  int group_id = (kSplits == 1) ? warp_id : ((kSplits == 2) ? (warp_id >> 1) : 0);
  int split_id = (kSplits == 1) ? 0 : ((kSplits == 2) ? (warp_id & 1) : warp_id);
  int lane = tid & 31;
  int half_id = lane >> 4;
  int r = lane & 15;

  int num_nt = N >> 4;
  int my_nt = bid_n * kGroups + group_id;
  bool warp_has_nt = (my_nt < num_nt);
  int nt_clamped = warp_has_nt ? my_nt : 0;
  bool active_lane = warp_has_nt && (half_id == 0);
  int n_row = (nt_clamped << 4) + r;

  const uint32_t* exp_streams = streams_flat + expert_stream_offsets[expert_id];
  const float* exp_srow = s_row + static_cast<int64_t>(expert_id) * N;
  float srow_val = ((kSplits == 1 || split_id == 0) && active_lane) ? exp_srow[n_row] : 0.0f;
  const uint4* a_u4 = reinterpret_cast<const uint4*>(a_i8);
  int k_u4_stride = K >> 4;

#define FITQ_SPARSE_CASE(CODE_ID)                                                  \
  case CODE_ID:                                                                    \
    moe_packed_gemv_dispatch_sparse2<CODE_ID, kSplits, kSingleNt, true>(           \
        a_u4, scale, s_tok, exp_streams, topk_weights, out_ptr, out_dtype_code,    \
        s_slots, s_arows, smem_red, valid_cnt, N, num_kb,                          \
        k_u4_stride, num_nt, nt_clamped, warp_id, split_id, lane, half_id, r,      \
        warp_has_nt, active_lane, n_row, srow_val * units.u[CODE_ID]);             \
    break

  if constexpr (BandId == BAND_MID2) {
    switch (cid) {
      FITQ_SPARSE_CASE(FQ2P5);
      FITQ_SPARSE_CASE(FQ3);
      default: break;
    }
  } else if constexpr (BandId == BAND_MID3) {
    switch (cid) {
      FITQ_SPARSE_CASE(FQ2P5);
      FITQ_SPARSE_CASE(FQ3);
      FITQ_SPARSE_CASE(FQ3P5);
      default: break;
    }
  } else if constexpr (BandId == BAND_CORE4) {
    switch (cid) {
      FITQ_SPARSE_CASE(FQ2);
      FITQ_SPARSE_CASE(FQ3);
      FITQ_SPARSE_CASE(FQ3P5);
      FITQ_SPARSE_CASE(FQ4);
      default: break;
    }
  } else if constexpr (BandId == BAND_HI3) {
    switch (cid) {
      FITQ_SPARSE_CASE(FQ3P5);
      FITQ_SPARSE_CASE(FQ4);
      FITQ_SPARSE_CASE(FQ4P5);
      default: break;
    }
  } else {  // BAND_AUDIO3
    switch (cid) {
      FITQ_SPARSE_CASE(FQ3);
      FITQ_SPARSE_CASE(FQ4);
      FITQ_SPARSE_CASE(FQ6);
      default: break;
    }
  }

#undef FITQ_SPARSE_CASE
}

// Portable host-metadata-only CTA-internal Split-K selector for MoE decode GEMV.
// Scores splits in {1, 2, 4} by resident wave efficiency, SM occupancy saturation,
// num_kb divisibility, and CTA-internal barrier/prologue overhead without reading GPU
// memory (100% CUDA Graph capture safe).
int choose_moe_gemv_splits(
    int64_t K, int num_kb, int64_t num_nt, int64_t grid_blocks, bool single_nt, int sm_count) {
  if (num_kb < 2 || K < 512 || sm_count <= 0 || grid_blocks <= 0 || num_nt <= 0) {
    return 1;
  }
  constexpr int kCtasPerSm = 6;
  int64_t wave_cap = std::max<int64_t>(1, static_cast<int64_t>(sm_count) * kCtasPerSm);
  int64_t n_ctas_k1 = single_nt ? ((num_nt + 3) / 4) : ((num_nt + 7) / 8);
  int64_t total_ctas_k1 = grid_blocks * n_ctas_k1;
  if (total_ctas_k1 >= wave_cap * 2) {
    return 1;
  }

  int best_s = 1;
  double best_score = 1e30;
  constexpr int kCandidates[3] = {1, 2, 4};
  for (int ci = 0; ci < 3; ++ci) {
    int s = kCandidates[ci];
    if (s > 1 && (num_kb < s || K < 1024)) {
      continue;
    }
    if (s == 4 && num_kb < 8) {
      continue;
    }
    int groups = 4 / s;
    int nts_per_cta = single_nt ? groups : (groups * 2);
    int64_t n_ctas = (num_nt + nts_per_cta - 1) / nts_per_cta;
    int64_t total_ctas = grid_blocks * n_ctas;

    int64_t waves = (total_ctas + wave_cap - 1) / wave_cap;
    double wave_eff =
        static_cast<double>(total_ctas) / static_cast<double>(waves * wave_cap);

    double cps = static_cast<double>(total_ctas) / static_cast<double>(sm_count);
    double eff_cps = std::min(cps, static_cast<double>(kCtasPerSm));
    double occ_eff = eff_cps / (eff_cps + 2.5);

    int max_kb = (num_kb + s - 1) / s;
    double k_eff = static_cast<double>(num_kb) / static_cast<double>(s * max_kb);
    double div_pen = ((num_kb % s) == 0) ? 1.0 : 1.06;

    double split_pen = 1.0;
    if (s == 2) {
      split_pen = 1.08 + 0.8 / std::max(1.0, static_cast<double>(max_kb));
    } else if (s == 4) {
      split_pen = 1.22 + 1.6 / std::max(1.0, static_cast<double>(max_kb));
    }

    double extra_wave_pen = 1.0;
    if (s > 1 && total_ctas > wave_cap * 2) {
      extra_wave_pen = 1.0 + 0.04 * static_cast<double>(waves - 2);
    }

    double score = (split_pen * div_pen * extra_wave_pen) / (occ_eff * wave_eff * k_eff);
    if (score < best_score) {
      best_score = score;
      best_s = s;
    }
  }
  return best_s;
}

template <int BandId, int kSplits, bool kBlock4>
__global__ __launch_bounds__(128, moe_band_gemv_min_blocks<BandId, kBlock4>())
void moe_packed_gemv_mixed_band_kernel(
    const int8_t* __restrict__ a_i8,
    const float* __restrict__ scale,
    const float* __restrict__ s_tok,
    const uint32_t* __restrict__ streams_flat,
    const int64_t* __restrict__ expert_stream_offsets,
    const int32_t* __restrict__ expert_code_ids,
    const float* __restrict__ s_row,
    const int32_t* __restrict__ sorted_token_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_tokens_post_padded,
    const float* __restrict__ topk_weights,
    void* __restrict__ out_ptr,
    int out_dtype_code,
    int E,
    int N,
    int K,
    int num_kb,
    int kt_per_kb,
    int num_valid_slots,
    int a_row_div,
    int block_size,
    int num_blocks_max,
    FitqCodeUnits units) {
  constexpr bool kSingleNt = moe_band_is_single_nt<BandId>();
  constexpr int kGroups = 4 / kSplits;
  constexpr int kSlotSmem = kBlock4 ? 4 : 16;
  constexpr int kRedStride = kSingleNt ? 16 : 32;
  constexpr int kRedElems = (kSplits > 1) ? (4 * 4 * kRedStride) : 1;

  int bid_n = static_cast<int>(blockIdx.x);
  int bid_m = static_cast<int>(blockIdx.y) + static_cast<int>(blockIdx.z) * 65535;
  if (bid_m >= num_blocks_max) return;

  int total_padded = num_tokens_post_padded[0];
  int m_base = bid_m * block_size;
  if (m_base >= total_padded) return;

  int expert_id = expert_ids[bid_m];
  if (expert_id < 0 || expert_id >= E) return;

  int cid = expert_code_ids[expert_id];
  if (cid < 0 || cid >= 15 || ((moe_band_mask<BandId>() & (1u << cid)) == 0u)) return;

  int tid = threadIdx.x;
  int warp_id = tid >> 5;
  int group_id = (kSplits == 1) ? warp_id : ((kSplits == 2) ? (warp_id >> 1) : 0);
  int split_id = (kSplits == 1) ? 0 : ((kSplits == 2) ? (warp_id & 1) : warp_id);
  int lane = tid & 31;
  int half_id = lane >> 4;
  int r = lane & 15;

  int num_nt = N >> 4;
  bool warp_has_nt;
  int nt_clamped;
  bool active_lane;
  if constexpr (kSingleNt) {
    int my_nt = bid_n * kGroups + group_id;
    warp_has_nt = (my_nt < num_nt);
    nt_clamped = warp_has_nt ? my_nt : 0;
    active_lane = warp_has_nt && (half_id == 0);
  } else {
    int nt0 = (bid_n * kGroups + group_id) << 1;
    warp_has_nt = (nt0 < num_nt);
    nt_clamped = (nt0 + half_id < num_nt) ? (nt0 + half_id) : (warp_has_nt ? nt0 : 0);
    active_lane = warp_has_nt && ((nt0 + half_id) < num_nt);
  }
  int n_row = (nt_clamped << 4) + r;

  const uint32_t* exp_streams = streams_flat + expert_stream_offsets[expert_id];
  const float* exp_srow = s_row + static_cast<int64_t>(expert_id) * N;
  float srow_val = ((kSplits == 1 || split_id == 0) && active_lane) ? exp_srow[n_row] : 0.0f;
  const uint4* a_u4 = reinterpret_cast<const uint4*>(a_i8);
  int k_u4_stride = K >> 4;

  __shared__ int32_t s_slots[kSlotSmem];
  __shared__ int32_t s_arows[kSlotSmem];
  __shared__ int s_valid_cnt;
  __shared__ float smem_red[kRedElems];

  auto run_band_chunk = [&](int slot_off, int chunk_cnt) {
#define FITQ_MIXED_CASE(CODE_ID)                                                         \
    case CODE_ID:                                                                        \
      moe_packed_gemv_dispatch_slots<CODE_ID, kSplits, kSingleNt, true, kBlock4>(        \
          a_u4, scale, s_tok, exp_streams, topk_weights, out_ptr, out_dtype_code,        \
          s_slots, s_arows, smem_red, slot_off, chunk_cnt, N, num_kb, kt_per_kb,         \
          k_u4_stride, num_nt, nt_clamped, warp_id, split_id, lane, half_id, r,          \
          warp_has_nt, active_lane, n_row, srow_val * units.u[CODE_ID]);                 \
      break

    if constexpr (BandId == BAND_MID2) {
      switch (cid) {
        FITQ_MIXED_CASE(FQ2P5);
        FITQ_MIXED_CASE(FQ3);
        default: break;
      }
    } else if constexpr (BandId == BAND_MID3) {
      switch (cid) {
        FITQ_MIXED_CASE(FQ2P5);
        FITQ_MIXED_CASE(FQ3);
        FITQ_MIXED_CASE(FQ3P5);
        default: break;
      }
    } else if constexpr (BandId == BAND_CORE4) {
      switch (cid) {
        FITQ_MIXED_CASE(FQ2);
        FITQ_MIXED_CASE(FQ3);
        FITQ_MIXED_CASE(FQ3P5);
        FITQ_MIXED_CASE(FQ4);
        default: break;
      }
    } else if constexpr (BandId == BAND_HI3) {
      switch (cid) {
        FITQ_MIXED_CASE(FQ3P5);
        FITQ_MIXED_CASE(FQ4);
        FITQ_MIXED_CASE(FQ4P5);
        default: break;
      }
    } else if constexpr (BandId == BAND_AUDIO3) {
      switch (cid) {
        FITQ_MIXED_CASE(FQ3);
        FITQ_MIXED_CASE(FQ4);
        FITQ_MIXED_CASE(FQ6);
        default: break;
      }
    } else if constexpr (BandId == BAND_MID8) {
      switch (cid) {
        FITQ_MIXED_CASE(FQ1P5);
        FITQ_MIXED_CASE(FQ1P75);
        FITQ_MIXED_CASE(FQ2);
        FITQ_MIXED_CASE(FQ2P5);
        FITQ_MIXED_CASE(FQ3);
        FITQ_MIXED_CASE(FQ3P5);
        FITQ_MIXED_CASE(FQ4);
        FITQ_MIXED_CASE(FQ4P5);
        default: break;
      }
    } else if constexpr (BandId == BAND_LOW8) {
      switch (cid) {
        FITQ_MIXED_CASE(FQ0P5);
        FITQ_MIXED_CASE(FQ0P75);
        FITQ_MIXED_CASE(FQ1);
        FITQ_MIXED_CASE(FQ1P25);
        FITQ_MIXED_CASE(FQ1P5);
        FITQ_MIXED_CASE(FQ1P75);
        FITQ_MIXED_CASE(FQ2);
        FITQ_MIXED_CASE(FQ2P5);
        default: break;
      }
    } else {
      switch (cid) {
        FITQ_MIXED_CASE(FQ4);
        FITQ_MIXED_CASE(FQ4P5);
        FITQ_MIXED_CASE(FQ5);
        FITQ_MIXED_CASE(FQ5P5);
        FITQ_MIXED_CASE(FQ6);
        default: break;
      }
    }

#undef FITQ_MIXED_CASE
  };

  if constexpr (kBlock4) {
    compact_moe_slots_4(
        tid, m_base, block_size, num_valid_slots, a_row_div,
        sorted_token_ids, s_slots, s_arows, s_valid_cnt);
    __syncthreads();
    int valid_cnt = s_valid_cnt;
    if (valid_cnt == 0) return;
    run_band_chunk(0, valid_cnt);
  } else {
    for (int sub_m = 0; sub_m < block_size; sub_m += 16) {
      compact_moe_slots_16(
          tid, m_base, sub_m, block_size, num_valid_slots, a_row_div,
          sorted_token_ids, s_slots, s_arows, s_valid_cnt);
      __syncthreads();

      int valid_cnt = s_valid_cnt;
      if (valid_cnt == 0) {
        __syncthreads();
        continue;
      }

      for (int v0 = 0; v0 < valid_cnt; v0 += 4) {
        int cnt = min(4, valid_cnt - v0);
        run_band_chunk(v0, cnt);
        if constexpr (kSplits > 1) {
          if (v0 + 4 < valid_cnt) __syncthreads();
        }
      }
      __syncthreads();
    }
  }
}

// ============================================================================
// 2. Upgraded MoE Prefill INT8 Tensor Core MMA Kernel V3.5:
//    BM=64, BN=128, BK=64, 8W (256T, 2 CTAs/SM = 16W/SM), 3-stage A + 2-stage B/W
//    (1 __syncthreads()/BK=64), even-pair ldmatrix.x4, ^32u XOR, 0xFFFFFFFFu shuffle,
//    RZ init + k64_per_kb==2 unrolled loop with interleaved per-mi I2F+FFMA flush,
//    4-bit CTA-uniform mi_mask 16-row skip, SMEM-coalesced 64B uint4 BF16 epilogue,
//    and single-launch fused mixed-code bands (BAND_MID2/MID3/CORE4/HI3)!
// ============================================================================
template <int kWPad>
struct alignas(128) MoeMmaSmemV3 {
  union {
    struct {
      uint4 A[3][64][4];           // 12,288 B (offset 0, 128B aligned)
      uint4 B[2][128][4];          // 16,384 B (offset 12,288, 64B aligned)
      uint32_t W[2][8][4][kWPad];  //  4,096..12,288 B (16B-aligned kWPad)
    } pipe;
    uint16_t epi_b16[8][16][40];   // 10,240 B (warp-private 16x32 BF16 staging, 80B stride = 0 conflicts)
  } u;
  int32_t s_slots[64];             //    256 B
  int32_t s_arows[64];             //    256 B
  uint32_t s_mi_mask_lo;           //      4 B (bits 0..1 for rows 0..31)
  uint32_t s_mi_mask_hi;           //      4 B (bits 0..1 for rows 32..63)
  uint32_t _pad[2];                //      8 B
};

template <int BandId>
constexpr int moe_band_max_wpad() {
  if constexpr (BandId == BAND_MID2) return 24;
  else if constexpr (BandId == BAND_MID3) return 28;
  else if constexpr (BandId == BAND_CORE4) return 32;
  else if constexpr (BandId == BAND_HI3) return 36;
  else return 48;  // BAND_AUDIO3 (FQ3=24, FQ4=32, FQ6=48)
}

template <int CodeId, int kWPad, bool kFastB128 = false>
__device__ __forceinline__ void mma64x128_v3_kloop(
    MoeMmaSmemV3<kWPad>& smem,
    const int8_t* __restrict__ a_i8,
    const float* __restrict__ scale,
    const uint32_t* __restrict__ exp_streams,
    float acc_f[2][4][4],
    uint32_t a_cp_smem0,
    const int8_t* a_cp_gmem0,
    int a_cp_bytes,
    const uint32_t a_ldm0[2],
    const uint32_t b_ldm0[2],
    int warp_id,
    int warp_m,
    int lane,
    int gid,
    int half_id,
    int tile_r,
    int bn_row,
    int b_swz_0,
    int b_swz_1,
    int my_nt,
    bool nt_valid,
    int num_nt,
    int num_kb,
    int k64_per_kb,
    uint32_t w_mi_mask) {
  using T = FitqCodeTraits<CodeId>;

  constexpr uint32_t kAStageBytes = static_cast<uint32_t>(sizeof(smem.u.pipe.A[0]));
  constexpr uint32_t kBStageBytes = static_cast<uint32_t>(sizeof(smem.u.pipe.B[0]));
  constexpr uint32_t kWStageBytes = static_cast<uint32_t>(sizeof(smem.u.pipe.W[0]));

  int64_t kt_stride = static_cast<int64_t>(num_nt) * T::kW;
  int64_t w_step_stride = kt_stride << 2;
  bool w_aligned16 = ((reinterpret_cast<uintptr_t>(exp_streams) & 15u) == 0u) &&
                     ((T::kW & 3) == 0) && ((kt_stride & 3) == 0);
  const uint32_t* w_nt_base = exp_streams + static_cast<int64_t>(my_nt) * T::kW;

  constexpr int kVec4 = (T::kW >= 4) ? (T::kW >> 2) : 1;
  constexpr int kTotal4 = 4 * kVec4;
  constexpr int kSteps4 = (kTotal4 + 31) / 32;  // 1 or 2
  uint32_t w4_smem0[kSteps4];
  const uint32_t* w4_gmem0[kSteps4];
#pragma unroll
  for (int u = 0; u < kSteps4; ++u) {
    int idx = lane + u * 32;
    if (nt_valid && (idx < kTotal4)) {
      int kt_l = idx / kVec4;
      int v4 = idx - kt_l * kVec4;
      w4_smem0[u] = static_cast<uint32_t>(
          __cvta_generic_to_shared(&smem.u.pipe.W[0][warp_id][kt_l][v4 << 2]));
      w4_gmem0[u] = w_nt_base + static_cast<int64_t>(kt_l) * kt_stride + (v4 << 2);
    } else {
      w4_smem0[u] = 0u;
      w4_gmem0[u] = exp_streams;
    }
  }

  int32_t acc_i[2][4][4];
  if constexpr (!kFastB128) {
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        acc_i[mi][ni][0] = acc_i[mi][ni][1] = acc_i[mi][ni][2] = acc_i[mi][ni][3] = 0;
      }
  }

  auto issue_cp_async_A_W = [&](uint32_t a_stg_off, uint32_t w_stg_off, int k64_idx) {
    int64_t a_delta = static_cast<int64_t>(k64_idx) << 6;
    const int8_t* src_a = (a_cp_bytes != 0) ? (a_cp_gmem0 + a_delta) : a_i8;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(a_cp_smem0 + a_stg_off), "l"(src_a), "r"(a_cp_bytes));
    if (w_aligned16) {
      int64_t w_delta = static_cast<int64_t>(k64_idx) * w_step_stride;
#pragma unroll
      for (int u = 0; u < kSteps4; ++u) {
        if (w4_smem0[u] != 0u) {
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                       :: "r"(w4_smem0[u] + w_stg_off), "l"(w4_gmem0[u] + w_delta));
        }
      }
    } else if (nt_valid) {
      constexpr int kVec2 = T::kW >> 1;
      constexpr int kTotal2 = 4 * kVec2;
      constexpr int kSteps2 = (kTotal2 + 31) / 32;
      const uint32_t* w_base = w_nt_base + static_cast<int64_t>(k64_idx) * w_step_stride;
#pragma unroll
      for (int u = 0; u < kSteps2; ++u) {
        int idx = lane + u * 32;
        if (idx < kTotal2) {
          int kt_l = idx / kVec2;
          int v2 = idx - kt_l * kVec2;
          uint32_t dst_w = static_cast<uint32_t>(
              __cvta_generic_to_shared(&smem.u.pipe.W[0][warp_id][kt_l][v2 << 1])) + w_stg_off;
          asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n"
                       :: "r"(dst_w), "l"(w_base + static_cast<int64_t>(kt_l) * kt_stride + (v2 << 1)));
        }
      }
    }
#else
    (void)a_stg_off; (void)w_stg_off; (void)src_a;
#endif
  };

  auto decode_W_to_B = [&](int w_stg, int b_stg) {
    uint4 out0, out1;
    if (nt_valid) {
      uint32_t q4_0[4], q4_1[4];
      decode_tile_row_shfl<CodeId, true>(smem.u.pipe.W[w_stg][warp_id][half_id], tile_r, 0xFFFFFFFFu, q4_0);
      decode_tile_row_shfl<CodeId, true>(smem.u.pipe.W[w_stg][warp_id][2 + half_id], tile_r, 0xFFFFFFFFu, q4_1);
      out0 = make_uint4(q4_0[0], q4_0[1], q4_0[2], q4_0[3]);
      out1 = make_uint4(q4_1[0], q4_1[1], q4_1[2], q4_1[3]);
    } else {
      out0 = make_uint4(0u, 0u, 0u, 0u);
      out1 = make_uint4(0u, 0u, 0u, 0u);
    }
    smem.u.pipe.B[b_stg][bn_row][b_swz_0] = out0;
    smem.u.pipe.B[b_stg][bn_row][b_swz_1] = out1;
  };

  auto mma_k32 = [&](uint32_t a_stg_off, uint32_t b_stg_off, auto zero_tag, auto xor_tag) {
    if (w_mi_mask == 0u) return;
    constexpr bool kZero = decltype(zero_tag)::value;
    constexpr uint32_t kXor = decltype(xor_tag)::value ? 32u : 0u;
    uint32_t bf[2][4];
    moe_ldmatrix_x4_addr(bf[0][0], bf[0][1], bf[0][2], bf[0][3], (b_ldm0[0] + b_stg_off) ^ kXor);
    moe_ldmatrix_x4_addr(bf[1][0], bf[1][1], bf[1][2], bf[1][3], (b_ldm0[1] + b_stg_off) ^ kXor);
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      if (w_mi_mask & (1u << mi)) {
        uint32_t ab[4];
        moe_ldmatrix_x4_addr(ab[0], ab[1], ab[2], ab[3], (a_ldm0[mi] + a_stg_off) ^ kXor);
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          if constexpr (kZero) {
            moe_mma_m16n8k32_s8_zero(
                acc_i[mi][2 * p + 0][0], acc_i[mi][2 * p + 0][1],
                acc_i[mi][2 * p + 0][2], acc_i[mi][2 * p + 0][3],
                ab[0], ab[1], ab[2], ab[3], bf[p][0], bf[p][1]);
            moe_mma_m16n8k32_s8_zero(
                acc_i[mi][2 * p + 1][0], acc_i[mi][2 * p + 1][1],
                acc_i[mi][2 * p + 1][2], acc_i[mi][2 * p + 1][3],
                ab[0], ab[1], ab[2], ab[3], bf[p][2], bf[p][3]);
          } else {
            moe_mma_m16n8k32_s8(
                acc_i[mi][2 * p + 0][0], acc_i[mi][2 * p + 0][1],
                acc_i[mi][2 * p + 0][2], acc_i[mi][2 * p + 0][3],
                ab[0], ab[1], ab[2], ab[3], bf[p][0], bf[p][1]);
            moe_mma_m16n8k32_s8(
                acc_i[mi][2 * p + 1][0], acc_i[mi][2 * p + 1][1],
                acc_i[mi][2 * p + 1][2], acc_i[mi][2 * p + 1][3],
                ab[0], ab[1], ab[2], ab[3], bf[p][2], bf[p][3]);
          }
        }
      }
    }
  };

  int total_k64 = num_kb * k64_per_kb;
  if (total_k64 <= 0) return;

  issue_cp_async_A_W(0u, 0u, 0);
  moe_cp_async_commit();
  if (total_k64 > 1) {
    issue_cp_async_A_W(kAStageBytes, kWStageBytes, 1);
  }
  moe_cp_async_commit();

  moe_cp_async_wait<1>();
  __syncwarp();
  decode_W_to_B(0, 0);
  __syncthreads();

  uint32_t a_cur_off = 0u, a_nxt_off = kAStageBytes, a_load_off = 2u * kAStageBytes;

  if (kFastB128 || (k64_per_kb == 2 && num_kb > 1)) {
    for (int kb = 0; kb < num_kb; ++kb) {
      int step0 = kb << 1;

      // ---- step0 (b_cur=0, w_load=0, w_nxt=1, b_nxt=1) ----
      if (step0 + 2 < total_k64) {
        issue_cp_async_A_W(a_load_off, 0u, step0 + 2);
      }
      moe_cp_async_commit();

      mma_k32(a_cur_off, 0u, std::true_type{}, std::false_type{});

      moe_cp_async_wait<1>();
      __syncwarp();
      decode_W_to_B(1, 1);

      mma_k32(a_cur_off, 0u, std::false_type{}, std::true_type{});
      __syncthreads();

      uint32_t ta0 = a_cur_off; a_cur_off = a_nxt_off; a_nxt_off = a_load_off; a_load_off = ta0;

      // ---- step1 (b_cur=1, w_load=1, w_nxt=0, b_nxt=0) ----
      float sc0[2] = {0.0f, 0.0f};
      float sc1[2] = {0.0f, 0.0f};
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        if (w_mi_mask & (1u << mi)) {
          int ar0 = smem.s_arows[warp_m + mi * 16 + gid];
          int ar1 = smem.s_arows[warp_m + mi * 16 + gid + 8];
          sc0[mi] = (ar0 >= 0) ? __ldg(scale + static_cast<int64_t>(ar0) * num_kb + kb) : 0.0f;
          sc1[mi] = (ar1 >= 0) ? __ldg(scale + static_cast<int64_t>(ar1) * num_kb + kb) : 0.0f;
        }
      }

      if (step0 + 3 < total_k64) {
        issue_cp_async_A_W(a_load_off, kWStageBytes, step0 + 3);
      }
      moe_cp_async_commit();

      mma_k32(a_cur_off, kBStageBytes, std::false_type{}, std::false_type{});

      if (kb + 1 < num_kb) {
        moe_cp_async_wait<1>();
        __syncwarp();
        decode_W_to_B(0, 0);
      }

      // k_sub=1 + per-mi interleaved I2F+FFMA flush (skipped per empty 16-row slice).
      if (w_mi_mask != 0u) {
        uint32_t bf[2][4];
        moe_ldmatrix_x4_addr(bf[0][0], bf[0][1], bf[0][2], bf[0][3], (b_ldm0[0] + kBStageBytes) ^ 32u);
        moe_ldmatrix_x4_addr(bf[1][0], bf[1][1], bf[1][2], bf[1][3], (b_ldm0[1] + kBStageBytes) ^ 32u);
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          if (w_mi_mask & (1u << mi)) {
            uint32_t ab[4];
            moe_ldmatrix_x4_addr(ab[0], ab[1], ab[2], ab[3], (a_ldm0[mi] + a_cur_off) ^ 32u);
#pragma unroll
            for (int p = 0; p < 2; ++p) {
              moe_mma_m16n8k32_s8(
                  acc_i[mi][2 * p + 0][0], acc_i[mi][2 * p + 0][1],
                  acc_i[mi][2 * p + 0][2], acc_i[mi][2 * p + 0][3],
                  ab[0], ab[1], ab[2], ab[3], bf[p][0], bf[p][1]);
              moe_mma_m16n8k32_s8(
                  acc_i[mi][2 * p + 1][0], acc_i[mi][2 * p + 1][1],
                  acc_i[mi][2 * p + 1][2], acc_i[mi][2 * p + 1][3],
                  ab[0], ab[1], ab[2], ab[3], bf[p][2], bf[p][3]);
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
              acc_f[mi][ni][0] = fmaf(static_cast<float>(acc_i[mi][ni][0]), sc0[mi], acc_f[mi][ni][0]);
              acc_f[mi][ni][1] = fmaf(static_cast<float>(acc_i[mi][ni][1]), sc0[mi], acc_f[mi][ni][1]);
              acc_f[mi][ni][2] = fmaf(static_cast<float>(acc_i[mi][ni][2]), sc1[mi], acc_f[mi][ni][2]);
              acc_f[mi][ni][3] = fmaf(static_cast<float>(acc_i[mi][ni][3]), sc1[mi], acc_f[mi][ni][3]);
            }
          }
        }
      }
      __syncthreads();

      uint32_t ta1 = a_cur_off; a_cur_off = a_nxt_off; a_nxt_off = a_load_off; a_load_off = ta1;
    }
  } else if constexpr (!kFastB128) {
    int sub_k = 0;
    int kb = 0;
    int b_cur = 0;
    uint32_t b_cur_off = 0u;
    uint32_t w_load_off = 0u;

    for (int step = 0; step < total_k64; ++step) {
      int b_nxt = b_cur ^ 1;
      if (step + 2 < total_k64) {
        issue_cp_async_A_W(a_load_off, w_load_off, step + 2);
      }
      moe_cp_async_commit();

      mma_k32(a_cur_off, b_cur_off, std::false_type{}, std::false_type{});

      if (step + 1 < total_k64) {
        moe_cp_async_wait<1>();
        __syncwarp();
        decode_W_to_B(b_nxt, b_nxt);
      }

      mma_k32(a_cur_off, b_cur_off, std::false_type{}, std::true_type{});

      ++sub_k;
      if (sub_k == k64_per_kb) {
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          if (w_mi_mask & (1u << mi)) {
            int ar0 = smem.s_arows[warp_m + mi * 16 + gid];
            int ar1 = smem.s_arows[warp_m + mi * 16 + gid + 8];
            float sc0 = (ar0 >= 0) ? __ldg(scale + static_cast<int64_t>(ar0) * num_kb + kb) : 0.0f;
            float sc1 = (ar1 >= 0) ? __ldg(scale + static_cast<int64_t>(ar1) * num_kb + kb) : 0.0f;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
              acc_f[mi][ni][0] = fmaf(static_cast<float>(acc_i[mi][ni][0]), sc0, acc_f[mi][ni][0]);
              acc_f[mi][ni][1] = fmaf(static_cast<float>(acc_i[mi][ni][1]), sc0, acc_f[mi][ni][1]);
              acc_f[mi][ni][2] = fmaf(static_cast<float>(acc_i[mi][ni][2]), sc1, acc_f[mi][ni][2]);
              acc_f[mi][ni][3] = fmaf(static_cast<float>(acc_i[mi][ni][3]), sc1, acc_f[mi][ni][3]);
              acc_i[mi][ni][0] = acc_i[mi][ni][1] = acc_i[mi][ni][2] = acc_i[mi][ni][3] = 0;
            }
          }
        }
        sub_k = 0;
        ++kb;
      }
      __syncthreads();

      uint32_t ta = a_cur_off; a_cur_off = a_nxt_off; a_nxt_off = a_load_off; a_load_off = ta;
      b_cur = b_nxt;
      b_cur_off ^= kBStageBytes;
      w_load_off ^= kWStageBytes;
    }
  }
  moe_cp_async_wait<0>();
}

template <int kWPad>
__device__ __forceinline__ void mma64x128_v3_epilogue(
    MoeMmaSmemV3<kWPad>& smem,
    const float acc_f[2][4][4],
    const float* __restrict__ exp_srow,
    const float* __restrict__ s_tok,
    const float* __restrict__ topk_weights,
    void* __restrict__ out_ptr,
    int out_dtype_code,
    int block_n,
    int warp_id,
    int warp_m,
    int warp_n,
    int lane,
    int gid,
    int tid4,
    int N,
    float unit,
    float centre_eff,
    uint32_t w_mi_mask) {
  bool use_bf16_coal =
      (out_dtype_code == 1) && ((reinterpret_cast<uintptr_t>(out_ptr) & 15u) == 0u) && ((N & 7) == 0);
  if (use_bf16_coal) {
    // Unconditional CTA barrier before overlaying u.epi_b16 over u.pipe.
    __syncthreads();
  }
  if (w_mi_mask == 0u) return;

  float rs0[4], rs1[4];
#pragma unroll
  for (int ni = 0; ni < 4; ++ni) {
    int gn0 = block_n + warp_n + (ni << 3) + (tid4 << 1);
    if (gn0 < N) {
      float2 sr2 = *reinterpret_cast<const float2*>(exp_srow + gn0);
      rs0[ni] = sr2.x * unit;
      rs1[ni] = sr2.y * unit;
    } else {
      rs0[ni] = 0.0f;
      rs1[ni] = 0.0f;
    }
  }

  if (use_bf16_coal) {
    auto* out_bf16 = reinterpret_cast<__nv_bfloat16*>(out_ptr);
    int r_sub = lane >> 2;  // 0..7
    int c_vec = lane & 3;   // 0..3
    int gn_vec = block_n + warp_n + (c_vec << 3);

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      if (w_mi_mask & (1u << mi)) {
        int lm0 = warp_m + mi * 16 + gid;
        int lm1 = lm0 + 8;
        int slot0 = smem.s_slots[lm0];
        int slot1 = smem.s_slots[lm1];
        int ar0 = smem.s_arows[lm0];
        int ar1 = smem.s_arows[lm1];
        float st0 = (ar0 >= 0) ? s_tok[ar0] : 0.0f;
        float st1 = (ar1 >= 0) ? s_tok[ar1] : 0.0f;
        float tw0 = (slot0 >= 0 && topk_weights != nullptr) ? topk_weights[slot0] : 1.0f;
        float tw1 = (slot1 >= 0 && topk_weights != nullptr) ? topk_weights[slot1] : 1.0f;

#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          int c_col = (ni << 3) + (tid4 << 1);
          __nv_bfloat162 b01 = __floats2bfloat162_rn(
              tw0 * rs0[ni] * fmaf(-centre_eff, st0, acc_f[mi][ni][0]),
              tw0 * rs1[ni] * fmaf(-centre_eff, st0, acc_f[mi][ni][1]));
          __nv_bfloat162 b23 = __floats2bfloat162_rn(
              tw1 * rs0[ni] * fmaf(-centre_eff, st1, acc_f[mi][ni][2]),
              tw1 * rs1[ni] * fmaf(-centre_eff, st1, acc_f[mi][ni][3]));
          *reinterpret_cast<uint32_t*>(&smem.u.epi_b16[warp_id][gid][c_col]) =
              *reinterpret_cast<const uint32_t*>(&b01);
          *reinterpret_cast<uint32_t*>(&smem.u.epi_b16[warp_id][gid + 8][c_col]) =
              *reinterpret_cast<const uint32_t*>(&b23);
        }
        __syncwarp();

        if (gn_vec < N) {
#pragma unroll
          for (int ch = 0; ch < 2; ++ch) {
            int r_loc = (ch << 3) + r_sub;
            int slot = smem.s_slots[warp_m + mi * 16 + r_loc];
            if (slot >= 0) {
              *reinterpret_cast<uint4*>(out_bf16 + static_cast<int64_t>(slot) * N + gn_vec) =
                  *reinterpret_cast<const uint4*>(&smem.u.epi_b16[warp_id][r_loc][c_vec << 3]);
            }
          }
        }
        __syncwarp();
      }
    }
    return;
  }

#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    if (w_mi_mask & (1u << mi)) {
      int lm0 = warp_m + mi * 16 + gid;
      int lm1 = lm0 + 8;
      int slot0 = smem.s_slots[lm0];
      int slot1 = smem.s_slots[lm1];
      int ar0 = smem.s_arows[lm0];
      int ar1 = smem.s_arows[lm1];
      float st0 = (ar0 >= 0) ? s_tok[ar0] : 0.0f;
      float st1 = (ar1 >= 0) ? s_tok[ar1] : 0.0f;
      float tw0 = (slot0 >= 0 && topk_weights != nullptr) ? topk_weights[slot0] : 1.0f;
      float tw1 = (slot1 >= 0 && topk_weights != nullptr) ? topk_weights[slot1] : 1.0f;

#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        int gn0 = block_n + warp_n + (ni << 3) + (tid4 << 1);
        if (gn0 < N) {
          if (slot0 >= 0) {
            float v0 = tw0 * rs0[ni] * fmaf(-centre_eff, st0, acc_f[mi][ni][0]);
            float v1 = tw0 * rs1[ni] * fmaf(-centre_eff, st0, acc_f[mi][ni][1]);
            store_moe_pair_dyn(out_ptr, out_dtype_code, static_cast<int64_t>(slot0) * N + gn0, v0, v1);
          }
          if (slot1 >= 0) {
            float v2 = tw1 * rs0[ni] * fmaf(-centre_eff, st1, acc_f[mi][ni][2]);
            float v3 = tw1 * rs1[ni] * fmaf(-centre_eff, st1, acc_f[mi][ni][3]);
            store_moe_pair_dyn(out_ptr, out_dtype_code, static_cast<int64_t>(slot1) * N + gn0, v2, v3);
          }
        }
      }
    }
  }
}

template <int CodeId>
__global__ __launch_bounds__(256, (CodeId == FQ4P5 || CodeId == FQ5P5) ? 1 : 2)
void moe_packed_gemm_mma64x128_kernel(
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
    void* __restrict__ out_ptr,
    int out_dtype_code,
    int E,
    int N,
    int K,
    int num_kb,
    int k64_per_kb,
    int num_valid_slots,
    int a_row_div,
    int num_blocks_max,
    float unit) {
  using T = FitqCodeTraits<CodeId>;
  constexpr int kWPad = (T::kW <= 16) ? 16 : ((T::kW + 3) & ~3);

  int bid_n = static_cast<int>(blockIdx.x);
  int bid_m = static_cast<int>(blockIdx.y) + static_cast<int>(blockIdx.z) * 65535;
  if (bid_m >= num_blocks_max) return;
  if (bid_m * 64 >= num_tokens_post_padded[0]) return;

  int expert_id = expert_ids[bid_m];
  if (expert_id < 0 || expert_id >= E) return;
  if (expert_code_ids != nullptr && expert_code_ids[expert_id] != CodeId) return;

  constexpr int kBM = 64;
  constexpr int kBN = 128;

  __shared__ MoeMmaSmemV3<kWPad> smem;
  static_assert((sizeof(smem.u.pipe.A[0]) % 64u) == 0u &&
                    (sizeof(smem.u.pipe.A) % 64u) == 0u &&
                    (sizeof(smem.u.pipe.B[0]) % 64u) == 0u,
                "MoeMmaSmemV3 A/B stages must be 64B-aligned for ^32u XOR trick");

  int tid = threadIdx.x;   // 0..255
  int warp_id = tid >> 5;  // 0..7
  int lane = tid & 31;     // 0..31
  int gid = lane >> 2;     // 0..7
  int tid4 = lane & 3;     // 0..3

  if (tid < kBM) {
    int32_t slot = sorted_token_ids[bid_m * kBM + tid];
    bool ok = (slot >= 0 && slot < num_valid_slots);
    smem.s_slots[tid] = ok ? slot : -1;
    smem.s_arows[tid] = ok ? ((a_row_div > 1) ? (slot / a_row_div) : slot) : -1;
    unsigned bm = __ballot_sync(0xFFFFFFFFu, ok);
    if (tid == 0) {
      smem.s_mi_mask_lo = ((bm & 0xFFFFu) ? 1u : 0u) | ((bm & 0xFFFF0000u) ? 2u : 0u);
    } else if (tid == 32) {
      smem.s_mi_mask_hi = ((bm & 0xFFFFu) ? 1u : 0u) | ((bm & 0xFFFF0000u) ? 2u : 0u);
    }
  }
  __syncthreads();
  if ((smem.s_mi_mask_lo | smem.s_mi_mask_hi) == 0u) return;
  uint32_t w_mi_mask = ((warp_id >> 2) == 0) ? smem.s_mi_mask_lo : smem.s_mi_mask_hi;

  int block_n = bid_n * kBN;
  int nt_base = block_n >> 4;
  int num_nt = N >> 4;
  int warp_m = (warp_id >> 2) * 32;
  int warp_n = (warp_id & 3) * 32;

  int64_t num_kt = K >> 4;
  int64_t kt_stride = static_cast<int64_t>(num_nt) * T::kW;
  const uint32_t* exp_streams =
      (expert_stream_offsets != nullptr)
          ? (streams + expert_stream_offsets[expert_id])
          : (streams + static_cast<int64_t>(expert_id) * num_kt * kt_stride);
  const float* exp_srow = s_row + static_cast<int64_t>(expert_id) * N;

  int am = tid >> 2;
  int ac = tid & 3;
  int arow_cp = smem.s_arows[am];
  uint32_t a_cp_smem0 = static_cast<uint32_t>(
      __cvta_generic_to_shared(&smem.u.pipe.A[0][am][moe_swz16(am, ac)]));
  const int8_t* a_cp_gmem0 =
      (arow_cp >= 0) ? (a_i8 + static_cast<int64_t>(arow_cp) * K + (ac << 4)) : a_i8;
  int a_cp_bytes = (arow_cp >= 0) ? 16 : 0;

  int my_nt = nt_base + warp_id;
  bool nt_valid = (my_nt < num_nt);

  uint32_t a_ldm0[2];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    int a_r = warp_m + mi * 16 + (lane & 15);
    int c0 = lane >> 4;
    a_ldm0[mi] = static_cast<uint32_t>(
        __cvta_generic_to_shared(&smem.u.pipe.A[0][a_r][moe_swz16(a_r, c0)]));
  }
  uint32_t b_ldm0[2];
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    int b_r = warp_n + p * 16 + ((lane >> 4) << 3) + (lane & 7);
    int c_half = (lane >> 3) & 1;
    b_ldm0[p] = static_cast<uint32_t>(
        __cvta_generic_to_shared(&smem.u.pipe.B[0][b_r][moe_swz16(b_r, c_half)]));
  }

  int half_id = lane >> 4;
  int tile_r = lane & 15;
  int bn_row = (warp_id << 4) + tile_r;
  int b_swz_0 = moe_swz16(bn_row, half_id);
  int b_swz_1 = moe_swz16(bn_row, 2 + half_id);

  float acc_f[2][4][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      acc_f[mi][ni][0] = acc_f[mi][ni][1] = acc_f[mi][ni][2] = acc_f[mi][ni][3] = 0.0f;
    }

  mma64x128_v3_kloop<CodeId, kWPad, false>(
      smem, a_i8, scale, exp_streams, acc_f,
      a_cp_smem0, a_cp_gmem0, a_cp_bytes, a_ldm0, b_ldm0,
      warp_id, warp_m, lane, gid, half_id, tile_r, bn_row, b_swz_0, b_swz_1,
      my_nt, nt_valid, num_nt, num_kb, k64_per_kb, w_mi_mask);

  mma64x128_v3_epilogue<kWPad>(
      smem, acc_f, exp_srow, s_tok, topk_weights, out_ptr, out_dtype_code,
      block_n, warp_id, warp_m, warp_n, lane, gid, tid4, N, unit, T::kCentreEff, w_mi_mask);
}

template <int BandId>
constexpr int moe_mma64_band_min_blocks() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  return (BandId == BAND_HI3 || BandId == BAND_AUDIO3) ? 1 : 2;
#else
  return (BandId == BAND_HI3) ? 1 : 2;
#endif
}

template <int BandId>
__global__ __launch_bounds__(256, moe_mma64_band_min_blocks<BandId>())
void moe_packed_gemm_mma64x128_mixed_band_kernel(
    const int8_t* __restrict__ a_i8,
    const float* __restrict__ scale,
    const float* __restrict__ s_tok,
    const uint32_t* __restrict__ streams_flat,
    const int64_t* __restrict__ expert_stream_offsets,
    const int32_t* __restrict__ expert_code_ids,
    const float* __restrict__ s_row,
    const int32_t* __restrict__ sorted_token_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_tokens_post_padded,
    const float* __restrict__ topk_weights,
    void* __restrict__ out_ptr,
    int out_dtype_code,
    int E,
    int N,
    int K,
    int num_kb,
    int num_valid_slots,
    int a_row_div,
    int num_blocks_max,
    FitqCodeUnits units) {
  constexpr int kWPad = moe_band_max_wpad<BandId>();

  int bid_n = static_cast<int>(blockIdx.x);
  int bid_m = static_cast<int>(blockIdx.y) + static_cast<int>(blockIdx.z) * 65535;
  if (bid_m >= num_blocks_max) return;
  if (bid_m * 64 >= num_tokens_post_padded[0]) return;

  int expert_id = expert_ids[bid_m];
  if (expert_id < 0 || expert_id >= E) return;
  int cid = expert_code_ids[expert_id];
  if (cid < 0 || cid >= 15 || ((moe_band_mask<BandId>() & (1u << cid)) == 0u)) return;

  constexpr int kBM = 64;
  constexpr int kBN = 128;

  __shared__ MoeMmaSmemV3<kWPad> smem;
  int tid = threadIdx.x;   // 0..255
  int warp_id = tid >> 5;  // 0..7
  int lane = tid & 31;     // 0..31
  int gid = lane >> 2;     // 0..7
  int tid4 = lane & 3;     // 0..3

  if (tid < kBM) {
    int32_t slot = sorted_token_ids[bid_m * kBM + tid];
    bool ok = (slot >= 0 && slot < num_valid_slots);
    smem.s_slots[tid] = ok ? slot : -1;
    smem.s_arows[tid] = ok ? ((a_row_div > 1) ? (slot / a_row_div) : slot) : -1;
    unsigned bm = __ballot_sync(0xFFFFFFFFu, ok);
    if (tid == 0) {
      smem.s_mi_mask_lo = ((bm & 0xFFFFu) ? 1u : 0u) | ((bm & 0xFFFF0000u) ? 2u : 0u);
    } else if (tid == 32) {
      smem.s_mi_mask_hi = ((bm & 0xFFFFu) ? 1u : 0u) | ((bm & 0xFFFF0000u) ? 2u : 0u);
    }
  }
  __syncthreads();
  if ((smem.s_mi_mask_lo | smem.s_mi_mask_hi) == 0u) return;
  uint32_t w_mi_mask = ((warp_id >> 2) == 0) ? smem.s_mi_mask_lo : smem.s_mi_mask_hi;

  int block_n = bid_n * kBN;
  int nt_base = block_n >> 4;
  int num_nt = N >> 4;
  int warp_m = (warp_id >> 2) * 32;
  int warp_n = (warp_id & 3) * 32;

  const uint32_t* exp_streams = streams_flat + expert_stream_offsets[expert_id];
  const float* exp_srow = s_row + static_cast<int64_t>(expert_id) * N;

  int am = tid >> 2;
  int ac = tid & 3;
  int arow_cp = smem.s_arows[am];
  uint32_t a_cp_smem0 = static_cast<uint32_t>(
      __cvta_generic_to_shared(&smem.u.pipe.A[0][am][moe_swz16(am, ac)]));
  const int8_t* a_cp_gmem0 =
      (arow_cp >= 0) ? (a_i8 + static_cast<int64_t>(arow_cp) * K + (ac << 4)) : a_i8;
  int a_cp_bytes = (arow_cp >= 0) ? 16 : 0;

  int my_nt = nt_base + warp_id;
  bool nt_valid = (my_nt < num_nt);

  uint32_t a_ldm0[2];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    int a_r = warp_m + mi * 16 + (lane & 15);
    int c0 = lane >> 4;
    a_ldm0[mi] = static_cast<uint32_t>(
        __cvta_generic_to_shared(&smem.u.pipe.A[0][a_r][moe_swz16(a_r, c0)]));
  }
  uint32_t b_ldm0[2];
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    int b_r = warp_n + p * 16 + ((lane >> 4) << 3) + (lane & 7);
    int c_half = (lane >> 3) & 1;
    b_ldm0[p] = static_cast<uint32_t>(
        __cvta_generic_to_shared(&smem.u.pipe.B[0][b_r][moe_swz16(b_r, c_half)]));
  }

  int half_id = lane >> 4;
  int tile_r = lane & 15;
  int bn_row = (warp_id << 4) + tile_r;
  int b_swz_0 = moe_swz16(bn_row, half_id);
  int b_swz_1 = moe_swz16(bn_row, 2 + half_id);

  float acc_f[2][4][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      acc_f[mi][ni][0] = acc_f[mi][ni][1] = acc_f[mi][ni][2] = acc_f[mi][ni][3] = 0.0f;
    }

  float centre_eff = 0.0f;
  float code_unit = 0.0f;

#define FITQ_MMA64V3_CASE(CODE_ID)                                                    \
  case CODE_ID:                                                                       \
    centre_eff = FitqCodeTraits<CODE_ID>::kCentreEff;                                 \
    code_unit = units.u[CODE_ID];                                                     \
    mma64x128_v3_kloop<CODE_ID, kWPad, true>(                                         \
        smem, a_i8, scale, exp_streams, acc_f,                                        \
        a_cp_smem0, a_cp_gmem0, a_cp_bytes, a_ldm0, b_ldm0,                           \
        warp_id, warp_m, lane, gid, half_id, tile_r, bn_row, b_swz_0, b_swz_1,        \
        my_nt, nt_valid, num_nt, num_kb, 2, w_mi_mask);                               \
    break

  if constexpr (BandId == BAND_MID2) {
    switch (cid) {
      FITQ_MMA64V3_CASE(FQ2P5);
      FITQ_MMA64V3_CASE(FQ3);
      default: return;
    }
  } else if constexpr (BandId == BAND_MID3) {
    switch (cid) {
      FITQ_MMA64V3_CASE(FQ2P5);
      FITQ_MMA64V3_CASE(FQ3);
      FITQ_MMA64V3_CASE(FQ3P5);
      default: return;
    }
  } else if constexpr (BandId == BAND_CORE4) {
    switch (cid) {
      FITQ_MMA64V3_CASE(FQ2);
      FITQ_MMA64V3_CASE(FQ3);
      FITQ_MMA64V3_CASE(FQ3P5);
      FITQ_MMA64V3_CASE(FQ4);
      default: return;
    }
  } else if constexpr (BandId == BAND_HI3) {
    switch (cid) {
      FITQ_MMA64V3_CASE(FQ3P5);
      FITQ_MMA64V3_CASE(FQ4);
      FITQ_MMA64V3_CASE(FQ4P5);
      default: return;
    }
  } else {  // BAND_AUDIO3
    switch (cid) {
      FITQ_MMA64V3_CASE(FQ3);
      FITQ_MMA64V3_CASE(FQ4);
      FITQ_MMA64V3_CASE(FQ6);
      default: return;
    }
  }

#undef FITQ_MMA64V3_CASE

  mma64x128_v3_epilogue<kWPad>(
      smem, acc_f, exp_srow, s_tok, topk_weights, out_ptr, out_dtype_code,
      block_n, warp_id, warp_m, warp_n, lane, gid, tid4, N, code_unit, centre_eff, w_mi_mask);
}

// ============================================================================
// 2b. Small-M MoE INT8 Tensor Core MMA Kernel V4 (BM=16, BN=128, BK=128, 4W=128T):
//     Zero-smem.W Direct-LDG with 2-stage register prefetch, 1-stage warp-private k32
//     smem.B (moe_swz2 bank-conflict-free, 8,320 B SMEM -> guaranteed 5 CTAs/SM + max L1),
//     2-stage full-128T cp.async.cg BK=128 A (1 barrier/kb),
//     plus single-launch fused mixed-code bands with kFastB128 DCE.
// ============================================================================
struct alignas(128) MoeMma16SmemV4 {
  uint4 A[2][16][8];      // 4,096 B (offset 0, 128B aligned, BK=128 moe_swz8)
  uint4 B[4][32][2];      // 4,096 B (offset 4,096, 1-stage warp-private k32, moe_swz2)
  int32_t s_slots[16];    //    64 B
  int32_t s_arows[16];    //    64 B
};

static_assert(sizeof(MoeMma16SmemV4) == 8320u &&
                  (sizeof(MoeMma16SmemV4::A[0]) % 128u) == 0u,
              "MoeMma16SmemV4 must be 8,320 B with 128B-aligned A stages");

template <int CodeId, bool kFastB128 = false>
__device__ __forceinline__ void mma16x128_v4_kloop(
    MoeMma16SmemV4& smem,
    const int8_t* __restrict__ a_i8,
    const float* __restrict__ scale,
    const uint32_t* __restrict__ exp_streams,
    float acc_f[4][4],
    int tid,
    uint32_t a128_cp_smem0,
    const int8_t* a128_cp_gmem0,
    int a128_cp_bytes,
    uint32_t a_ldm0,
    const uint32_t b_ldm[2],
    int warp_id,
    int half_id,
    int tile_r,
    int b_swz,
    int nt_base,
    int num_nt,
    int K,
    int num_kb,
    int k64_per_kb,
    int ar0_row,
    int ar1_row) {
  using T = FitqCodeTraits<CodeId>;

  constexpr uint32_t kAStageBytes = static_cast<uint32_t>(sizeof(smem.A[0]));
  int total_k64 = num_kb * k64_per_kb;
  if (total_k64 <= 0) return;

  int my_nt[2] = {nt_base + (warp_id << 1), nt_base + (warp_id << 1) + 1};
  bool nt_valid[2] = {my_nt[0] < num_nt, my_nt[1] < num_nt};
  int64_t kt_stride = static_cast<int64_t>(num_nt) * T::kW;
  int64_t kt_stride2 = kt_stride << 1;
  const uint32_t* src_ptr[2] = {
      exp_streams + static_cast<int64_t>(half_id) * kt_stride + static_cast<int64_t>(my_nt[0]) * T::kW,
      exp_streams + static_cast<int64_t>(half_id) * kt_stride + static_cast<int64_t>(my_nt[1]) * T::kW,
  };

  auto issue_cp_async_A128 = [&](uint32_t a_stg_off, int kb_idx) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    int64_t a_delta = static_cast<int64_t>(kb_idx) << 7;
    const int8_t* src_a = (a128_cp_bytes != 0) ? (a128_cp_gmem0 + a_delta) : a_i8;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(a128_cp_smem0 + a_stg_off), "l"(src_a), "r"(a128_cp_bytes));
#else
    (void)a_stg_off; (void)kb_idx;
#endif
  };

  int32_t acc_i[4][4];
  FitqRawTile<CodeId> raw_cur[2]{};

  auto do_k32 = [&](bool prefetch_nxt, uint32_t a_addr, auto zero_tag) {
    constexpr bool kZero = decltype(zero_tag)::value;
    FitqRawTile<CodeId> raw_nxt[2]{};
    if (prefetch_nxt) {
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        if (nt_valid[p]) {
          raw_nxt[p] = load_raw_tile_ldg<CodeId, true>(src_ptr[p], tile_r);
          src_ptr[p] += kt_stride2;
        }
      }
    }

    // Hoist ldmatrix A before STS.128 to overlap ~25-cycle LDS latency with B decode.
    uint32_t ab[4];
    moe_ldmatrix_x4_addr(ab[0], ab[1], ab[2], ab[3], a_addr);

#pragma unroll
    for (int p = 0; p < 2; ++p) {
      uint4 out_b;
      if (nt_valid[p]) {
        uint32_t q4[4];
        decode_raw_tile_shfl<CodeId, true, 0xFFFFFFFFu>(raw_cur[p], tile_r, q4);
        out_b = make_uint4(q4[0], q4[1], q4[2], q4[3]);
      } else {
        out_b = make_uint4(0u, 0u, 0u, 0u);
      }
      smem.B[warp_id][(p << 4) + tile_r][b_swz] = out_b;
    }
    __syncwarp();

    uint32_t bf[2][4];
    moe_ldmatrix_x4_addr(bf[0][0], bf[0][1], bf[0][2], bf[0][3], b_ldm[0]);
    moe_ldmatrix_x4_addr(bf[1][0], bf[1][1], bf[1][2], bf[1][3], b_ldm[1]);
    __syncwarp();

#pragma unroll
    for (int p = 0; p < 2; ++p) {
      if constexpr (kZero) {
        moe_mma_m16n8k32_s8_zero(
            acc_i[2 * p + 0][0], acc_i[2 * p + 0][1],
            acc_i[2 * p + 0][2], acc_i[2 * p + 0][3],
            ab[0], ab[1], ab[2], ab[3], bf[p][0], bf[p][1]);
        moe_mma_m16n8k32_s8_zero(
            acc_i[2 * p + 1][0], acc_i[2 * p + 1][1],
            acc_i[2 * p + 1][2], acc_i[2 * p + 1][3],
            ab[0], ab[1], ab[2], ab[3], bf[p][2], bf[p][3]);
      } else {
        moe_mma_m16n8k32_s8(
            acc_i[2 * p + 0][0], acc_i[2 * p + 0][1],
            acc_i[2 * p + 0][2], acc_i[2 * p + 0][3],
            ab[0], ab[1], ab[2], ab[3], bf[p][0], bf[p][1]);
        moe_mma_m16n8k32_s8(
            acc_i[2 * p + 1][0], acc_i[2 * p + 1][1],
            acc_i[2 * p + 1][2], acc_i[2 * p + 1][3],
            ab[0], ab[1], ab[2], ab[3], bf[p][2], bf[p][3]);
      }
    }

    if (prefetch_nxt) {
      raw_cur[0] = raw_nxt[0];
      raw_cur[1] = raw_nxt[1];
    }
  };

  if (kFastB128 || k64_per_kb == 2) {
    // Standard Block-128 fast path: 2-stage BK=128 A (all 128T active, 1 __syncthreads()/kb).
    issue_cp_async_A128(0u, 0);
    moe_cp_async_commit();

#pragma unroll
    for (int p = 0; p < 2; ++p) {
      if (nt_valid[p]) {
        raw_cur[p] = load_raw_tile_ldg<CodeId, true>(src_ptr[p], tile_r);
        src_ptr[p] += kt_stride2;
      }
    }

    moe_cp_async_wait<0>();
    __syncthreads();

    if (num_kb > 1) {
      issue_cp_async_A128(kAStageBytes, 1);
      moe_cp_async_commit();
    }

    uint32_t a_cur_off = 0u;
    for (int kb = 0; kb < num_kb; ++kb) {
      uint32_t a_base = a_ldm0 + a_cur_off;
      do_k32(true, a_base, std::true_type{});
      do_k32(true, a_base ^ 32u, std::false_type{});
      float sc0 = (ar0_row >= 0) ? __ldg(scale + static_cast<int64_t>(ar0_row) * num_kb + kb) : 0.0f;
      float sc1 = (ar1_row >= 0) ? __ldg(scale + static_cast<int64_t>(ar1_row) * num_kb + kb) : 0.0f;
      do_k32(true, a_base ^ 64u, std::false_type{});
      do_k32(kb + 1 < num_kb, a_base ^ 96u, std::false_type{});

#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        acc_f[ni][0] = fmaf(static_cast<float>(acc_i[ni][0]), sc0, acc_f[ni][0]);
        acc_f[ni][1] = fmaf(static_cast<float>(acc_i[ni][1]), sc0, acc_f[ni][1]);
        acc_f[ni][2] = fmaf(static_cast<float>(acc_i[ni][2]), sc1, acc_f[ni][2]);
        acc_f[ni][3] = fmaf(static_cast<float>(acc_i[ni][3]), sc1, acc_f[ni][3]);
      }

      if (kb + 1 < num_kb) {
        moe_cp_async_wait<0>();
        __syncthreads();
        if (kb + 2 < num_kb) {
          issue_cp_async_A128(a_cur_off, kb + 2);
          moe_cp_async_commit();
        }
        a_cur_off ^= kAStageBytes;
      }
    }
  } else if constexpr (!kFastB128) {
    // General a8_block_size fallback (k64_per_kb != 2): loads BK=64 into cols 0..3 with moe_swz8.
    bool a_thread = (tid < 64);
    int am64 = tid >> 2;
    int ac64 = tid & 3;
    int arow64 = a_thread ? smem.s_arows[am64] : -1;
    uint32_t a64_smem0 = a_thread
        ? static_cast<uint32_t>(__cvta_generic_to_shared(&smem.A[0][am64][moe_swz8(am64, ac64)]))
        : 0u;
    const int8_t* a64_gmem0 =
        (arow64 >= 0) ? (a_i8 + static_cast<int64_t>(arow64) * K + (ac64 << 4)) : a_i8;
    int a64_bytes = (arow64 >= 0) ? 16 : 0;

    auto issue_cp_async_A64 = [&](uint32_t a_stg_off, int k64_idx) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
      if (a_thread) {
        int64_t a_delta = static_cast<int64_t>(k64_idx) << 6;
        const int8_t* src_a = (a64_bytes != 0) ? (a64_gmem0 + a_delta) : a_i8;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                     :: "r"(a64_smem0 + a_stg_off), "l"(src_a), "r"(a64_bytes));
      }
#else
      (void)a_stg_off; (void)k64_idx;
#endif
    };

    issue_cp_async_A64(0u, 0);
    moe_cp_async_commit();

#pragma unroll
    for (int p = 0; p < 2; ++p) {
      if (nt_valid[p]) {
        raw_cur[p] = load_raw_tile_ldg<CodeId, true>(src_ptr[p], tile_r);
        src_ptr[p] += kt_stride2;
      }
    }

    moe_cp_async_wait<0>();
    __syncthreads();

    if (total_k64 > 1) {
      issue_cp_async_A64(kAStageBytes, 1);
      moe_cp_async_commit();
    }

#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      acc_i[ni][0] = acc_i[ni][1] = acc_i[ni][2] = acc_i[ni][3] = 0;
    }
    int sub_k = 0;
    int kb = 0;
    uint32_t a_cur_off = 0u;

    for (int step = 0; step < total_k64; ++step) {
#pragma unroll 1
      for (int k_sub = 0; k_sub < 2; ++k_sub) {
        bool prefetch = (k_sub == 0) || (step + 1 < total_k64);
        uint32_t a_addr = (a_ldm0 + a_cur_off) ^ (k_sub ? 32u : 0u);
        do_k32(prefetch, a_addr, std::false_type{});
      }

      ++sub_k;
      if (sub_k == k64_per_kb) {
        float sc0 = (ar0_row >= 0) ? __ldg(scale + static_cast<int64_t>(ar0_row) * num_kb + kb) : 0.0f;
        float sc1 = (ar1_row >= 0) ? __ldg(scale + static_cast<int64_t>(ar1_row) * num_kb + kb) : 0.0f;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          acc_f[ni][0] = fmaf(static_cast<float>(acc_i[ni][0]), sc0, acc_f[ni][0]);
          acc_f[ni][1] = fmaf(static_cast<float>(acc_i[ni][1]), sc0, acc_f[ni][1]);
          acc_f[ni][2] = fmaf(static_cast<float>(acc_i[ni][2]), sc1, acc_f[ni][2]);
          acc_f[ni][3] = fmaf(static_cast<float>(acc_i[ni][3]), sc1, acc_f[ni][3]);
          acc_i[ni][0] = acc_i[ni][1] = acc_i[ni][2] = acc_i[ni][3] = 0;
        }
        sub_k = 0;
        ++kb;
      }

      if (step + 1 < total_k64) {
        moe_cp_async_wait<0>();
        __syncthreads();
        if (step + 2 < total_k64) {
          issue_cp_async_A64(a_cur_off, step + 2);
          moe_cp_async_commit();
        }
        a_cur_off ^= kAStageBytes;
      }
    }
  }
}

__device__ __forceinline__ void mma16x128_v4_epilogue(
    const MoeMma16SmemV4& smem,
    const float acc_f[4][4],
    const float* __restrict__ exp_srow,
    const float* __restrict__ s_tok,
    const float* __restrict__ topk_weights,
    void* __restrict__ out_ptr,
    int out_dtype_code,
    int block_n,
    int warp_n,
    int gid,
    int tid4,
    int ar0_row,
    int ar1_row,
    int N,
    float unit,
    float centre_eff) {
  float rs0[4], rs1[4];
#pragma unroll
  for (int ni = 0; ni < 4; ++ni) {
    int gn0 = block_n + warp_n + (ni << 3) + (tid4 << 1);
    if (gn0 < N) {
      float2 sr2 = *reinterpret_cast<const float2*>(exp_srow + gn0);
      rs0[ni] = sr2.x * unit;
      rs1[ni] = sr2.y * unit;
    } else {
      rs0[ni] = 0.0f;
      rs1[ni] = 0.0f;
    }
  }

  int slot0 = smem.s_slots[gid];
  int slot1 = smem.s_slots[gid + 8];
  float st0 = (ar0_row >= 0) ? s_tok[ar0_row] : 0.0f;
  float st1 = (ar1_row >= 0) ? s_tok[ar1_row] : 0.0f;
  float tw0 = (slot0 >= 0 && topk_weights != nullptr) ? topk_weights[slot0] : 1.0f;
  float tw1 = (slot1 >= 0 && topk_weights != nullptr) ? topk_weights[slot1] : 1.0f;

#pragma unroll
  for (int ni = 0; ni < 4; ++ni) {
    int gn0 = block_n + warp_n + (ni << 3) + (tid4 << 1);
    if (gn0 < N) {
      if (slot0 >= 0) {
        float v0 = tw0 * rs0[ni] * fmaf(-centre_eff, st0, acc_f[ni][0]);
        float v1 = tw0 * rs1[ni] * fmaf(-centre_eff, st0, acc_f[ni][1]);
        store_moe_pair_dyn(out_ptr, out_dtype_code, static_cast<int64_t>(slot0) * N + gn0, v0, v1);
      }
      if (slot1 >= 0) {
        float v2 = tw1 * rs0[ni] * fmaf(-centre_eff, st1, acc_f[ni][2]);
        float v3 = tw1 * rs1[ni] * fmaf(-centre_eff, st1, acc_f[ni][3]);
        store_moe_pair_dyn(out_ptr, out_dtype_code, static_cast<int64_t>(slot1) * N + gn0, v2, v3);
      }
    }
  }
}

template <int CodeId>
__global__ __launch_bounds__(128, (CodeId == FQ5P5) ? 2 : ((CodeId == FQ5) ? 4 : 5))
void moe_packed_gemm_mma16x128_kernel(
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
    void* __restrict__ out_ptr,
    int out_dtype_code,
    int E,
    int N,
    int K,
    int num_kb,
    int k64_per_kb,
    int num_valid_slots,
    int a_row_div,
    int num_blocks_max,
    float unit,
    int min_valid_slots,
    const int32_t* __restrict__ block_map = nullptr,
    const int32_t* __restrict__ num_mapped_blocks = nullptr) {
  using T = FitqCodeTraits<CodeId>;

  int bid_n = static_cast<int>(blockIdx.x);
  int bid_idx = static_cast<int>(blockIdx.y) + static_cast<int>(blockIdx.z) * 65535;
  if (bid_idx >= num_blocks_max) return;

  int bid_m;
  if (block_map != nullptr) {
    if (bid_idx >= num_mapped_blocks[0]) return;
    bid_m = block_map[bid_idx];
  } else {
    bid_m = bid_idx;
    if (bid_m * 16 >= num_tokens_post_padded[0]) return;
  }
  int expert_id = expert_ids[bid_m];
  if (expert_id < 0 || expert_id >= E) return;
  if (expert_code_ids != nullptr && expert_code_ids[expert_id] != CodeId) return;

  constexpr int kBM = 16;
  constexpr int kBN = 128;

  __shared__ MoeMma16SmemV4 smem;
  __shared__ int s_valid_cnt;

  int tid = threadIdx.x;   // 0..127
  int warp_id = tid >> 5;  // 0..3
  int lane = tid & 31;     // 0..31
  int gid = lane >> 2;     // 0..7
  int tid4 = lane & 3;     // 0..3

  if (tid < kBM) {
    int32_t slot = sorted_token_ids[bid_m * kBM + tid];
    bool ok = (slot >= 0 && slot < num_valid_slots);
    unsigned mask = __ballot_sync(0x0000FFFFu, ok);
    int vcnt = __popc(mask);
    if (tid == 0) s_valid_cnt = vcnt;
    if (vcnt >= min_valid_slots) {
      smem.s_slots[tid] = ok ? slot : -1;
      smem.s_arows[tid] = ok ? ((a_row_div > 1) ? (slot / a_row_div) : slot) : -1;
    }
  }
  __syncthreads();
  if (s_valid_cnt < min_valid_slots) return;

  int block_n = bid_n * kBN;
  int nt_base = block_n >> 4;
  int num_nt = N >> 4;
  int warp_n = warp_id * 32;

  int64_t num_kt = K >> 4;
  int64_t kt_stride = static_cast<int64_t>(num_nt) * T::kW;
  const uint32_t* exp_streams =
      (expert_stream_offsets != nullptr)
          ? (streams + expert_stream_offsets[expert_id])
          : (streams + static_cast<int64_t>(expert_id) * num_kt * kt_stride);
  const float* exp_srow = s_row + static_cast<int64_t>(expert_id) * N;

  int am = tid >> 3;
  int ac = tid & 7;
  int arow_cp = smem.s_arows[am];
  uint32_t a128_cp_smem0 =
      static_cast<uint32_t>(__cvta_generic_to_shared(&smem.A[0][am][moe_swz8(am, ac)]));
  const int8_t* a128_cp_gmem0 =
      (arow_cp >= 0) ? (a_i8 + static_cast<int64_t>(arow_cp) * K + (ac << 4)) : a_i8;
  int a128_cp_bytes = (arow_cp >= 0) ? 16 : 0;

  int a_r = lane & 15;
  int a_c0 = lane >> 4;
  uint32_t a_ldm0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.A[0][a_r][moe_swz8(a_r, a_c0)]));
  uint32_t b_ldm[2];
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    int b_r = (p << 4) + ((lane >> 4) << 3) + (lane & 7);
    int c_half = (lane >> 3) & 1;
    b_ldm[p] = static_cast<uint32_t>(
        __cvta_generic_to_shared(&smem.B[warp_id][b_r][moe_swz2(b_r, c_half)]));
  }

  int half_id = lane >> 4;
  int tile_r = lane & 15;
  int b_swz = moe_swz2(tile_r, half_id);
  int ar0_row = smem.s_arows[gid];
  int ar1_row = smem.s_arows[gid + 8];

  float acc_f[4][4];
#pragma unroll
  for (int ni = 0; ni < 4; ++ni) {
    acc_f[ni][0] = acc_f[ni][1] = acc_f[ni][2] = acc_f[ni][3] = 0.0f;
  }

  mma16x128_v4_kloop<CodeId, false>(
      smem, a_i8, scale, exp_streams, acc_f,
      tid, a128_cp_smem0, a128_cp_gmem0, a128_cp_bytes, a_ldm0, b_ldm,
      warp_id, half_id, tile_r, b_swz, nt_base, num_nt,
      K, num_kb, k64_per_kb, ar0_row, ar1_row);

  mma16x128_v4_epilogue(
      smem, acc_f, exp_srow, s_tok, topk_weights, out_ptr, out_dtype_code,
      block_n, warp_n, gid, tid4, ar0_row, ar1_row, N, unit, T::kCentreEff);
}

template <int BandId>
__global__ __launch_bounds__(128, (BandId == BAND_MID2) ? 5 : 4)
void moe_packed_gemm_mma16x128_mixed_band_kernel(
    const int8_t* __restrict__ a_i8,
    const float* __restrict__ scale,
    const float* __restrict__ s_tok,
    const uint32_t* __restrict__ streams_flat,
    const int64_t* __restrict__ expert_stream_offsets,
    const int32_t* __restrict__ expert_code_ids,
    const float* __restrict__ s_row,
    const int32_t* __restrict__ sorted_token_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_tokens_post_padded,
    const float* __restrict__ topk_weights,
    void* __restrict__ out_ptr,
    int out_dtype_code,
    int E,
    int N,
    int K,
    int num_kb,
    int k64_per_kb,
    int num_valid_slots,
    int a_row_div,
    int num_blocks_max,
    FitqCodeUnits units,
    int min_valid_slots,
    const int32_t* __restrict__ block_map = nullptr,
    const int32_t* __restrict__ num_mapped_blocks = nullptr) {
  int bid_n = static_cast<int>(blockIdx.x);
  int bid_idx = static_cast<int>(blockIdx.y) + static_cast<int>(blockIdx.z) * 65535;
  if (bid_idx >= num_blocks_max) return;

  int bid_m;
  if (block_map != nullptr) {
    if (bid_idx >= num_mapped_blocks[0]) return;
    bid_m = block_map[bid_idx];
  } else {
    bid_m = bid_idx;
    if (bid_m * 16 >= num_tokens_post_padded[0]) return;
  }
  int expert_id = expert_ids[bid_m];
  if (expert_id < 0 || expert_id >= E) return;

  int cid = expert_code_ids[expert_id];
  if (cid < 0 || cid >= 15 || ((moe_band_mask<BandId>() & (1u << cid)) == 0u)) return;

  constexpr int kBM = 16;
  constexpr int kBN = 128;

  __shared__ MoeMma16SmemV4 smem;
  __shared__ int s_valid_cnt;

  int tid = threadIdx.x;   // 0..127
  int warp_id = tid >> 5;  // 0..3
  int lane = tid & 31;     // 0..31
  int gid = lane >> 2;     // 0..7
  int tid4 = lane & 3;     // 0..3

  if (tid < kBM) {
    int32_t slot = sorted_token_ids[bid_m * kBM + tid];
    bool ok = (slot >= 0 && slot < num_valid_slots);
    unsigned mask = __ballot_sync(0x0000FFFFu, ok);
    int vcnt = __popc(mask);
    if (tid == 0) s_valid_cnt = vcnt;
    if (vcnt >= min_valid_slots) {
      smem.s_slots[tid] = ok ? slot : -1;
      smem.s_arows[tid] = ok ? ((a_row_div > 1) ? (slot / a_row_div) : slot) : -1;
    }
  }
  __syncthreads();
  if (s_valid_cnt < min_valid_slots) return;

  int block_n = bid_n * kBN;
  int nt_base = block_n >> 4;
  int num_nt = N >> 4;
  int warp_n = warp_id * 32;

  const uint32_t* exp_streams = streams_flat + expert_stream_offsets[expert_id];
  const float* exp_srow = s_row + static_cast<int64_t>(expert_id) * N;

  int am = tid >> 3;
  int ac = tid & 7;
  int arow_cp = smem.s_arows[am];
  uint32_t a128_cp_smem0 =
      static_cast<uint32_t>(__cvta_generic_to_shared(&smem.A[0][am][moe_swz8(am, ac)]));
  const int8_t* a128_cp_gmem0 =
      (arow_cp >= 0) ? (a_i8 + static_cast<int64_t>(arow_cp) * K + (ac << 4)) : a_i8;
  int a128_cp_bytes = (arow_cp >= 0) ? 16 : 0;

  int a_r = lane & 15;
  int a_c0 = lane >> 4;
  uint32_t a_ldm0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.A[0][a_r][moe_swz8(a_r, a_c0)]));
  uint32_t b_ldm[2];
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    int b_r = (p << 4) + ((lane >> 4) << 3) + (lane & 7);
    int c_half = (lane >> 3) & 1;
    b_ldm[p] = static_cast<uint32_t>(
        __cvta_generic_to_shared(&smem.B[warp_id][b_r][moe_swz2(b_r, c_half)]));
  }

  int half_id = lane >> 4;
  int tile_r = lane & 15;
  int b_swz = moe_swz2(tile_r, half_id);
  int ar0_row = smem.s_arows[gid];
  int ar1_row = smem.s_arows[gid + 8];

  float acc_f[4][4];
#pragma unroll
  for (int ni = 0; ni < 4; ++ni) {
    acc_f[ni][0] = acc_f[ni][1] = acc_f[ni][2] = acc_f[ni][3] = 0.0f;
  }

  float centre_eff = 0.0f;
  float code_unit = 0.0f;

#define FITQ_MMA16_CASE(CODE_ID)                                                    \
  case CODE_ID:                                                                     \
    centre_eff = FitqCodeTraits<CODE_ID>::kCentreEff;                               \
    code_unit = units.u[CODE_ID];                                                   \
    mma16x128_v4_kloop<CODE_ID, true>(                                              \
        smem, a_i8, scale, exp_streams, acc_f,                                      \
        tid, a128_cp_smem0, a128_cp_gmem0, a128_cp_bytes, a_ldm0, b_ldm,            \
        warp_id, half_id, tile_r, b_swz, nt_base, num_nt,                           \
        K, num_kb, k64_per_kb, ar0_row, ar1_row);                                   \
    break

  if constexpr (BandId == BAND_MID2) {
    switch (cid) {
      FITQ_MMA16_CASE(FQ2P5);
      FITQ_MMA16_CASE(FQ3);
      default: return;
    }
  } else if constexpr (BandId == BAND_MID3) {
    switch (cid) {
      FITQ_MMA16_CASE(FQ2P5);
      FITQ_MMA16_CASE(FQ3);
      FITQ_MMA16_CASE(FQ3P5);
      default: return;
    }
  } else if constexpr (BandId == BAND_CORE4) {
    switch (cid) {
      FITQ_MMA16_CASE(FQ2);
      FITQ_MMA16_CASE(FQ3);
      FITQ_MMA16_CASE(FQ3P5);
      FITQ_MMA16_CASE(FQ4);
      default: return;
    }
  } else if constexpr (BandId == BAND_HI3) {
    switch (cid) {
      FITQ_MMA16_CASE(FQ3P5);
      FITQ_MMA16_CASE(FQ4);
      FITQ_MMA16_CASE(FQ4P5);
      default: return;
    }
  } else {  // BAND_AUDIO3
    switch (cid) {
      FITQ_MMA16_CASE(FQ3);
      FITQ_MMA16_CASE(FQ4);
      FITQ_MMA16_CASE(FQ6);
      default: return;
    }
  }

#undef FITQ_MMA16_CASE

  mma16x128_v4_epilogue(
      smem, acc_f, exp_srow, s_tok, topk_weights, out_ptr, out_dtype_code,
      block_n, warp_n, gid, tid4, ar0_row, ar1_row, N, code_unit, centre_eff);
}

// ============================================================================
// 2c. Barrier-Free Split-4 Small-M MoE INT8 MMA Kernel (BM=16, BN=32, BK=64, 4W=128T):
//     Each of the 4 warps owns its own K-slice [kb_start, kb_end) and warp-private
//     2-stage A[warp_id][2][16][4] + B[warp_id][32][2] -> ZERO __syncthreads() in K-loop!
//     In the union epilogue, red[warp_id] overlays ONLY pipe.A[warp_id] (100% disjoint
//     across warps), requiring a single __syncthreads() before 4-warp parallel reduction.
//     Gives 4x finer wave granularity (72 CTAs/exp on W13) eliminating tail-wave cliffs.
// ============================================================================
struct alignas(128) MoeMma16x32Split4Smem {
  union {
    struct {
      uint4 A[4][2][16][4];  // 8,192 B (offset 0, 2,048 B/warp, 64B-aligned stages)
      uint4 B[4][32][2];     // 4,096 B (offset 8,192, warp-private k32, moe_swz2)
    } pipe;
    float red[4][4][4][32];  // 8,192 B ([warp_id][ni][q][lane], exact 2,048 B/warp overlay!)
  } u;
  int32_t s_slots[16];       //    64 B
  int32_t s_arows[16];       //    64 B
};

static_assert(sizeof(MoeMma16x32Split4Smem) == 12416u &&
                  sizeof(MoeMma16x32Split4Smem::u.pipe.A[0]) == sizeof(MoeMma16x32Split4Smem::u.red[0]) &&
                  (sizeof(MoeMma16x32Split4Smem::u.pipe.A[0][0]) % 64u) == 0u,
              "MoeMma16x32Split4Smem invariant violated");

bool use_mma16x32_split4(
    int64_t K, int num_kb, int k64_per_kb, int64_t grid_blocks, int sm_count,
    bool has_compacted = false, int64_t dense_grid_blocks = 0) {
  int64_t max_blocks = has_compacted ? 512 : (static_cast<int64_t>(sm_count) * 3);
  if (k64_per_kb != 2 || grid_blocks > max_blocks) return false;
  if (num_kb >= 4 && K >= 2048) return true;
  if (has_compacted && num_kb >= 8 && K >= 1024 && dense_grid_blocks <= 32) return true;
  return false;
}

bool use_moe_hybrid16(
    int num_kb, int k64_per_kb, int64_t grid_blocks, int sm_count,
    bool has_compacted = false) {
  int64_t max_blocks = has_compacted ? 512 : (static_cast<int64_t>(sm_count) * 3);
  return (k64_per_kb == 2) && (num_kb >= 1) && (grid_blocks <= max_blocks);
}

template <int CodeId>
__device__ __forceinline__ void mma16x32_split4_kloop(
    MoeMma16x32Split4Smem& smem,
    const int8_t* __restrict__ a_i8,
    const float* __restrict__ scale,
    const uint32_t* __restrict__ exp_streams,
    float acc_f[4][4],
    uint32_t a_cp_smem0,
    const int8_t* a_cp_gmem0,
    const int8_t* a_cp_gmem1,
    int a_cp_bytes0,
    int a_cp_bytes1,
    uint32_t a_ldm0,
    const uint32_t b_ldm[2],
    int warp_id,
    int half_id,
    int tile_r,
    int b_swz,
    int nt_base,
    int num_nt,
    int num_kb,
    int ar0_row,
    int ar1_row) {
  using T = FitqCodeTraits<CodeId>;

  constexpr uint32_t kAStageBytes = static_cast<uint32_t>(sizeof(smem.u.pipe.A[0][0]));
  int kb_start = (warp_id * num_kb) >> 2;
  int kb_end = ((warp_id + 1) * num_kb) >> 2;
  if (kb_start >= kb_end) return;

  int my_nt[2] = {nt_base, nt_base + 1};
  bool nt_valid[2] = {my_nt[0] < num_nt, my_nt[1] < num_nt};
  int64_t kt_stride = static_cast<int64_t>(num_nt) * T::kW;
  int64_t kt_stride2 = kt_stride << 1;
  int kt_start = kb_start << 3;
  const uint32_t* src_ptr[2] = {
      exp_streams + static_cast<int64_t>(kt_start + half_id) * kt_stride + static_cast<int64_t>(my_nt[0]) * T::kW,
      exp_streams + static_cast<int64_t>(kt_start + half_id) * kt_stride + static_cast<int64_t>(my_nt[1]) * T::kW,
  };

  // Every lane loads 2 16B chunks (rows gid and gid+8; moe_swz16(gid+8, ac) == moe_swz16(gid, ac) -> +512B!).
  auto issue_cp_async_A = [&](uint32_t a_stg_off, int k64_idx) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    int64_t a_delta = static_cast<int64_t>(k64_idx) << 6;
    const int8_t* s0 = (a_cp_bytes0 != 0) ? (a_cp_gmem0 + a_delta) : a_i8;
    const int8_t* s1 = (a_cp_bytes1 != 0) ? (a_cp_gmem1 + a_delta) : a_i8;
    uint32_t d0 = a_cp_smem0 + a_stg_off;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(d0), "l"(s0), "r"(a_cp_bytes0));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(d0 + 512u), "l"(s1), "r"(a_cp_bytes1));
#else
    (void)a_stg_off; (void)k64_idx;
#endif
  };

  issue_cp_async_A(0u, kb_start << 1);
  moe_cp_async_commit();

  FitqRawTile<CodeId> raw_cur[2]{};
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    if (nt_valid[p]) {
      raw_cur[p] = load_raw_tile_ldg<CodeId, true>(src_ptr[p], tile_r);
      src_ptr[p] += kt_stride2;
    }
  }

  moe_cp_async_wait<0>();
  __syncwarp();

  issue_cp_async_A(kAStageBytes, (kb_start << 1) + 1);
  moe_cp_async_commit();

  int32_t acc_i[4][4];

  auto do_k32 = [&](bool prefetch_nxt, uint32_t a_addr, auto zero_tag) {
    constexpr bool kZero = decltype(zero_tag)::value;
    FitqRawTile<CodeId> raw_nxt[2]{};
    if (prefetch_nxt) {
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        if (nt_valid[p]) {
          raw_nxt[p] = load_raw_tile_ldg<CodeId, true>(src_ptr[p], tile_r);
          src_ptr[p] += kt_stride2;
        }
      }
    }

#pragma unroll
    for (int p = 0; p < 2; ++p) {
      uint4 out_b;
      if (nt_valid[p]) {
        uint32_t q4[4];
        decode_raw_tile_shfl<CodeId, true, 0xFFFFFFFFu>(raw_cur[p], tile_r, q4);
        out_b = make_uint4(q4[0], q4[1], q4[2], q4[3]);
      } else {
        out_b = make_uint4(0u, 0u, 0u, 0u);
      }
      smem.u.pipe.B[warp_id][(p << 4) + tile_r][b_swz] = out_b;
    }
    __syncwarp();

    uint32_t bf[2][4];
    moe_ldmatrix_x4_addr(bf[0][0], bf[0][1], bf[0][2], bf[0][3], b_ldm[0]);
    moe_ldmatrix_x4_addr(bf[1][0], bf[1][1], bf[1][2], bf[1][3], b_ldm[1]);
    __syncwarp();
    uint32_t ab[4];
    moe_ldmatrix_x4_addr(ab[0], ab[1], ab[2], ab[3], a_addr);

#pragma unroll
    for (int p = 0; p < 2; ++p) {
      if constexpr (kZero) {
        moe_mma_m16n8k32_s8_zero(
            acc_i[2 * p + 0][0], acc_i[2 * p + 0][1],
            acc_i[2 * p + 0][2], acc_i[2 * p + 0][3],
            ab[0], ab[1], ab[2], ab[3], bf[p][0], bf[p][1]);
        moe_mma_m16n8k32_s8_zero(
            acc_i[2 * p + 1][0], acc_i[2 * p + 1][1],
            acc_i[2 * p + 1][2], acc_i[2 * p + 1][3],
            ab[0], ab[1], ab[2], ab[3], bf[p][2], bf[p][3]);
      } else {
        moe_mma_m16n8k32_s8(
            acc_i[2 * p + 0][0], acc_i[2 * p + 0][1],
            acc_i[2 * p + 0][2], acc_i[2 * p + 0][3],
            ab[0], ab[1], ab[2], ab[3], bf[p][0], bf[p][1]);
        moe_mma_m16n8k32_s8(
            acc_i[2 * p + 1][0], acc_i[2 * p + 1][1],
            acc_i[2 * p + 1][2], acc_i[2 * p + 1][3],
            ab[0], ab[1], ab[2], ab[3], bf[p][2], bf[p][3]);
      }
    }

    if (prefetch_nxt) {
      raw_cur[0] = raw_nxt[0];
      raw_cur[1] = raw_nxt[1];
    }
  };

  for (int kb = kb_start; kb < kb_end; ++kb) {
    int step0 = kb << 1;

    do_k32(true, a_ldm0, std::true_type{});
    do_k32(true, a_ldm0 ^ 32u, std::false_type{});

    moe_cp_async_wait<0>();
    __syncwarp();
    if (kb + 1 < kb_end) {
      issue_cp_async_A(0u, step0 + 2);
      moe_cp_async_commit();
    }

    float sc0 = (ar0_row >= 0) ? __ldg(scale + static_cast<int64_t>(ar0_row) * num_kb + kb) : 0.0f;
    float sc1 = (ar1_row >= 0) ? __ldg(scale + static_cast<int64_t>(ar1_row) * num_kb + kb) : 0.0f;

    do_k32(true, a_ldm0 + kAStageBytes, std::false_type{});
    do_k32(kb + 1 < kb_end, (a_ldm0 + kAStageBytes) ^ 32u, std::false_type{});

#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      acc_f[ni][0] = fmaf(static_cast<float>(acc_i[ni][0]), sc0, acc_f[ni][0]);
      acc_f[ni][1] = fmaf(static_cast<float>(acc_i[ni][1]), sc0, acc_f[ni][1]);
      acc_f[ni][2] = fmaf(static_cast<float>(acc_i[ni][2]), sc1, acc_f[ni][2]);
      acc_f[ni][3] = fmaf(static_cast<float>(acc_i[ni][3]), sc1, acc_f[ni][3]);
    }

    if (kb + 1 < kb_end) {
      moe_cp_async_wait<0>();
      __syncwarp();
      issue_cp_async_A(kAStageBytes, step0 + 3);
      moe_cp_async_commit();
    }
  }
}

__device__ __forceinline__ void mma16x32_split4_epilogue(
    MoeMma16x32Split4Smem& smem,
    const float acc_f[4][4],
    const float* __restrict__ exp_srow,
    const float* __restrict__ s_tok,
    const float* __restrict__ topk_weights,
    void* __restrict__ out_ptr,
    int out_dtype_code,
    int block_n,
    int warp_id,
    int lane,
    int gid,
    int tid4,
    int ar0_row,
    int ar1_row,
    int N,
    float unit,
    float centre_eff) {
  // u.red[warp_id] overlays ONLY u.pipe.A[warp_id] (already consumed by this warp).
  __syncwarp();
#pragma unroll
  for (int ni = 0; ni < 4; ++ni) {
    smem.u.red[warp_id][ni][0][lane] = acc_f[ni][0];
    smem.u.red[warp_id][ni][1][lane] = acc_f[ni][1];
    smem.u.red[warp_id][ni][2][lane] = acc_f[ni][2];
    smem.u.red[warp_id][ni][3][lane] = acc_f[ni][3];
  }
  __syncthreads();

  int ni = warp_id;
  int gn0 = block_n + (ni << 3) + (tid4 << 1);
  if (gn0 < N) {
    float2 sr2 = *reinterpret_cast<const float2*>(exp_srow + gn0);
    float rs0 = sr2.x * unit;
    float rs1 = sr2.y * unit;

    float sum0 = smem.u.red[0][ni][0][lane] + smem.u.red[1][ni][0][lane]
               + smem.u.red[2][ni][0][lane] + smem.u.red[3][ni][0][lane];
    float sum1 = smem.u.red[0][ni][1][lane] + smem.u.red[1][ni][1][lane]
               + smem.u.red[2][ni][1][lane] + smem.u.red[3][ni][1][lane];
    float sum2 = smem.u.red[0][ni][2][lane] + smem.u.red[1][ni][2][lane]
               + smem.u.red[2][ni][2][lane] + smem.u.red[3][ni][2][lane];
    float sum3 = smem.u.red[0][ni][3][lane] + smem.u.red[1][ni][3][lane]
               + smem.u.red[2][ni][3][lane] + smem.u.red[3][ni][3][lane];

    int slot0 = smem.s_slots[gid];
    int slot1 = smem.s_slots[gid + 8];
    if (slot0 >= 0) {
      float st0 = s_tok[ar0_row];
      float tw0 = (topk_weights != nullptr) ? topk_weights[slot0] : 1.0f;
      float v0 = tw0 * rs0 * fmaf(-centre_eff, st0, sum0);
      float v1 = tw0 * rs1 * fmaf(-centre_eff, st0, sum1);
      store_moe_pair_dyn(out_ptr, out_dtype_code, static_cast<int64_t>(slot0) * N + gn0, v0, v1);
    }
    if (slot1 >= 0) {
      float st1 = s_tok[ar1_row];
      float tw1 = (topk_weights != nullptr) ? topk_weights[slot1] : 1.0f;
      float v2 = tw1 * rs0 * fmaf(-centre_eff, st1, sum2);
      float v3 = tw1 * rs1 * fmaf(-centre_eff, st1, sum3);
      store_moe_pair_dyn(out_ptr, out_dtype_code, static_cast<int64_t>(slot1) * N + gn0, v2, v3);
    }
  }
}

template <int CodeId>
__global__ __launch_bounds__(128, (CodeId == FQ5P5) ? 2 : 5)
void moe_packed_gemm_mma16x32_split4_kernel(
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
    void* __restrict__ out_ptr,
    int out_dtype_code,
    int E,
    int N,
    int K,
    int num_kb,
    int num_valid_slots,
    int a_row_div,
    int num_blocks_max,
    float unit,
    int min_valid_slots,
    const int32_t* __restrict__ block_map = nullptr,
    const int32_t* __restrict__ num_mapped_blocks = nullptr) {
  using T = FitqCodeTraits<CodeId>;

  int bid_n = static_cast<int>(blockIdx.x);
  int bid_idx = static_cast<int>(blockIdx.y) + static_cast<int>(blockIdx.z) * 65535;
  if (bid_idx >= num_blocks_max) return;

  int bid_m;
  if (block_map != nullptr) {
    if (bid_idx >= num_mapped_blocks[0]) return;
    bid_m = block_map[bid_idx];
  } else {
    bid_m = bid_idx;
    if (bid_m * 16 >= num_tokens_post_padded[0]) return;
  }
  int expert_id = expert_ids[bid_m];
  if (expert_id < 0 || expert_id >= E) return;
  if (expert_code_ids != nullptr && expert_code_ids[expert_id] != CodeId) return;

  __shared__ MoeMma16x32Split4Smem smem;
  __shared__ int s_valid_cnt;

  int tid = threadIdx.x;
  int warp_id = tid >> 5;
  int lane = tid & 31;
  int gid = lane >> 2;
  int tid4 = lane & 3;

  if (tid < 16) {
    int32_t slot = sorted_token_ids[bid_m * 16 + tid];
    bool ok = (slot >= 0 && slot < num_valid_slots);
    unsigned mask = __ballot_sync(0x0000FFFFu, ok);
    int vcnt = __popc(mask);
    if (tid == 0) s_valid_cnt = vcnt;
    if (vcnt >= min_valid_slots) {
      smem.s_slots[tid] = ok ? slot : -1;
      smem.s_arows[tid] = ok ? ((a_row_div > 1) ? (slot / a_row_div) : slot) : -1;
    }
  }
  __syncthreads();
  if (s_valid_cnt < min_valid_slots) return;

  int block_n = bid_n * 32;
  int nt_base = bid_n << 1;
  int num_nt = N >> 4;

  int64_t num_kt = K >> 4;
  int64_t kt_stride = static_cast<int64_t>(num_nt) * T::kW;
  const uint32_t* exp_streams =
      (expert_stream_offsets != nullptr)
          ? (streams + expert_stream_offsets[expert_id])
          : (streams + static_cast<int64_t>(expert_id) * num_kt * kt_stride);
  const float* exp_srow = s_row + static_cast<int64_t>(expert_id) * N;

  int ar0_row = smem.s_arows[gid];
  int ar1_row = smem.s_arows[gid + 8];
  uint32_t a_cp_smem0 = static_cast<uint32_t>(
      __cvta_generic_to_shared(&smem.u.pipe.A[warp_id][0][gid][moe_swz16(gid, tid4)]));
  const int8_t* a_cp_gmem0 =
      (ar0_row >= 0) ? (a_i8 + static_cast<int64_t>(ar0_row) * K + (tid4 << 4)) : a_i8;
  const int8_t* a_cp_gmem1 =
      (ar1_row >= 0) ? (a_i8 + static_cast<int64_t>(ar1_row) * K + (tid4 << 4)) : a_i8;
  int a_cp_bytes0 = (ar0_row >= 0) ? 16 : 0;
  int a_cp_bytes1 = (ar1_row >= 0) ? 16 : 0;

  int a_r = lane & 15;
  int a_c0 = lane >> 4;
  uint32_t a_ldm0 = static_cast<uint32_t>(
      __cvta_generic_to_shared(&smem.u.pipe.A[warp_id][0][a_r][moe_swz16(a_r, a_c0)]));
  uint32_t b_ldm[2];
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    int b_r = (p << 4) + ((lane >> 4) << 3) + (lane & 7);
    int c_half = (lane >> 3) & 1;
    b_ldm[p] = static_cast<uint32_t>(
        __cvta_generic_to_shared(&smem.u.pipe.B[warp_id][b_r][moe_swz2(b_r, c_half)]));
  }

  int half_id = lane >> 4;
  int tile_r = lane & 15;
  int b_swz = moe_swz2(tile_r, half_id);

  float acc_f[4][4];
#pragma unroll
  for (int ni = 0; ni < 4; ++ni) {
    acc_f[ni][0] = acc_f[ni][1] = acc_f[ni][2] = acc_f[ni][3] = 0.0f;
  }

  mma16x32_split4_kloop<CodeId>(
      smem, a_i8, scale, exp_streams, acc_f,
      a_cp_smem0, a_cp_gmem0, a_cp_gmem1, a_cp_bytes0, a_cp_bytes1, a_ldm0, b_ldm,
      warp_id, half_id, tile_r, b_swz, nt_base, num_nt, num_kb, ar0_row, ar1_row);

  mma16x32_split4_epilogue(
      smem, acc_f, exp_srow, s_tok, topk_weights, out_ptr, out_dtype_code,
      block_n, warp_id, lane, gid, tid4, ar0_row, ar1_row, N, unit, T::kCentreEff);
}

template <int BandId>
__global__ __launch_bounds__(128, (BandId == BAND_MID2) ? 5 : 4)
void moe_packed_gemm_mma16x32_split4_mixed_band_kernel(
    const int8_t* __restrict__ a_i8,
    const float* __restrict__ scale,
    const float* __restrict__ s_tok,
    const uint32_t* __restrict__ streams_flat,
    const int64_t* __restrict__ expert_stream_offsets,
    const int32_t* __restrict__ expert_code_ids,
    const float* __restrict__ s_row,
    const int32_t* __restrict__ sorted_token_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_tokens_post_padded,
    const float* __restrict__ topk_weights,
    void* __restrict__ out_ptr,
    int out_dtype_code,
    int E,
    int N,
    int K,
    int num_kb,
    int num_valid_slots,
    int a_row_div,
    int num_blocks_max,
    FitqCodeUnits units,
    int min_valid_slots,
    const int32_t* __restrict__ block_map = nullptr,
    const int32_t* __restrict__ num_mapped_blocks = nullptr) {
  int bid_n = static_cast<int>(blockIdx.x);
  int bid_idx = static_cast<int>(blockIdx.y) + static_cast<int>(blockIdx.z) * 65535;
  if (bid_idx >= num_blocks_max) return;

  int bid_m;
  if (block_map != nullptr) {
    if (bid_idx >= num_mapped_blocks[0]) return;
    bid_m = block_map[bid_idx];
  } else {
    bid_m = bid_idx;
    if (bid_m * 16 >= num_tokens_post_padded[0]) return;
  }
  int expert_id = expert_ids[bid_m];
  if (expert_id < 0 || expert_id >= E) return;

  int cid = expert_code_ids[expert_id];
  if (cid < 0 || cid >= 15 || ((moe_band_mask<BandId>() & (1u << cid)) == 0u)) return;

  __shared__ MoeMma16x32Split4Smem smem;
  __shared__ int s_valid_cnt;

  int tid = threadIdx.x;
  int warp_id = tid >> 5;
  int lane = tid & 31;
  int gid = lane >> 2;
  int tid4 = lane & 3;

  if (tid < 16) {
    int32_t slot = sorted_token_ids[bid_m * 16 + tid];
    bool ok = (slot >= 0 && slot < num_valid_slots);
    unsigned mask = __ballot_sync(0x0000FFFFu, ok);
    int vcnt = __popc(mask);
    if (tid == 0) s_valid_cnt = vcnt;
    if (vcnt >= min_valid_slots) {
      smem.s_slots[tid] = ok ? slot : -1;
      smem.s_arows[tid] = ok ? ((a_row_div > 1) ? (slot / a_row_div) : slot) : -1;
    }
  }
  __syncthreads();
  if (s_valid_cnt < min_valid_slots) return;

  int block_n = bid_n * 32;
  int nt_base = bid_n << 1;
  int num_nt = N >> 4;

  const uint32_t* exp_streams = streams_flat + expert_stream_offsets[expert_id];
  const float* exp_srow = s_row + static_cast<int64_t>(expert_id) * N;

  int ar0_row = smem.s_arows[gid];
  int ar1_row = smem.s_arows[gid + 8];
  uint32_t a_cp_smem0 = static_cast<uint32_t>(
      __cvta_generic_to_shared(&smem.u.pipe.A[warp_id][0][gid][moe_swz16(gid, tid4)]));
  const int8_t* a_cp_gmem0 =
      (ar0_row >= 0) ? (a_i8 + static_cast<int64_t>(ar0_row) * K + (tid4 << 4)) : a_i8;
  const int8_t* a_cp_gmem1 =
      (ar1_row >= 0) ? (a_i8 + static_cast<int64_t>(ar1_row) * K + (tid4 << 4)) : a_i8;
  int a_cp_bytes0 = (ar0_row >= 0) ? 16 : 0;
  int a_cp_bytes1 = (ar1_row >= 0) ? 16 : 0;

  int a_r = lane & 15;
  int a_c0 = lane >> 4;
  uint32_t a_ldm0 = static_cast<uint32_t>(
      __cvta_generic_to_shared(&smem.u.pipe.A[warp_id][0][a_r][moe_swz16(a_r, a_c0)]));
  uint32_t b_ldm[2];
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    int b_r = (p << 4) + ((lane >> 4) << 3) + (lane & 7);
    int c_half = (lane >> 3) & 1;
    b_ldm[p] = static_cast<uint32_t>(
        __cvta_generic_to_shared(&smem.u.pipe.B[warp_id][b_r][moe_swz2(b_r, c_half)]));
  }

  int half_id = lane >> 4;
  int tile_r = lane & 15;
  int b_swz = moe_swz2(tile_r, half_id);

  float acc_f[4][4];
#pragma unroll
  for (int ni = 0; ni < 4; ++ni) {
    acc_f[ni][0] = acc_f[ni][1] = acc_f[ni][2] = acc_f[ni][3] = 0.0f;
  }

  float centre_eff = 0.0f;
  float code_unit = 0.0f;

#define FITQ_MMA16S4_CASE(CODE_ID)                                                    \
  case CODE_ID:                                                                       \
    centre_eff = FitqCodeTraits<CODE_ID>::kCentreEff;                                 \
    code_unit = units.u[CODE_ID];                                                     \
    mma16x32_split4_kloop<CODE_ID>(                                                   \
        smem, a_i8, scale, exp_streams, acc_f,                                        \
        a_cp_smem0, a_cp_gmem0, a_cp_gmem1, a_cp_bytes0, a_cp_bytes1, a_ldm0, b_ldm,  \
        warp_id, half_id, tile_r, b_swz, nt_base, num_nt, num_kb, ar0_row, ar1_row);  \
    break

  if constexpr (BandId == BAND_MID2) {
    switch (cid) {
      FITQ_MMA16S4_CASE(FQ2P5);
      FITQ_MMA16S4_CASE(FQ3);
      default: return;
    }
  } else if constexpr (BandId == BAND_MID3) {
    switch (cid) {
      FITQ_MMA16S4_CASE(FQ2P5);
      FITQ_MMA16S4_CASE(FQ3);
      FITQ_MMA16S4_CASE(FQ3P5);
      default: return;
    }
  } else if constexpr (BandId == BAND_CORE4) {
    switch (cid) {
      FITQ_MMA16S4_CASE(FQ2);
      FITQ_MMA16S4_CASE(FQ3);
      FITQ_MMA16S4_CASE(FQ3P5);
      FITQ_MMA16S4_CASE(FQ4);
      default: return;
    }
  } else if constexpr (BandId == BAND_HI3) {
    switch (cid) {
      FITQ_MMA16S4_CASE(FQ3P5);
      FITQ_MMA16S4_CASE(FQ4);
      FITQ_MMA16S4_CASE(FQ4P5);
      default: return;
    }
  } else {  // BAND_AUDIO3
    switch (cid) {
      FITQ_MMA16S4_CASE(FQ3);
      FITQ_MMA16S4_CASE(FQ4);
      FITQ_MMA16S4_CASE(FQ6);
      default: return;
    }
  }

#undef FITQ_MMA16S4_CASE

  mma16x32_split4_epilogue(
      smem, acc_f, exp_srow, s_tok, topk_weights, out_ptr, out_dtype_code,
      block_n, warp_id, lane, gid, tid4, ar0_row, ar1_row, N, code_unit, centre_eff);
}

// ============================================================================
// 3. MoE Unrotated A16 Packed Kernel V3 (Zero-SMEM Direct-LDG + 0xFFFFFFFFu shuffle).
// ============================================================================
constexpr int kMoeSplits = 8;

template <int CodeId, int MaxSlots>
__device__ __forceinline__ void moe_packed_a16_chunk(
    const void* __restrict__ x_ptr,
    int in_dtype_code,
    const uint32_t* __restrict__ nt_base_ptr,
    const float* __restrict__ topk_weights,
    void* __restrict__ out_ptr,
    int out_dtype_code,
    const int32_t* __restrict__ s_slots,
    const int32_t* __restrict__ s_arows,
    float smem_red[kMoeSplits][4][32],
    int valid_cnt,
    int N,
    int K,
    int num_kt,
    int64_t kt_stride,
    int split_id,
    int lane,
    int r,
    bool active_lane,
    bool x_aligned,
    int n_row,
    float sr,
    float unit) {
  using T = FitqCodeTraits<CodeId>;

  float acc[MaxSlots];
#pragma unroll
  for (int i = 0; i < MaxSlots; ++i) acc[i] = 0.0f;

  if (split_id < num_kt) {
    const uint32_t* src_ptr = nt_base_ptr + static_cast<int64_t>(split_id) * kt_stride;
    int64_t step_stride = kt_stride * kMoeSplits;
    FitqRawTile<CodeId> raw_cur = load_raw_tile_ldg<CodeId, true>(src_ptr, r);
    src_ptr += step_stride;

    for (int kt = split_id; kt < num_kt; kt += kMoeSplits) {
      FitqRawTile<CodeId> raw_nxt{};
      if (kt + kMoeSplits < num_kt) {
        raw_nxt = load_raw_tile_ldg<CodeId, true>(src_ptr, r);
        src_ptr += step_stride;
      }
      uint32_t q4[4];
      decode_raw_tile_shfl<CodeId, false, 0xFFFFFFFFu>(raw_cur, r, q4);
      int k_base = kt << 4;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint32_t qw = q4[j];
        float w0 = ((static_cast<float>((qw >> 0) & 0xFFu) - T::kCentre) * unit) * sr;
        float w1 = ((static_cast<float>((qw >> 8) & 0xFFu) - T::kCentre) * unit) * sr;
        float w2 = ((static_cast<float>((qw >> 16) & 0xFFu) - T::kCentre) * unit) * sr;
        float w3 = ((static_cast<float>((qw >> 24) & 0xFFu) - T::kCentre) * unit) * sr;
        int k_off = k_base + (j << 2);
#pragma unroll
        for (int i = 0; i < MaxSlots; ++i) {
          if (i < valid_cnt) {
            float x0, x1, x2, x3;
            load_moe_f32x4_dyn(x_ptr, in_dtype_code, static_cast<int64_t>(s_arows[i]) * K + k_off,
                               x0, x1, x2, x3, x_aligned);
            float a = acc[i];
            a = fmaf(w0, x0, a);
            a = fmaf(w1, x1, a);
            a = fmaf(w2, x2, a);
            a = fmaf(w3, x3, a);
            acc[i] = a;
          }
        }
      }
      raw_cur = raw_nxt;
    }
  }

#pragma unroll
  for (int c0 = 0; c0 < MaxSlots; c0 += 4) {
    constexpr int kChunk = (MaxSlots < 4) ? MaxSlots : 4;
#pragma unroll
    for (int ci = 0; ci < kChunk; ++ci) {
      smem_red[split_id][ci][lane] = acc[c0 + ci];
    }
    __syncthreads();

    if (split_id == 0 && active_lane) {
#pragma unroll
      for (int ci = 0; ci < kChunk; ++ci) {
        int i = c0 + ci;
        if (i < valid_cnt) {
          float sum = smem_red[0][ci][lane] + smem_red[1][ci][lane]
                    + smem_red[2][ci][lane] + smem_red[3][ci][lane]
                    + smem_red[4][ci][lane] + smem_red[5][ci][lane]
                    + smem_red[6][ci][lane] + smem_red[7][ci][lane];
          int32_t slot = s_slots[i];
          if (topk_weights != nullptr) {
            sum *= topk_weights[slot];
          }
          store_moe_dyn(out_ptr, out_dtype_code, static_cast<int64_t>(slot) * N + n_row, sum);
        }
      }
    }
    if (c0 + 4 < MaxSlots) {
      __syncthreads();
    }
  }
}

template <int CodeId>
__global__ void moe_packed_a16_gemm_kernel(
    const void* __restrict__ x_ptr,
    int in_dtype_code,
    const uint32_t* __restrict__ streams,
    const int64_t* __restrict__ expert_stream_offsets,
    const int32_t* __restrict__ expert_code_ids,
    const float* __restrict__ s_row,
    const int32_t* __restrict__ sorted_token_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_tokens_post_padded,
    const float* __restrict__ topk_weights,
    void* __restrict__ out_ptr,
    int out_dtype_code,
    int E,
    int N,
    int K,
    int num_valid_slots,
    int a_row_div,
    int block_size,
    int num_blocks_max,
    float unit) {
  using T = FitqCodeTraits<CodeId>;

  int bid_n = static_cast<int>(blockIdx.x);
  int bid_m = static_cast<int>(blockIdx.y) + static_cast<int>(blockIdx.z) * 65535;
  if (bid_m >= num_blocks_max) return;

  int total_padded = num_tokens_post_padded[0];
  int m_base = bid_m * block_size;
  if (m_base >= total_padded) return;

  int expert_id = expert_ids[bid_m];
  if (expert_id < 0 || expert_id >= E) return;
  if (expert_code_ids != nullptr && expert_code_ids[expert_id] != CodeId) return;

  int tid = threadIdx.x;
  int split_id = tid >> 5;
  int lane = tid & 31;
  int nt_local = lane >> 4;
  int r = lane & 15;

  int num_nt = N >> 4;
  int nt0 = bid_n << 1;
  if (nt0 >= num_nt) return;
  int nt_clamped = (nt0 + nt_local < num_nt) ? (nt0 + nt_local) : nt0;
  bool active_lane = ((nt0 + nt_local) < num_nt);
  int n_row = (nt_clamped << 4) + r;

  int num_kt = K >> 4;
  int64_t kt_stride = static_cast<int64_t>(num_nt) * T::kW;
  const uint32_t* exp_streams =
      (expert_stream_offsets != nullptr)
          ? (streams + expert_stream_offsets[expert_id])
          : (streams + static_cast<int64_t>(expert_id) * num_kt * kt_stride);
  const uint32_t* nt_base_ptr = exp_streams + static_cast<int64_t>(nt_clamped) * T::kW;

  uintptr_t x_align_mask = (in_dtype_code == 0) ? 15u : 7u;
  bool x_aligned = ((reinterpret_cast<uintptr_t>(x_ptr) & x_align_mask) == 0u);

  const float* exp_srow = s_row + static_cast<int64_t>(expert_id) * N;
  float sr = active_lane ? exp_srow[n_row] : 0.0f;

  __shared__ int32_t s_slots[16];
  __shared__ int32_t s_arows[16];
  __shared__ int s_valid_cnt;
  __shared__ float smem_red[kMoeSplits][4][32];

  for (int sub_m = 0; sub_m < block_size; sub_m += 16) {
    compact_moe_slots_16(
        tid, m_base, sub_m, block_size, num_valid_slots, a_row_div,
        sorted_token_ids, s_slots, s_arows, s_valid_cnt);
    __syncthreads();

    int valid_cnt = s_valid_cnt;
    if (valid_cnt == 0) {
      __syncthreads();
      continue;
    }

    auto dispatch = [&](auto slots_tag) {
      constexpr int kMaxS = decltype(slots_tag)::value;
      moe_packed_a16_chunk<CodeId, kMaxS>(
          x_ptr, in_dtype_code, nt_base_ptr, topk_weights, out_ptr, out_dtype_code,
          s_slots, s_arows, smem_red, valid_cnt, N, K, num_kt, kt_stride,
          split_id, lane, r, active_lane, x_aligned, n_row, sr, unit);
    };

    if (valid_cnt == 1) dispatch(std::integral_constant<int, 1>{});
    else if (valid_cnt == 2) dispatch(std::integral_constant<int, 2>{});
    else if (valid_cnt <= 4) dispatch(std::integral_constant<int, 4>{});
    else if (valid_cnt <= 8) dispatch(std::integral_constant<int, 8>{});
    else dispatch(std::integral_constant<int, 16>{});

    __syncthreads();
  }
}

// ============================================================================
// 4. MoE Plain8 A8 & A16 Kernels:
//    - Fast full-warp Block-128 Decode GEMV (8 lanes/row, 4 rows/warp, adaptive
//      CTA Split-K in {1,2,4}, 2-stage uint4 prefetch, MaxSlots {1,2,4}) + sparse16.
//    - Ampere+ INT8 Tensor Core MMA (mma.sync.m16n8k32.s8) for block_size=16
//      (mma16x128 3-stage BK=64 + barrier-free mma16x32_split4) and block_size=64
//      (mma64x128 8W 3-stage BK=64 + mi_mask + coalesced BF16 epilogue).
//    - General fallback kernel for arbitrary a8_block_size / unaligned K.
// ============================================================================
__device__ __forceinline__ uint4 load_u4_bytes_safe(
    const uint8_t* __restrict__ ptr, bool aligned16) {
  if (aligned16) {
    return __ldg(reinterpret_cast<const uint4*>(ptr));
  }
  uint32_t w0 = static_cast<uint32_t>(ptr[0]) | (static_cast<uint32_t>(ptr[1]) << 8)
              | (static_cast<uint32_t>(ptr[2]) << 16) | (static_cast<uint32_t>(ptr[3]) << 24);
  uint32_t w1 = static_cast<uint32_t>(ptr[4]) | (static_cast<uint32_t>(ptr[5]) << 8)
              | (static_cast<uint32_t>(ptr[6]) << 16) | (static_cast<uint32_t>(ptr[7]) << 24);
  uint32_t w2 = static_cast<uint32_t>(ptr[8]) | (static_cast<uint32_t>(ptr[9]) << 8)
              | (static_cast<uint32_t>(ptr[10]) << 16) | (static_cast<uint32_t>(ptr[11]) << 24);
  uint32_t w3 = static_cast<uint32_t>(ptr[12]) | (static_cast<uint32_t>(ptr[13]) << 8)
              | (static_cast<uint32_t>(ptr[14]) << 16) | (static_cast<uint32_t>(ptr[15]) << 24);
  return make_uint4(w0, w1, w2, w3);
}

__device__ __forceinline__ void store_moe_pair_safe(
    void* __restrict__ out_ptr,
    int out_dtype_code,
    int64_t row_base,
    int gn0,
    int N,
    float v0,
    float v1) {
  bool pair_ok = (gn0 + 1 < N) && ((N & 1) == 0) &&
                 ((reinterpret_cast<uintptr_t>(out_ptr) & ((out_dtype_code == 0) ? 7u : 3u)) == 0u);
  if (pair_ok) {
    store_moe_pair_dyn(out_ptr, out_dtype_code, row_base + gn0, v0, v1);
  } else {
    store_moe_dyn(out_ptr, out_dtype_code, row_base + gn0, v0);
    if (gn0 + 1 < N) {
      store_moe_dyn(out_ptr, out_dtype_code, row_base + gn0 + 1, v1);
    }
  }
}

template <int kSplits, int MaxSlots, bool ExactSlots, int kRedSlots = 4>
__device__ __forceinline__ void moe_plain8_a8_b128_chunk(
    const uint4* __restrict__ a_u4,
    const float* __restrict__ scale,
    const uint8_t* __restrict__ exp_q,
    const float* __restrict__ exp_srow,
    const float* __restrict__ topk_weights,
    void* __restrict__ out_ptr,
    int out_dtype_code,
    const int32_t* __restrict__ s_slots,
    const int32_t* __restrict__ s_arows,
    float* __restrict__ smem_red,
    int slot_off,
    int chunk_cnt,
    int N,
    int K,
    int num_kb,
    int k_u4_stride,
    int warp_id,
    int split_id,
    int sub_id,
    int q_lane,
    int n,
    int n_clamped,
    bool warp_has_n,
    bool active_n,
    bool q_aligned16) {
  float acc_f[MaxSlots];
#pragma unroll
  for (int i = 0; i < MaxSlots; ++i) acc_f[i] = 0.0f;

  int kb_start = (kSplits == 1) ? 0 : ((split_id * num_kb) / kSplits);
  int kb_end = (kSplits == 1) ? num_kb : (((split_id + 1) * num_kb) / kSplits);

  if (warp_has_n && kb_start < kb_end) {
    const uint8_t* w_row = exp_q + static_cast<int64_t>(n_clamped) * K;
    const uint4* a_row_ptr[MaxSlots];
    int32_t arows[MaxSlots];
#pragma unroll
    for (int i = 0; i < MaxSlots; ++i) {
      int32_t ar = (ExactSlots || i < chunk_cnt) ? s_arows[slot_off + i] : s_arows[slot_off];
      arows[i] = ar;
      a_row_ptr[i] = a_u4 + static_cast<int64_t>(ar) * k_u4_stride;
    }

    uint4 wv_cur = load_u4_bytes_safe(
        w_row + (static_cast<int64_t>(kb_start) << 7) + (q_lane << 4), q_aligned16);

    if constexpr (MaxSlots == 1) {
#pragma unroll 2
      for (int kb = kb_start; kb < kb_end; ++kb) {
        uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
        if (kb + 1 < kb_end) {
          wv_nxt = load_u4_bytes_safe(
              w_row + (static_cast<int64_t>(kb + 1) << 7) + (q_lane << 4), q_aligned16);
        }
        uint4 av = __ldg(a_row_ptr[0] + (kb << 3) + q_lane);
        uint32_t wx = wv_cur.x ^ 0x80808080u;
        uint32_t wy = wv_cur.y ^ 0x80808080u;
        uint32_t wz = wv_cur.z ^ 0x80808080u;
        uint32_t ww = wv_cur.w ^ 0x80808080u;
        int32_t d = 0;
        d = __dp4a(static_cast<int>(wx), static_cast<int>(av.x), d);
        d = __dp4a(static_cast<int>(wy), static_cast<int>(av.y), d);
        d = __dp4a(static_cast<int>(wz), static_cast<int>(av.z), d);
        d = __dp4a(static_cast<int>(ww), static_cast<int>(av.w), d);
        d += __shfl_xor_sync(0xFFFFFFFFu, d, 4);
        d += __shfl_xor_sync(0xFFFFFFFFu, d, 2);
        d += __shfl_xor_sync(0xFFFFFFFFu, d, 1);
        if (q_lane == 0) {
          float sc = __ldg(scale + static_cast<int64_t>(arows[0]) * num_kb + kb);
          acc_f[0] = fmaf(static_cast<float>(d), sc, acc_f[0]);
        }
        wv_cur = wv_nxt;
      }
    } else if constexpr (MaxSlots == 2) {
#pragma unroll 2
      for (int kb = kb_start; kb < kb_end; ++kb) {
        uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
        if (kb + 1 < kb_end) {
          wv_nxt = load_u4_bytes_safe(
              w_row + (static_cast<int64_t>(kb + 1) << 7) + (q_lane << 4), q_aligned16);
        }
        int base4 = (kb << 3) + q_lane;
        uint4 a0 = __ldg(a_row_ptr[0] + base4);
        uint4 a1 = __ldg(a_row_ptr[1] + base4);
        uint32_t wx = wv_cur.x ^ 0x80808080u;
        uint32_t wy = wv_cur.y ^ 0x80808080u;
        uint32_t wz = wv_cur.z ^ 0x80808080u;
        uint32_t ww = wv_cur.w ^ 0x80808080u;
        int32_t d0 = 0;
        d0 = __dp4a(static_cast<int>(wx), static_cast<int>(a0.x), d0);
        d0 = __dp4a(static_cast<int>(wy), static_cast<int>(a0.y), d0);
        d0 = __dp4a(static_cast<int>(wz), static_cast<int>(a0.z), d0);
        d0 = __dp4a(static_cast<int>(ww), static_cast<int>(a0.w), d0);
        int32_t d1 = 0;
        d1 = __dp4a(static_cast<int>(wx), static_cast<int>(a1.x), d1);
        d1 = __dp4a(static_cast<int>(wy), static_cast<int>(a1.y), d1);
        d1 = __dp4a(static_cast<int>(wz), static_cast<int>(a1.z), d1);
        d1 = __dp4a(static_cast<int>(ww), static_cast<int>(a1.w), d1);
        d0 += __shfl_xor_sync(0xFFFFFFFFu, d0, 4);
        d0 += __shfl_xor_sync(0xFFFFFFFFu, d0, 2);
        d0 += __shfl_xor_sync(0xFFFFFFFFu, d0, 1);
        d1 += __shfl_xor_sync(0xFFFFFFFFu, d1, 4);
        d1 += __shfl_xor_sync(0xFFFFFFFFu, d1, 2);
        d1 += __shfl_xor_sync(0xFFFFFFFFu, d1, 1);
        if (q_lane == 0) {
          float sc0 = __ldg(scale + static_cast<int64_t>(arows[0]) * num_kb + kb);
          float sc1 = __ldg(scale + static_cast<int64_t>(arows[1]) * num_kb + kb);
          acc_f[0] = fmaf(static_cast<float>(d0), sc0, acc_f[0]);
          acc_f[1] = fmaf(static_cast<float>(d1), sc1, acc_f[1]);
        }
        wv_cur = wv_nxt;
      }
    } else {
      static_assert(MaxSlots == 4, "moe_plain8_a8_b128_chunk else branch assumes MaxSlots == 4");
      // Software-pipelined MaxSlots==4 (chunk_cnt in {3, 4}): overlap activation loads
      // with dp4a arithmetic and batch warp shuffles to hide L1/L2 latency.
#pragma unroll 1
      for (int kb = kb_start; kb < kb_end; ++kb) {
        uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
        if (kb + 1 < kb_end) {
          wv_nxt = load_u4_bytes_safe(
              w_row + (static_cast<int64_t>(kb + 1) << 7) + (q_lane << 4), q_aligned16);
        }
        int base4 = (kb << 3) + q_lane;
        uint4 a0 = __ldg(a_row_ptr[0] + base4);
        uint4 a1 = __ldg(a_row_ptr[1] + base4);
        uint32_t wx = wv_cur.x ^ 0x80808080u;
        uint32_t wy = wv_cur.y ^ 0x80808080u;
        uint32_t wz = wv_cur.z ^ 0x80808080u;
        uint32_t ww = wv_cur.w ^ 0x80808080u;
        uint4 a2 = __ldg(a_row_ptr[2] + base4);
        int32_t d0 = 0;
        d0 = __dp4a(static_cast<int>(wx), static_cast<int>(a0.x), d0);
        d0 = __dp4a(static_cast<int>(wy), static_cast<int>(a0.y), d0);
        d0 = __dp4a(static_cast<int>(wz), static_cast<int>(a0.z), d0);
        d0 = __dp4a(static_cast<int>(ww), static_cast<int>(a0.w), d0);
        uint4 a3 = (ExactSlots || chunk_cnt > 3) ? __ldg(a_row_ptr[3] + base4) : make_uint4(0u, 0u, 0u, 0u);
        int32_t d1 = 0;
        d1 = __dp4a(static_cast<int>(wx), static_cast<int>(a1.x), d1);
        d1 = __dp4a(static_cast<int>(wy), static_cast<int>(a1.y), d1);
        d1 = __dp4a(static_cast<int>(wz), static_cast<int>(a1.z), d1);
        d1 = __dp4a(static_cast<int>(ww), static_cast<int>(a1.w), d1);
        int32_t d2 = 0;
        d2 = __dp4a(static_cast<int>(wx), static_cast<int>(a2.x), d2);
        d2 = __dp4a(static_cast<int>(wy), static_cast<int>(a2.y), d2);
        d2 = __dp4a(static_cast<int>(wz), static_cast<int>(a2.z), d2);
        d2 = __dp4a(static_cast<int>(ww), static_cast<int>(a2.w), d2);
        int32_t d3 = 0;
        if (ExactSlots || chunk_cnt > 3) {
          d3 = __dp4a(static_cast<int>(wx), static_cast<int>(a3.x), d3);
          d3 = __dp4a(static_cast<int>(wy), static_cast<int>(a3.y), d3);
          d3 = __dp4a(static_cast<int>(wz), static_cast<int>(a3.z), d3);
          d3 = __dp4a(static_cast<int>(ww), static_cast<int>(a3.w), d3);
        }
        d0 += __shfl_xor_sync(0xFFFFFFFFu, d0, 4);
        d0 += __shfl_xor_sync(0xFFFFFFFFu, d0, 2);
        d0 += __shfl_xor_sync(0xFFFFFFFFu, d0, 1);
        d1 += __shfl_xor_sync(0xFFFFFFFFu, d1, 4);
        d1 += __shfl_xor_sync(0xFFFFFFFFu, d1, 2);
        d1 += __shfl_xor_sync(0xFFFFFFFFu, d1, 1);
        d2 += __shfl_xor_sync(0xFFFFFFFFu, d2, 4);
        d2 += __shfl_xor_sync(0xFFFFFFFFu, d2, 2);
        d2 += __shfl_xor_sync(0xFFFFFFFFu, d2, 1);
        if (ExactSlots || chunk_cnt > 3) {
          d3 += __shfl_xor_sync(0xFFFFFFFFu, d3, 4);
          d3 += __shfl_xor_sync(0xFFFFFFFFu, d3, 2);
          d3 += __shfl_xor_sync(0xFFFFFFFFu, d3, 1);
        }
        if (q_lane == 0) {
          acc_f[0] = fmaf(static_cast<float>(d0), __ldg(scale + static_cast<int64_t>(arows[0]) * num_kb + kb), acc_f[0]);
          acc_f[1] = fmaf(static_cast<float>(d1), __ldg(scale + static_cast<int64_t>(arows[1]) * num_kb + kb), acc_f[1]);
          acc_f[2] = fmaf(static_cast<float>(d2), __ldg(scale + static_cast<int64_t>(arows[2]) * num_kb + kb), acc_f[2]);
          if (ExactSlots || chunk_cnt > 3) {
            acc_f[3] = fmaf(static_cast<float>(d3), __ldg(scale + static_cast<int64_t>(arows[3]) * num_kb + kb), acc_f[3]);
          }
        }
        wv_cur = wv_nxt;
      }
    }
  }

  if constexpr (kSplits == 1) {
    if (active_n && q_lane == 0) {
      float sr = __ldg(exp_srow + n);
#pragma unroll
      for (int i = 0; i < MaxSlots; ++i) {
        if (ExactSlots || i < chunk_cnt) {
          int32_t slot = s_slots[slot_off + i];
          float val = sr * acc_f[i];
          if (topk_weights != nullptr) val *= topk_weights[slot];
          store_moe_dyn(out_ptr, out_dtype_code, static_cast<int64_t>(slot) * N + n, val);
        }
      }
    }
  } else {
    if (q_lane == 0) {
#pragma unroll
      for (int i = 0; i < MaxSlots; ++i) {
        smem_red[(warp_id * kRedSlots + i) * 4 + sub_id] = acc_f[i];
      }
    }
    __syncthreads();
    if (split_id == 0 && active_n && q_lane == 0) {
      float sr = __ldg(exp_srow + n);
#pragma unroll
      for (int i = 0; i < MaxSlots; ++i) {
        if (ExactSlots || i < chunk_cnt) {
          float sum;
          if constexpr (kSplits == 2) {
            sum = smem_red[(warp_id * kRedSlots + i) * 4 + sub_id]
                + smem_red[((warp_id + 1) * kRedSlots + i) * 4 + sub_id];
          } else {
            sum = smem_red[(0 * kRedSlots + i) * 4 + sub_id]
                + smem_red[(1 * kRedSlots + i) * 4 + sub_id]
                + smem_red[(2 * kRedSlots + i) * 4 + sub_id]
                + smem_red[(3 * kRedSlots + i) * 4 + sub_id];
          }
          int32_t slot = s_slots[slot_off + i];
          float val = sr * sum;
          if (topk_weights != nullptr) val *= topk_weights[slot];
          store_moe_dyn(out_ptr, out_dtype_code, static_cast<int64_t>(slot) * N + n, val);
        }
      }
    }
  }
}

template <int kSplits>
__global__ __launch_bounds__(128, 6)
void moe_plain8_a8_sparse16_b128_kernel(
    const int8_t* __restrict__ a_i8,
    const float* __restrict__ scale,
    const uint8_t* __restrict__ q_u8,
    const int64_t* __restrict__ expert_q_offsets,
    const int32_t* __restrict__ expert_code_ids,
    const float* __restrict__ s_row,
    const int32_t* __restrict__ sorted_token_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_tokens_post_padded,
    const float* __restrict__ topk_weights,
    void* __restrict__ out_ptr,
    int out_dtype_code,
    int E,
    int N,
    int K,
    int num_kb,
    int num_valid_slots,
    int a_row_div,
    int num_blocks_max,
    const int32_t* __restrict__ block_map = nullptr,
    const int32_t* __restrict__ num_mapped_blocks = nullptr) {
  constexpr int kGroups = 4 / kSplits;
  constexpr int kRedElems = (kSplits > 1) ? (4 * 2 * 4) : 1;

  int bid_n = static_cast<int>(blockIdx.x);
  int bid_idx = static_cast<int>(blockIdx.y) + static_cast<int>(blockIdx.z) * 65535;
  if (bid_idx >= num_blocks_max) return;

  int bid_m;
  if (block_map != nullptr) {
    if (bid_idx >= num_mapped_blocks[0]) return;
    bid_m = block_map[bid_idx];
  } else {
    bid_m = bid_idx;
    if (bid_m * 16 >= num_tokens_post_padded[0]) return;
  }
  int m_base = bid_m * 16;

  int expert_id = expert_ids[bid_m];
  if (expert_id < 0 || expert_id >= E) return;
  if (expert_code_ids != nullptr && expert_code_ids[expert_id] != -1) return;

  int tid = threadIdx.x;
  __shared__ int32_t s_slots[2];
  __shared__ int32_t s_arows[2];
  __shared__ int s_valid_cnt;
  __shared__ float smem_red[kRedElems];

  compact_moe_slots_16_le2(
      tid, m_base, num_valid_slots, a_row_div,
      sorted_token_ids, s_slots, s_arows, s_valid_cnt);
  __syncthreads();
  int valid_cnt = s_valid_cnt;
  if (valid_cnt == 0 || valid_cnt > 2) return;

  int warp_id = tid >> 5;
  int group_id = (kSplits == 1) ? warp_id : ((kSplits == 2) ? (warp_id >> 1) : 0);
  int split_id = (kSplits == 1) ? 0 : ((kSplits == 2) ? (warp_id & 1) : warp_id);
  int lane = tid & 31;
  int sub_id = lane >> 3;
  int q_lane = lane & 7;

  int n_warp_base = (bid_n * kGroups + group_id) << 2;
  int n = n_warp_base + sub_id;
  bool warp_has_n = (n_warp_base < N);
  bool active_n = (n < N);
  int n_clamped = active_n ? n : 0;

  const uint8_t* exp_q =
      (expert_q_offsets != nullptr)
          ? (q_u8 + expert_q_offsets[expert_id])
          : (q_u8 + static_cast<int64_t>(expert_id) * N * K);
  bool q_aligned16 = ((reinterpret_cast<uintptr_t>(exp_q) & 15u) == 0u);
  const float* exp_srow = s_row + static_cast<int64_t>(expert_id) * N;
  const uint4* a_u4 = reinterpret_cast<const uint4*>(a_i8);
  int k_u4_stride = K >> 4;

  if (valid_cnt == 1) {
    moe_plain8_a8_b128_chunk<kSplits, 1, true, 2>(
        a_u4, scale, exp_q, exp_srow, topk_weights, out_ptr, out_dtype_code,
        s_slots, s_arows, smem_red, 0, 1, N, K, num_kb, k_u4_stride,
        warp_id, split_id, sub_id, q_lane, n, n_clamped, warp_has_n, active_n, q_aligned16);
  } else {
    moe_plain8_a8_b128_chunk<kSplits, 2, true, 2>(
        a_u4, scale, exp_q, exp_srow, topk_weights, out_ptr, out_dtype_code,
        s_slots, s_arows, smem_red, 0, 2, N, K, num_kb, k_u4_stride,
        warp_id, split_id, sub_id, q_lane, n, n_clamped, warp_has_n, active_n, q_aligned16);
  }
}

template <int kSplits, bool kBlock4>
__global__ __launch_bounds__(128, 6)
void moe_plain8_a8_gemv_b128_kernel(
    const int8_t* __restrict__ a_i8,
    const float* __restrict__ scale,
    const uint8_t* __restrict__ q_u8,
    const int64_t* __restrict__ expert_q_offsets,
    const int32_t* __restrict__ expert_code_ids,
    const float* __restrict__ s_row,
    const int32_t* __restrict__ sorted_token_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_tokens_post_padded,
    const float* __restrict__ topk_weights,
    void* __restrict__ out_ptr,
    int out_dtype_code,
    int E,
    int N,
    int K,
    int num_kb,
    int num_valid_slots,
    int a_row_div,
    int block_size,
    int num_blocks_max) {
  constexpr int kGroups = 4 / kSplits;
  constexpr int kSlotSmem = kBlock4 ? 4 : 16;
  constexpr int kRedElems = (kSplits > 1) ? (4 * 4 * 4) : 1;

  int bid_n = static_cast<int>(blockIdx.x);
  int bid_m = static_cast<int>(blockIdx.y) + static_cast<int>(blockIdx.z) * 65535;
  if (bid_m >= num_blocks_max) return;

  int total_padded = num_tokens_post_padded[0];
  int m_base = bid_m * block_size;
  if (m_base >= total_padded) return;

  int expert_id = expert_ids[bid_m];
  if (expert_id < 0 || expert_id >= E) return;
  if (expert_code_ids != nullptr && expert_code_ids[expert_id] != -1) return;

  int tid = threadIdx.x;
  int warp_id = tid >> 5;
  int group_id = (kSplits == 1) ? warp_id : ((kSplits == 2) ? (warp_id >> 1) : 0);
  int split_id = (kSplits == 1) ? 0 : ((kSplits == 2) ? (warp_id & 1) : warp_id);
  int lane = tid & 31;
  int sub_id = lane >> 3;
  int q_lane = lane & 7;

  int n_warp_base = (bid_n * kGroups + group_id) << 2;
  int n = n_warp_base + sub_id;
  bool warp_has_n = (n_warp_base < N);
  bool active_n = (n < N);
  int n_clamped = active_n ? n : 0;

  const uint8_t* exp_q =
      (expert_q_offsets != nullptr)
          ? (q_u8 + expert_q_offsets[expert_id])
          : (q_u8 + static_cast<int64_t>(expert_id) * N * K);
  bool q_aligned16 = ((reinterpret_cast<uintptr_t>(exp_q) & 15u) == 0u);
  const float* exp_srow = s_row + static_cast<int64_t>(expert_id) * N;
  const uint4* a_u4 = reinterpret_cast<const uint4*>(a_i8);
  int k_u4_stride = K >> 4;

  __shared__ int32_t s_slots[kSlotSmem];
  __shared__ int32_t s_arows[kSlotSmem];
  __shared__ int s_valid_cnt;
  __shared__ float smem_red[kRedElems];

  auto run_chunk = [&](int slot_off, int cnt) {
    if (cnt == 1) {
      moe_plain8_a8_b128_chunk<kSplits, 1, true, 4>(
          a_u4, scale, exp_q, exp_srow, topk_weights, out_ptr, out_dtype_code,
          s_slots, s_arows, smem_red, slot_off, 1, N, K, num_kb, k_u4_stride,
          warp_id, split_id, sub_id, q_lane, n, n_clamped, warp_has_n, active_n, q_aligned16);
    } else if (cnt == 2) {
      moe_plain8_a8_b128_chunk<kSplits, 2, true, 4>(
          a_u4, scale, exp_q, exp_srow, topk_weights, out_ptr, out_dtype_code,
          s_slots, s_arows, smem_red, slot_off, 2, N, K, num_kb, k_u4_stride,
          warp_id, split_id, sub_id, q_lane, n, n_clamped, warp_has_n, active_n, q_aligned16);
    } else {
      moe_plain8_a8_b128_chunk<kSplits, 4, false, 4>(
          a_u4, scale, exp_q, exp_srow, topk_weights, out_ptr, out_dtype_code,
          s_slots, s_arows, smem_red, slot_off, cnt, N, K, num_kb, k_u4_stride,
          warp_id, split_id, sub_id, q_lane, n, n_clamped, warp_has_n, active_n, q_aligned16);
    }
  };

  if constexpr (kBlock4) {
    compact_moe_slots_4(
        tid, m_base, block_size, num_valid_slots, a_row_div,
        sorted_token_ids, s_slots, s_arows, s_valid_cnt);
    __syncthreads();
    int valid_cnt = s_valid_cnt;
    if (valid_cnt == 0) return;
    run_chunk(0, valid_cnt);
  } else {
    for (int sub_m = 0; sub_m < block_size; sub_m += 16) {
      compact_moe_slots_16(
          tid, m_base, sub_m, block_size, num_valid_slots, a_row_div,
          sorted_token_ids, s_slots, s_arows, s_valid_cnt);
      __syncthreads();
      int valid_cnt = s_valid_cnt;
      if (valid_cnt == 0) {
        __syncthreads();
        continue;
      }
      for (int v0 = 0; v0 < valid_cnt; v0 += 4) {
        int cnt = min(4, valid_cnt - v0);
        run_chunk(v0, cnt);
        if constexpr (kSplits > 1) {
          if (v0 + 4 < valid_cnt) __syncthreads();
        }
      }
      __syncthreads();
    }
  }
}

// ---- Plain8 A8 INT8 Tensor Core MMA: BM=16, BN=128, BK=64, 4W=128T, 3-stage ----
struct alignas(128) MoePlain8Mma16Smem {
  uint4 A[3][16][4];     //  3,072 B (1,024 B/stage, 64B-aligned)
  uint4 B[3][128][4];    // 24,576 B (8,192 B/stage, 64B-aligned)
  int32_t s_slots[16];   //     64 B
  int32_t s_arows[16];   //     64 B
};

static_assert(sizeof(MoePlain8Mma16Smem) == 27776u &&
                  (sizeof(MoePlain8Mma16Smem::A[0]) % 64u) == 0u &&
                  (sizeof(MoePlain8Mma16Smem::B[0]) % 64u) == 0u,
              "MoePlain8Mma16Smem layout invariant violated");

__global__ __launch_bounds__(128, 4)
void moe_plain8_a8_mma16x128_kernel(
    const int8_t* __restrict__ a_i8,
    const float* __restrict__ scale,
    const uint8_t* __restrict__ q_u8,
    const int64_t* __restrict__ expert_q_offsets,
    const int32_t* __restrict__ expert_code_ids,
    const float* __restrict__ s_row,
    const int32_t* __restrict__ sorted_token_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_tokens_post_padded,
    const float* __restrict__ topk_weights,
    void* __restrict__ out_ptr,
    int out_dtype_code,
    int E,
    int N,
    int K,
    int num_kb,
    int k64_per_kb,
    int num_valid_slots,
    int a_row_div,
    int num_blocks_max,
    int min_valid_slots,
    const int32_t* __restrict__ block_map = nullptr,
    const int32_t* __restrict__ num_mapped_blocks = nullptr) {
  int bid_n = static_cast<int>(blockIdx.x);
  int bid_idx = static_cast<int>(blockIdx.y) + static_cast<int>(blockIdx.z) * 65535;
  if (bid_idx >= num_blocks_max) return;

  int bid_m;
  if (block_map != nullptr) {
    if (bid_idx >= num_mapped_blocks[0]) return;
    bid_m = block_map[bid_idx];
  } else {
    bid_m = bid_idx;
    if (bid_m * 16 >= num_tokens_post_padded[0]) return;
  }

  int expert_id = expert_ids[bid_m];
  if (expert_id < 0 || expert_id >= E) return;
  if (expert_code_ids != nullptr && expert_code_ids[expert_id] != -1) return;

  __shared__ MoePlain8Mma16Smem smem;
  __shared__ int s_valid_cnt;

  int tid = threadIdx.x;   // 0..127
  int warp_id = tid >> 5;  // 0..3
  int lane = tid & 31;     // 0..31
  int gid = lane >> 2;     // 0..7
  int tid4 = lane & 3;     // 0..3

  if (tid < 16) {
    int32_t slot = sorted_token_ids[bid_m * 16 + tid];
    bool ok = (slot >= 0 && slot < num_valid_slots);
    unsigned mask = __ballot_sync(0x0000FFFFu, ok);
    int vcnt = __popc(mask);
    if (tid == 0) s_valid_cnt = vcnt;
    if (vcnt >= min_valid_slots) {
      smem.s_slots[tid] = ok ? slot : -1;
      smem.s_arows[tid] = ok ? ((a_row_div > 1) ? (slot / a_row_div) : slot) : -1;
    }
  }
  __syncthreads();
  if (s_valid_cnt < min_valid_slots) return;

  int block_n = bid_n * 128;
  int warp_n = warp_id * 32;

  const uint8_t* exp_q =
      (expert_q_offsets != nullptr)
          ? (q_u8 + expert_q_offsets[expert_id])
          : (q_u8 + static_cast<int64_t>(expert_id) * N * K);
  bool q_aligned16 = ((reinterpret_cast<uintptr_t>(exp_q) & 15u) == 0u);
  const float* exp_srow = s_row + static_cast<int64_t>(expert_id) * N;

  constexpr uint32_t kAStageBytes = static_cast<uint32_t>(sizeof(smem.A[0]));
  constexpr uint32_t kBStageBytes = static_cast<uint32_t>(sizeof(smem.B[0]));

  bool a_thread = (tid < 64);
  int am = tid >> 2;
  int ac = tid & 3;
  int arow_cp = a_thread ? smem.s_arows[am] : -1;
  uint32_t a_cp_smem0 = a_thread
      ? static_cast<uint32_t>(__cvta_generic_to_shared(&smem.A[0][am][moe_swz16(am, ac)]))
      : 0u;
  const int8_t* a_cp_gmem0 =
      (arow_cp >= 0) ? (a_i8 + static_cast<int64_t>(arow_cp) * K + (ac << 4)) : a_i8;
  int a_cp_bytes = (arow_cp >= 0) ? 16 : 0;

  int bn0 = tid >> 2;    // 0..31
  int bk16 = tid & 3;    // 0..3
  int b_swz = moe_swz16(bn0, bk16);
  uint32_t b_cp_smem0 = static_cast<uint32_t>(
      __cvta_generic_to_shared(&smem.B[0][bn0][b_swz]));
  const uint8_t* b_cp_gmem0[4];
  int b_cp_bytes[4];
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    int gn = block_n + bn0 + (u << 5);
    bool valid = (gn < N);
    b_cp_gmem0[u] = valid ? (exp_q + static_cast<int64_t>(gn) * K + (bk16 << 4)) : exp_q;
    b_cp_bytes[u] = valid ? 16 : 0;
  }

  int a_r = lane & 15;
  int a_c0 = lane >> 4;
  uint32_t a_ldm0 = static_cast<uint32_t>(
      __cvta_generic_to_shared(&smem.A[0][a_r][moe_swz16(a_r, a_c0)]));
  uint32_t b_ldm0[2];
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    int b_r = warp_n + (p << 4) + ((lane >> 4) << 3) + (lane & 7);
    int c_half = (lane >> 3) & 1;
    b_ldm0[p] = static_cast<uint32_t>(
        __cvta_generic_to_shared(&smem.B[0][b_r][moe_swz16(b_r, c_half)]));
  }

  int ar0_row = smem.s_arows[gid];
  int ar1_row = smem.s_arows[gid + 8];

  float acc_f[4][4];
  int32_t acc_i[4][4];
#pragma unroll
  for (int ni = 0; ni < 4; ++ni) {
    acc_f[ni][0] = acc_f[ni][1] = acc_f[ni][2] = acc_f[ni][3] = 0.0f;
    acc_i[ni][0] = acc_i[ni][1] = acc_i[ni][2] = acc_i[ni][3] = 0;
  }

  auto issue_cp_async_A_B = [&](int stg_idx, int k64_idx) {
    uint32_t a_stg_off = static_cast<uint32_t>(stg_idx) * kAStageBytes;
    uint32_t b_stg_off = static_cast<uint32_t>(stg_idx) * kBStageBytes;
    int64_t delta = static_cast<int64_t>(k64_idx) << 6;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if (a_thread) {
      const int8_t* src_a = (a_cp_bytes != 0) ? (a_cp_gmem0 + delta) : a_i8;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                   :: "r"(a_cp_smem0 + a_stg_off), "l"(src_a), "r"(a_cp_bytes));
    }
    if (q_aligned16) {
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const uint8_t* src_b = (b_cp_bytes[u] != 0) ? (b_cp_gmem0[u] + delta) : exp_q;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                     :: "r"(b_cp_smem0 + b_stg_off + static_cast<uint32_t>(u) * 2048u),
                        "l"(src_b), "r"(b_cp_bytes[u]));
      }
    } else {
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        smem.B[stg_idx][bn0 + (u << 5)][b_swz] =
            (b_cp_bytes[u] != 0) ? load_u4_bytes_safe(b_cp_gmem0[u] + delta, false)
                                 : make_uint4(0u, 0u, 0u, 0u);
      }
    }
#else
    (void)a_stg_off; (void)b_stg_off; (void)delta;
#endif
  };

  auto mma_k32 = [&](uint32_t a_stg_off, uint32_t b_stg_off, auto zero_tag, auto xor_tag) {
    constexpr bool kZero = decltype(zero_tag)::value;
    constexpr uint32_t kXor = decltype(xor_tag)::value ? 32u : 0u;
    uint32_t bf[2][4];
    moe_ldmatrix_x4_addr(bf[0][0], bf[0][1], bf[0][2], bf[0][3], (b_ldm0[0] + b_stg_off) ^ kXor);
    moe_ldmatrix_x4_addr(bf[1][0], bf[1][1], bf[1][2], bf[1][3], (b_ldm0[1] + b_stg_off) ^ kXor);
    bf[0][0] ^= 0x80808080u; bf[0][1] ^= 0x80808080u;
    bf[0][2] ^= 0x80808080u; bf[0][3] ^= 0x80808080u;
    bf[1][0] ^= 0x80808080u; bf[1][1] ^= 0x80808080u;
    bf[1][2] ^= 0x80808080u; bf[1][3] ^= 0x80808080u;
    uint32_t ab[4];
    moe_ldmatrix_x4_addr(ab[0], ab[1], ab[2], ab[3], (a_ldm0 + a_stg_off) ^ kXor);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      if constexpr (kZero) {
        moe_mma_m16n8k32_s8_zero(
            acc_i[2 * p + 0][0], acc_i[2 * p + 0][1],
            acc_i[2 * p + 0][2], acc_i[2 * p + 0][3],
            ab[0], ab[1], ab[2], ab[3], bf[p][0], bf[p][1]);
        moe_mma_m16n8k32_s8_zero(
            acc_i[2 * p + 1][0], acc_i[2 * p + 1][1],
            acc_i[2 * p + 1][2], acc_i[2 * p + 1][3],
            ab[0], ab[1], ab[2], ab[3], bf[p][2], bf[p][3]);
      } else {
        moe_mma_m16n8k32_s8(
            acc_i[2 * p + 0][0], acc_i[2 * p + 0][1],
            acc_i[2 * p + 0][2], acc_i[2 * p + 0][3],
            ab[0], ab[1], ab[2], ab[3], bf[p][0], bf[p][1]);
        moe_mma_m16n8k32_s8(
            acc_i[2 * p + 1][0], acc_i[2 * p + 1][1],
            acc_i[2 * p + 1][2], acc_i[2 * p + 1][3],
            ab[0], ab[1], ab[2], ab[3], bf[p][2], bf[p][3]);
      }
    }
  };

  auto next_stg = [](int s) -> int { return (s == 2) ? 0 : (s + 1); };
  int total_k64 = num_kb * k64_per_kb;

  if (total_k64 > 0) {
    issue_cp_async_A_B(0, 0);
    moe_cp_async_commit();
    if (total_k64 > 1) {
      issue_cp_async_A_B(1, 1);
    }
    moe_cp_async_commit();
    moe_cp_async_wait<1>();
    __syncthreads();

    int stg_cur = 0;
    int stg_load = 2;

    if (k64_per_kb == 2 && num_kb > 1) {
      for (int kb = 0; kb < num_kb; ++kb) {
        int step0 = kb << 1;

        if (step0 + 2 < total_k64) {
          issue_cp_async_A_B(stg_load, step0 + 2);
        }
        moe_cp_async_commit();

        uint32_t ao0 = static_cast<uint32_t>(stg_cur) * kAStageBytes;
        uint32_t bo0 = static_cast<uint32_t>(stg_cur) * kBStageBytes;
        mma_k32(ao0, bo0, std::true_type{}, std::false_type{});
        mma_k32(ao0, bo0, std::false_type{}, std::true_type{});

        moe_cp_async_wait<1>();
        __syncthreads();
        stg_cur = next_stg(stg_cur);
        stg_load = next_stg(stg_load);

        float sc0 = (ar0_row >= 0) ? __ldg(scale + static_cast<int64_t>(ar0_row) * num_kb + kb) : 0.0f;
        float sc1 = (ar1_row >= 0) ? __ldg(scale + static_cast<int64_t>(ar1_row) * num_kb + kb) : 0.0f;

        if (step0 + 3 < total_k64) {
          issue_cp_async_A_B(stg_load, step0 + 3);
        }
        moe_cp_async_commit();

        uint32_t ao1 = static_cast<uint32_t>(stg_cur) * kAStageBytes;
        uint32_t bo1 = static_cast<uint32_t>(stg_cur) * kBStageBytes;
        mma_k32(ao1, bo1, std::false_type{}, std::false_type{});
        mma_k32(ao1, bo1, std::false_type{}, std::true_type{});

#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          acc_f[ni][0] = fmaf(static_cast<float>(acc_i[ni][0]), sc0, acc_f[ni][0]);
          acc_f[ni][1] = fmaf(static_cast<float>(acc_i[ni][1]), sc0, acc_f[ni][1]);
          acc_f[ni][2] = fmaf(static_cast<float>(acc_i[ni][2]), sc1, acc_f[ni][2]);
          acc_f[ni][3] = fmaf(static_cast<float>(acc_i[ni][3]), sc1, acc_f[ni][3]);
        }

        if (kb + 1 < num_kb) {
          moe_cp_async_wait<1>();
        }
        __syncthreads();
        stg_cur = next_stg(stg_cur);
        stg_load = next_stg(stg_load);
      }
    } else {
      int sub_k = 0;
      int kb = 0;
      for (int step = 0; step < total_k64; ++step) {
        if (step + 2 < total_k64) {
          issue_cp_async_A_B(stg_load, step + 2);
        }
        moe_cp_async_commit();

        uint32_t ao = static_cast<uint32_t>(stg_cur) * kAStageBytes;
        uint32_t bo = static_cast<uint32_t>(stg_cur) * kBStageBytes;
        mma_k32(ao, bo, std::false_type{}, std::false_type{});
        mma_k32(ao, bo, std::false_type{}, std::true_type{});

        ++sub_k;
        if (sub_k == k64_per_kb) {
          float sc0 = (ar0_row >= 0) ? __ldg(scale + static_cast<int64_t>(ar0_row) * num_kb + kb) : 0.0f;
          float sc1 = (ar1_row >= 0) ? __ldg(scale + static_cast<int64_t>(ar1_row) * num_kb + kb) : 0.0f;
#pragma unroll
          for (int ni = 0; ni < 4; ++ni) {
            acc_f[ni][0] = fmaf(static_cast<float>(acc_i[ni][0]), sc0, acc_f[ni][0]);
            acc_f[ni][1] = fmaf(static_cast<float>(acc_i[ni][1]), sc0, acc_f[ni][1]);
            acc_f[ni][2] = fmaf(static_cast<float>(acc_i[ni][2]), sc1, acc_f[ni][2]);
            acc_f[ni][3] = fmaf(static_cast<float>(acc_i[ni][3]), sc1, acc_f[ni][3]);
            acc_i[ni][0] = acc_i[ni][1] = acc_i[ni][2] = acc_i[ni][3] = 0;
          }
          sub_k = 0;
          ++kb;
        }

        if (step + 1 < total_k64) {
          moe_cp_async_wait<1>();
        }
        __syncthreads();
        stg_cur = next_stg(stg_cur);
        stg_load = next_stg(stg_load);
      }
    }
    moe_cp_async_wait<0>();
  }

  int slot0 = smem.s_slots[gid];
  int slot1 = smem.s_slots[gid + 8];
  float tw0 = (slot0 >= 0 && topk_weights != nullptr) ? topk_weights[slot0] : 1.0f;
  float tw1 = (slot1 >= 0 && topk_weights != nullptr) ? topk_weights[slot1] : 1.0f;

#pragma unroll
  for (int ni = 0; ni < 4; ++ni) {
    int gn0 = block_n + warp_n + (ni << 3) + (tid4 << 1);
    if (gn0 < N) {
      float sr0 = __ldg(exp_srow + gn0);
      float sr1 = (gn0 + 1 < N) ? __ldg(exp_srow + gn0 + 1) : 0.0f;
      if (slot0 >= 0) {
        store_moe_pair_safe(
            out_ptr, out_dtype_code, static_cast<int64_t>(slot0) * N, gn0, N,
            tw0 * sr0 * acc_f[ni][0], tw0 * sr1 * acc_f[ni][1]);
      }
      if (slot1 >= 0) {
        store_moe_pair_safe(
            out_ptr, out_dtype_code, static_cast<int64_t>(slot1) * N, gn0, N,
            tw1 * sr0 * acc_f[ni][2], tw1 * sr1 * acc_f[ni][3]);
      }
    }
  }
}

// ---- Plain8 A8 Barrier-Free Split-4 MMA: BM=16, BN=32, BK=64, 4W=128T, 2-stage/warp ----
struct alignas(128) MoePlain8Mma16x32Split4Smem {
  union {
    struct {
      uint4 A[4][2][16][4];  //  8,192 B (2,048 B/warp, 1,024 B/stage)
      uint4 B[4][2][32][4];  // 16,384 B (4,096 B/warp, 2,048 B/stage)
    } pipe;
    float red[4][4][4][32];  //  8,192 B (2,048 B/warp, overlays ONLY pipe.A[warp_id])
  } u;
  int32_t s_slots[16];       //     64 B
  int32_t s_arows[16];       //     64 B
};

static_assert(sizeof(MoePlain8Mma16x32Split4Smem) == 24704u &&
                  sizeof(MoePlain8Mma16x32Split4Smem::u.pipe.A[0]) ==
                      sizeof(MoePlain8Mma16x32Split4Smem::u.red[0]) &&
                  (sizeof(MoePlain8Mma16x32Split4Smem::u.pipe.A[0][0]) % 64u) == 0u &&
                  (sizeof(MoePlain8Mma16x32Split4Smem::u.pipe.B[0][0]) % 64u) == 0u,
              "MoePlain8Mma16x32Split4Smem invariant violated");

__global__ __launch_bounds__(128, 4)
void moe_plain8_a8_mma16x32_split4_kernel(
    const int8_t* __restrict__ a_i8,
    const float* __restrict__ scale,
    const uint8_t* __restrict__ q_u8,
    const int64_t* __restrict__ expert_q_offsets,
    const int32_t* __restrict__ expert_code_ids,
    const float* __restrict__ s_row,
    const int32_t* __restrict__ sorted_token_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_tokens_post_padded,
    const float* __restrict__ topk_weights,
    void* __restrict__ out_ptr,
    int out_dtype_code,
    int E,
    int N,
    int K,
    int num_kb,
    int num_valid_slots,
    int a_row_div,
    int num_blocks_max,
    int min_valid_slots,
    const int32_t* __restrict__ block_map = nullptr,
    const int32_t* __restrict__ num_mapped_blocks = nullptr) {
  int bid_n = static_cast<int>(blockIdx.x);
  int bid_idx = static_cast<int>(blockIdx.y) + static_cast<int>(blockIdx.z) * 65535;
  if (bid_idx >= num_blocks_max) return;

  int bid_m;
  if (block_map != nullptr) {
    if (bid_idx >= num_mapped_blocks[0]) return;
    bid_m = block_map[bid_idx];
  } else {
    bid_m = bid_idx;
    if (bid_m * 16 >= num_tokens_post_padded[0]) return;
  }

  int expert_id = expert_ids[bid_m];
  if (expert_id < 0 || expert_id >= E) return;
  if (expert_code_ids != nullptr && expert_code_ids[expert_id] != -1) return;

  __shared__ MoePlain8Mma16x32Split4Smem smem;
  __shared__ int s_valid_cnt;

  int tid = threadIdx.x;
  int warp_id = tid >> 5;
  int lane = tid & 31;
  int gid = lane >> 2;
  int tid4 = lane & 3;

  if (tid < 16) {
    int32_t slot = sorted_token_ids[bid_m * 16 + tid];
    bool ok = (slot >= 0 && slot < num_valid_slots);
    unsigned mask = __ballot_sync(0x0000FFFFu, ok);
    int vcnt = __popc(mask);
    if (tid == 0) s_valid_cnt = vcnt;
    if (vcnt >= min_valid_slots) {
      smem.s_slots[tid] = ok ? slot : -1;
      smem.s_arows[tid] = ok ? ((a_row_div > 1) ? (slot / a_row_div) : slot) : -1;
    }
  }
  __syncthreads();
  if (s_valid_cnt < min_valid_slots) return;

  int block_n = bid_n * 32;
  const uint8_t* exp_q =
      (expert_q_offsets != nullptr)
          ? (q_u8 + expert_q_offsets[expert_id])
          : (q_u8 + static_cast<int64_t>(expert_id) * N * K);
  bool q_aligned16 = ((reinterpret_cast<uintptr_t>(exp_q) & 15u) == 0u);
  const float* exp_srow = s_row + static_cast<int64_t>(expert_id) * N;

  int ar0_row = smem.s_arows[gid];
  int ar1_row = smem.s_arows[gid + 8];

  float acc_f[4][4];
#pragma unroll
  for (int ni = 0; ni < 4; ++ni) {
    acc_f[ni][0] = acc_f[ni][1] = acc_f[ni][2] = acc_f[ni][3] = 0.0f;
  }

  int kb_start = (warp_id * num_kb) >> 2;
  int kb_end = ((warp_id + 1) * num_kb) >> 2;

  if (kb_start < kb_end) {
    constexpr uint32_t kAStageBytes = static_cast<uint32_t>(sizeof(smem.u.pipe.A[0][0]));
    constexpr uint32_t kBStageBytes = static_cast<uint32_t>(sizeof(smem.u.pipe.B[0][0]));

    int swz_g = moe_swz16(gid, tid4);
    uint32_t a_cp_smem0 = static_cast<uint32_t>(
        __cvta_generic_to_shared(&smem.u.pipe.A[warp_id][0][gid][swz_g]));
    const int8_t* a_cp_gmem0 =
        (ar0_row >= 0) ? (a_i8 + static_cast<int64_t>(ar0_row) * K + (tid4 << 4)) : a_i8;
    const int8_t* a_cp_gmem1 =
        (ar1_row >= 0) ? (a_i8 + static_cast<int64_t>(ar1_row) * K + (tid4 << 4)) : a_i8;
    int a_cp_bytes0 = (ar0_row >= 0) ? 16 : 0;
    int a_cp_bytes1 = (ar1_row >= 0) ? 16 : 0;

    uint32_t b_cp_smem0 = static_cast<uint32_t>(
        __cvta_generic_to_shared(&smem.u.pipe.B[warp_id][0][gid][swz_g]));
    const uint8_t* b_cp_gmem0[4];
    int b_cp_bytes[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      int gn = block_n + gid + (u << 3);
      bool valid = (gn < N);
      b_cp_gmem0[u] = valid ? (exp_q + static_cast<int64_t>(gn) * K + (tid4 << 4)) : exp_q;
      b_cp_bytes[u] = valid ? 16 : 0;
    }

    int a_r = lane & 15;
    int a_c0 = lane >> 4;
    uint32_t a_ldm0 = static_cast<uint32_t>(
        __cvta_generic_to_shared(&smem.u.pipe.A[warp_id][0][a_r][moe_swz16(a_r, a_c0)]));
    uint32_t b_ldm0[2];
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      int b_r = (p << 4) + ((lane >> 4) << 3) + (lane & 7);
      int c_half = (lane >> 3) & 1;
      b_ldm0[p] = static_cast<uint32_t>(
          __cvta_generic_to_shared(&smem.u.pipe.B[warp_id][0][b_r][moe_swz16(b_r, c_half)]));
    }

    auto issue_cp_async_A_B = [&](int stg_idx, int k64_idx) {
      uint32_t a_stg_off = static_cast<uint32_t>(stg_idx) * kAStageBytes;
      uint32_t b_stg_off = static_cast<uint32_t>(stg_idx) * kBStageBytes;
      int64_t delta = static_cast<int64_t>(k64_idx) << 6;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
      const int8_t* sa0 = (a_cp_bytes0 != 0) ? (a_cp_gmem0 + delta) : a_i8;
      const int8_t* sa1 = (a_cp_bytes1 != 0) ? (a_cp_gmem1 + delta) : a_i8;
      uint32_t da0 = a_cp_smem0 + a_stg_off;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                   :: "r"(da0), "l"(sa0), "r"(a_cp_bytes0));
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                   :: "r"(da0 + 512u), "l"(sa1), "r"(a_cp_bytes1));
      if (q_aligned16) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const uint8_t* sb = (b_cp_bytes[u] != 0) ? (b_cp_gmem0[u] + delta) : exp_q;
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                       :: "r"(b_cp_smem0 + b_stg_off + static_cast<uint32_t>(u) * 512u),
                          "l"(sb), "r"(b_cp_bytes[u]));
        }
      } else {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          smem.u.pipe.B[warp_id][stg_idx][gid + (u << 3)][swz_g] =
              (b_cp_bytes[u] != 0) ? load_u4_bytes_safe(b_cp_gmem0[u] + delta, false)
                                   : make_uint4(0u, 0u, 0u, 0u);
        }
      }
#else
      (void)a_stg_off; (void)b_stg_off; (void)delta;
#endif
    };

    int32_t acc_i[4][4];
    auto mma_k32 = [&](uint32_t a_stg_off, uint32_t b_stg_off, auto zero_tag, auto xor_tag) {
      constexpr bool kZero = decltype(zero_tag)::value;
      constexpr uint32_t kXor = decltype(xor_tag)::value ? 32u : 0u;
      uint32_t bf[2][4];
      moe_ldmatrix_x4_addr(bf[0][0], bf[0][1], bf[0][2], bf[0][3], (b_ldm0[0] + b_stg_off) ^ kXor);
      moe_ldmatrix_x4_addr(bf[1][0], bf[1][1], bf[1][2], bf[1][3], (b_ldm0[1] + b_stg_off) ^ kXor);
      bf[0][0] ^= 0x80808080u; bf[0][1] ^= 0x80808080u;
      bf[0][2] ^= 0x80808080u; bf[0][3] ^= 0x80808080u;
      bf[1][0] ^= 0x80808080u; bf[1][1] ^= 0x80808080u;
      bf[1][2] ^= 0x80808080u; bf[1][3] ^= 0x80808080u;
      uint32_t ab[4];
      moe_ldmatrix_x4_addr(ab[0], ab[1], ab[2], ab[3], (a_ldm0 + a_stg_off) ^ kXor);
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        if constexpr (kZero) {
          moe_mma_m16n8k32_s8_zero(
              acc_i[2 * p + 0][0], acc_i[2 * p + 0][1],
              acc_i[2 * p + 0][2], acc_i[2 * p + 0][3],
              ab[0], ab[1], ab[2], ab[3], bf[p][0], bf[p][1]);
          moe_mma_m16n8k32_s8_zero(
              acc_i[2 * p + 1][0], acc_i[2 * p + 1][1],
              acc_i[2 * p + 1][2], acc_i[2 * p + 1][3],
              ab[0], ab[1], ab[2], ab[3], bf[p][2], bf[p][3]);
        } else {
          moe_mma_m16n8k32_s8(
              acc_i[2 * p + 0][0], acc_i[2 * p + 0][1],
              acc_i[2 * p + 0][2], acc_i[2 * p + 0][3],
              ab[0], ab[1], ab[2], ab[3], bf[p][0], bf[p][1]);
          moe_mma_m16n8k32_s8(
              acc_i[2 * p + 1][0], acc_i[2 * p + 1][1],
              acc_i[2 * p + 1][2], acc_i[2 * p + 1][3],
              ab[0], ab[1], ab[2], ab[3], bf[p][2], bf[p][3]);
        }
      }
    };

    issue_cp_async_A_B(0, kb_start << 1);
    moe_cp_async_commit();
    issue_cp_async_A_B(1, (kb_start << 1) + 1);
    moe_cp_async_commit();
    moe_cp_async_wait<1>();
    __syncwarp();

    for (int kb = kb_start; kb < kb_end; ++kb) {
      int step0 = kb << 1;

      mma_k32(0u, 0u, std::true_type{}, std::false_type{});
      mma_k32(0u, 0u, std::false_type{}, std::true_type{});

      if (kb + 1 < kb_end) {
        __syncwarp();
        issue_cp_async_A_B(0, step0 + 2);
        moe_cp_async_commit();
        moe_cp_async_wait<1>();
        __syncwarp();
      } else {
        moe_cp_async_wait<0>();
        __syncwarp();
      }

      float sc0 = (ar0_row >= 0) ? __ldg(scale + static_cast<int64_t>(ar0_row) * num_kb + kb) : 0.0f;
      float sc1 = (ar1_row >= 0) ? __ldg(scale + static_cast<int64_t>(ar1_row) * num_kb + kb) : 0.0f;

      mma_k32(kAStageBytes, kBStageBytes, std::false_type{}, std::false_type{});
      mma_k32(kAStageBytes, kBStageBytes, std::false_type{}, std::true_type{});

#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        acc_f[ni][0] = fmaf(static_cast<float>(acc_i[ni][0]), sc0, acc_f[ni][0]);
        acc_f[ni][1] = fmaf(static_cast<float>(acc_i[ni][1]), sc0, acc_f[ni][1]);
        acc_f[ni][2] = fmaf(static_cast<float>(acc_i[ni][2]), sc1, acc_f[ni][2]);
        acc_f[ni][3] = fmaf(static_cast<float>(acc_i[ni][3]), sc1, acc_f[ni][3]);
      }

      if (kb + 1 < kb_end) {
        __syncwarp();
        issue_cp_async_A_B(1, step0 + 3);
        moe_cp_async_commit();
        moe_cp_async_wait<1>();
        __syncwarp();
      }
    }
  }

  // u.red[warp_id] overlays ONLY u.pipe.A[warp_id] (already consumed by this warp).
  __syncwarp();
#pragma unroll
  for (int ni = 0; ni < 4; ++ni) {
    smem.u.red[warp_id][ni][0][lane] = acc_f[ni][0];
    smem.u.red[warp_id][ni][1][lane] = acc_f[ni][1];
    smem.u.red[warp_id][ni][2][lane] = acc_f[ni][2];
    smem.u.red[warp_id][ni][3][lane] = acc_f[ni][3];
  }
  __syncthreads();

  int ni = warp_id;
  int gn0 = block_n + (ni << 3) + (tid4 << 1);
  if (gn0 < N) {
    float sr0 = __ldg(exp_srow + gn0);
    float sr1 = (gn0 + 1 < N) ? __ldg(exp_srow + gn0 + 1) : 0.0f;

    float sum0 = smem.u.red[0][ni][0][lane] + smem.u.red[1][ni][0][lane]
               + smem.u.red[2][ni][0][lane] + smem.u.red[3][ni][0][lane];
    float sum1 = smem.u.red[0][ni][1][lane] + smem.u.red[1][ni][1][lane]
               + smem.u.red[2][ni][1][lane] + smem.u.red[3][ni][1][lane];
    float sum2 = smem.u.red[0][ni][2][lane] + smem.u.red[1][ni][2][lane]
               + smem.u.red[2][ni][2][lane] + smem.u.red[3][ni][2][lane];
    float sum3 = smem.u.red[0][ni][3][lane] + smem.u.red[1][ni][3][lane]
               + smem.u.red[2][ni][3][lane] + smem.u.red[3][ni][3][lane];

    int slot0 = smem.s_slots[gid];
    int slot1 = smem.s_slots[gid + 8];
    if (slot0 >= 0) {
      float tw0 = (topk_weights != nullptr) ? topk_weights[slot0] : 1.0f;
      store_moe_pair_safe(
          out_ptr, out_dtype_code, static_cast<int64_t>(slot0) * N, gn0, N,
          tw0 * sr0 * sum0, tw0 * sr1 * sum1);
    }
    if (slot1 >= 0) {
      float tw1 = (topk_weights != nullptr) ? topk_weights[slot1] : 1.0f;
      store_moe_pair_safe(
          out_ptr, out_dtype_code, static_cast<int64_t>(slot1) * N, gn0, N,
          tw1 * sr0 * sum2, tw1 * sr1 * sum3);
    }
  }
}

// ---- Plain8 A8 Prefill INT8 Tensor Core MMA: BM=64, BN=128, BK=64, 8W=256T, 3-stage ----
struct alignas(128) MoePlain8Mma64Smem {
  union {
    struct {
      uint4 A[3][64][4];           // 12,288 B (4,096 B/stage)
      uint4 B[3][128][4];          // 24,576 B (8,192 B/stage)
    } pipe;
    uint16_t epi_b16[8][16][40];   // 10,240 B (warp-private 16x32 BF16 staging)
  } u;
  int32_t s_slots[64];             //    256 B
  int32_t s_arows[64];             //    256 B
  uint32_t s_mi_mask_lo;           //      4 B
  uint32_t s_mi_mask_hi;           //      4 B
  uint32_t _pad[2];                //      8 B
};

static_assert(sizeof(MoePlain8Mma64Smem) == 37504u &&
                  (sizeof(MoePlain8Mma64Smem::u.pipe.A[0]) % 64u) == 0u &&
                  (sizeof(MoePlain8Mma64Smem::u.pipe.B[0]) % 64u) == 0u,
              "MoePlain8Mma64Smem layout invariant violated");

__global__ __launch_bounds__(256, 2)
void moe_plain8_a8_mma64x128_kernel(
    const int8_t* __restrict__ a_i8,
    const float* __restrict__ scale,
    const uint8_t* __restrict__ q_u8,
    const int64_t* __restrict__ expert_q_offsets,
    const int32_t* __restrict__ expert_code_ids,
    const float* __restrict__ s_row,
    const int32_t* __restrict__ sorted_token_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_tokens_post_padded,
    const float* __restrict__ topk_weights,
    void* __restrict__ out_ptr,
    int out_dtype_code,
    int E,
    int N,
    int K,
    int num_kb,
    int k64_per_kb,
    int num_valid_slots,
    int a_row_div,
    int num_blocks_max) {
  int bid_n = static_cast<int>(blockIdx.x);
  int bid_m = static_cast<int>(blockIdx.y) + static_cast<int>(blockIdx.z) * 65535;
  if (bid_m >= num_blocks_max) return;
  if (bid_m * 64 >= num_tokens_post_padded[0]) return;

  int expert_id = expert_ids[bid_m];
  if (expert_id < 0 || expert_id >= E) return;
  if (expert_code_ids != nullptr && expert_code_ids[expert_id] != -1) return;

  __shared__ MoePlain8Mma64Smem smem;
  int tid = threadIdx.x;   // 0..255
  int warp_id = tid >> 5;  // 0..7
  int lane = tid & 31;     // 0..31
  int gid = lane >> 2;     // 0..7
  int tid4 = lane & 3;     // 0..3

  if (tid < 64) {
    int32_t slot = sorted_token_ids[bid_m * 64 + tid];
    bool ok = (slot >= 0 && slot < num_valid_slots);
    smem.s_slots[tid] = ok ? slot : -1;
    smem.s_arows[tid] = ok ? ((a_row_div > 1) ? (slot / a_row_div) : slot) : -1;
    unsigned bm = __ballot_sync(0xFFFFFFFFu, ok);
    if (tid == 0) {
      smem.s_mi_mask_lo = ((bm & 0xFFFFu) ? 1u : 0u) | ((bm & 0xFFFF0000u) ? 2u : 0u);
    } else if (tid == 32) {
      smem.s_mi_mask_hi = ((bm & 0xFFFFu) ? 1u : 0u) | ((bm & 0xFFFF0000u) ? 2u : 0u);
    }
  }
  __syncthreads();
  if ((smem.s_mi_mask_lo | smem.s_mi_mask_hi) == 0u) return;
  uint32_t w_mi_mask = ((warp_id >> 2) == 0) ? smem.s_mi_mask_lo : smem.s_mi_mask_hi;

  int block_n = bid_n * 128;
  int warp_m = (warp_id >> 2) * 32;
  int warp_n = (warp_id & 3) * 32;

  const uint8_t* exp_q =
      (expert_q_offsets != nullptr)
          ? (q_u8 + expert_q_offsets[expert_id])
          : (q_u8 + static_cast<int64_t>(expert_id) * N * K);
  bool q_aligned16 = ((reinterpret_cast<uintptr_t>(exp_q) & 15u) == 0u);
  const float* exp_srow = s_row + static_cast<int64_t>(expert_id) * N;

  constexpr uint32_t kAStageBytes = static_cast<uint32_t>(sizeof(smem.u.pipe.A[0]));
  constexpr uint32_t kBStageBytes = static_cast<uint32_t>(sizeof(smem.u.pipe.B[0]));

  int am = tid >> 2;
  int ac = tid & 3;
  int arow_cp = smem.s_arows[am];
  uint32_t a_cp_smem0 = static_cast<uint32_t>(
      __cvta_generic_to_shared(&smem.u.pipe.A[0][am][moe_swz16(am, ac)]));
  const int8_t* a_cp_gmem0 =
      (arow_cp >= 0) ? (a_i8 + static_cast<int64_t>(arow_cp) * K + (ac << 4)) : a_i8;
  int a_cp_bytes = (arow_cp >= 0) ? 16 : 0;

  int bn0 = tid >> 2;  // 0..63
  int bk16 = tid & 3;  // 0..3
  int b_swz = moe_swz16(bn0, bk16);
  uint32_t b_cp_smem0 = static_cast<uint32_t>(
      __cvta_generic_to_shared(&smem.u.pipe.B[0][bn0][b_swz]));
  const uint8_t* b_cp_gmem0[2];
  int b_cp_bytes[2];
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    int gn = block_n + bn0 + (u << 6);
    bool valid = (gn < N);
    b_cp_gmem0[u] = valid ? (exp_q + static_cast<int64_t>(gn) * K + (bk16 << 4)) : exp_q;
    b_cp_bytes[u] = valid ? 16 : 0;
  }

  uint32_t a_ldm0[2];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    int a_r = warp_m + mi * 16 + (lane & 15);
    int c0 = lane >> 4;
    a_ldm0[mi] = static_cast<uint32_t>(
        __cvta_generic_to_shared(&smem.u.pipe.A[0][a_r][moe_swz16(a_r, c0)]));
  }
  uint32_t b_ldm0[2];
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    int b_r = warp_n + (p << 4) + ((lane >> 4) << 3) + (lane & 7);
    int c_half = (lane >> 3) & 1;
    b_ldm0[p] = static_cast<uint32_t>(
        __cvta_generic_to_shared(&smem.u.pipe.B[0][b_r][moe_swz16(b_r, c_half)]));
  }

  float acc_f[2][4][4];
  int32_t acc_i[2][4][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      acc_f[mi][ni][0] = acc_f[mi][ni][1] = acc_f[mi][ni][2] = acc_f[mi][ni][3] = 0.0f;
      acc_i[mi][ni][0] = acc_i[mi][ni][1] = acc_i[mi][ni][2] = acc_i[mi][ni][3] = 0;
    }

  auto issue_cp_async_A_B = [&](int stg_idx, int k64_idx) {
    uint32_t a_stg_off = static_cast<uint32_t>(stg_idx) * kAStageBytes;
    uint32_t b_stg_off = static_cast<uint32_t>(stg_idx) * kBStageBytes;
    int64_t delta = static_cast<int64_t>(k64_idx) << 6;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int8_t* src_a = (a_cp_bytes != 0) ? (a_cp_gmem0 + delta) : a_i8;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(a_cp_smem0 + a_stg_off), "l"(src_a), "r"(a_cp_bytes));
    if (q_aligned16) {
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const uint8_t* src_b = (b_cp_bytes[u] != 0) ? (b_cp_gmem0[u] + delta) : exp_q;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                     :: "r"(b_cp_smem0 + b_stg_off + static_cast<uint32_t>(u) * 4096u),
                        "l"(src_b), "r"(b_cp_bytes[u]));
      }
    } else {
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        smem.u.pipe.B[stg_idx][bn0 + (u << 6)][b_swz] =
            (b_cp_bytes[u] != 0) ? load_u4_bytes_safe(b_cp_gmem0[u] + delta, false)
                                 : make_uint4(0u, 0u, 0u, 0u);
      }
    }
#else
    (void)a_stg_off; (void)b_stg_off; (void)delta;
#endif
  };

  auto mma_k32 = [&](uint32_t a_stg_off, uint32_t b_stg_off, auto zero_tag, auto xor_tag) {
    if (w_mi_mask == 0u) return;
    constexpr bool kZero = decltype(zero_tag)::value;
    constexpr uint32_t kXor = decltype(xor_tag)::value ? 32u : 0u;
    uint32_t bf[2][4];
    moe_ldmatrix_x4_addr(bf[0][0], bf[0][1], bf[0][2], bf[0][3], (b_ldm0[0] + b_stg_off) ^ kXor);
    moe_ldmatrix_x4_addr(bf[1][0], bf[1][1], bf[1][2], bf[1][3], (b_ldm0[1] + b_stg_off) ^ kXor);
    bf[0][0] ^= 0x80808080u; bf[0][1] ^= 0x80808080u;
    bf[0][2] ^= 0x80808080u; bf[0][3] ^= 0x80808080u;
    bf[1][0] ^= 0x80808080u; bf[1][1] ^= 0x80808080u;
    bf[1][2] ^= 0x80808080u; bf[1][3] ^= 0x80808080u;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      if (w_mi_mask & (1u << mi)) {
        uint32_t ab[4];
        moe_ldmatrix_x4_addr(ab[0], ab[1], ab[2], ab[3], (a_ldm0[mi] + a_stg_off) ^ kXor);
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          if constexpr (kZero) {
            moe_mma_m16n8k32_s8_zero(
                acc_i[mi][2 * p + 0][0], acc_i[mi][2 * p + 0][1],
                acc_i[mi][2 * p + 0][2], acc_i[mi][2 * p + 0][3],
                ab[0], ab[1], ab[2], ab[3], bf[p][0], bf[p][1]);
            moe_mma_m16n8k32_s8_zero(
                acc_i[mi][2 * p + 1][0], acc_i[mi][2 * p + 1][1],
                acc_i[mi][2 * p + 1][2], acc_i[mi][2 * p + 1][3],
                ab[0], ab[1], ab[2], ab[3], bf[p][2], bf[p][3]);
          } else {
            moe_mma_m16n8k32_s8(
                acc_i[mi][2 * p + 0][0], acc_i[mi][2 * p + 0][1],
                acc_i[mi][2 * p + 0][2], acc_i[mi][2 * p + 0][3],
                ab[0], ab[1], ab[2], ab[3], bf[p][0], bf[p][1]);
            moe_mma_m16n8k32_s8(
                acc_i[mi][2 * p + 1][0], acc_i[mi][2 * p + 1][1],
                acc_i[mi][2 * p + 1][2], acc_i[mi][2 * p + 1][3],
                ab[0], ab[1], ab[2], ab[3], bf[p][2], bf[p][3]);
          }
        }
      }
    }
  };

  auto next_stg = [](int s) -> int { return (s == 2) ? 0 : (s + 1); };
  int total_k64 = num_kb * k64_per_kb;

  if (total_k64 > 0) {
    issue_cp_async_A_B(0, 0);
    moe_cp_async_commit();
    if (total_k64 > 1) {
      issue_cp_async_A_B(1, 1);
    }
    moe_cp_async_commit();
    moe_cp_async_wait<1>();
    __syncthreads();

    int stg_cur = 0;
    int stg_load = 2;

    if (k64_per_kb == 2 && num_kb > 1) {
      for (int kb = 0; kb < num_kb; ++kb) {
        int step0 = kb << 1;

        if (step0 + 2 < total_k64) {
          issue_cp_async_A_B(stg_load, step0 + 2);
        }
        moe_cp_async_commit();

        uint32_t ao0 = static_cast<uint32_t>(stg_cur) * kAStageBytes;
        uint32_t bo0 = static_cast<uint32_t>(stg_cur) * kBStageBytes;
        mma_k32(ao0, bo0, std::true_type{}, std::false_type{});
        mma_k32(ao0, bo0, std::false_type{}, std::true_type{});

        moe_cp_async_wait<1>();
        __syncthreads();
        stg_cur = next_stg(stg_cur);
        stg_load = next_stg(stg_load);

        float sc0[2] = {0.0f, 0.0f};
        float sc1[2] = {0.0f, 0.0f};
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          if (w_mi_mask & (1u << mi)) {
            int ar0 = smem.s_arows[warp_m + mi * 16 + gid];
            int ar1 = smem.s_arows[warp_m + mi * 16 + gid + 8];
            sc0[mi] = (ar0 >= 0) ? __ldg(scale + static_cast<int64_t>(ar0) * num_kb + kb) : 0.0f;
            sc1[mi] = (ar1 >= 0) ? __ldg(scale + static_cast<int64_t>(ar1) * num_kb + kb) : 0.0f;
          }
        }

        if (step0 + 3 < total_k64) {
          issue_cp_async_A_B(stg_load, step0 + 3);
        }
        moe_cp_async_commit();

        uint32_t ao1 = static_cast<uint32_t>(stg_cur) * kAStageBytes;
        uint32_t bo1 = static_cast<uint32_t>(stg_cur) * kBStageBytes;
        mma_k32(ao1, bo1, std::false_type{}, std::false_type{});

        if (w_mi_mask != 0u) {
          uint32_t bf[2][4];
          moe_ldmatrix_x4_addr(bf[0][0], bf[0][1], bf[0][2], bf[0][3], (b_ldm0[0] + bo1) ^ 32u);
          moe_ldmatrix_x4_addr(bf[1][0], bf[1][1], bf[1][2], bf[1][3], (b_ldm0[1] + bo1) ^ 32u);
          bf[0][0] ^= 0x80808080u; bf[0][1] ^= 0x80808080u;
          bf[0][2] ^= 0x80808080u; bf[0][3] ^= 0x80808080u;
          bf[1][0] ^= 0x80808080u; bf[1][1] ^= 0x80808080u;
          bf[1][2] ^= 0x80808080u; bf[1][3] ^= 0x80808080u;
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            if (w_mi_mask & (1u << mi)) {
              uint32_t ab[4];
              moe_ldmatrix_x4_addr(ab[0], ab[1], ab[2], ab[3], (a_ldm0[mi] + ao1) ^ 32u);
#pragma unroll
              for (int p = 0; p < 2; ++p) {
                moe_mma_m16n8k32_s8(
                    acc_i[mi][2 * p + 0][0], acc_i[mi][2 * p + 0][1],
                    acc_i[mi][2 * p + 0][2], acc_i[mi][2 * p + 0][3],
                    ab[0], ab[1], ab[2], ab[3], bf[p][0], bf[p][1]);
                moe_mma_m16n8k32_s8(
                    acc_i[mi][2 * p + 1][0], acc_i[mi][2 * p + 1][1],
                    acc_i[mi][2 * p + 1][2], acc_i[mi][2 * p + 1][3],
                    ab[0], ab[1], ab[2], ab[3], bf[p][2], bf[p][3]);
              }
#pragma unroll
              for (int ni = 0; ni < 4; ++ni) {
                acc_f[mi][ni][0] = fmaf(static_cast<float>(acc_i[mi][ni][0]), sc0[mi], acc_f[mi][ni][0]);
                acc_f[mi][ni][1] = fmaf(static_cast<float>(acc_i[mi][ni][1]), sc0[mi], acc_f[mi][ni][1]);
                acc_f[mi][ni][2] = fmaf(static_cast<float>(acc_i[mi][ni][2]), sc1[mi], acc_f[mi][ni][2]);
                acc_f[mi][ni][3] = fmaf(static_cast<float>(acc_i[mi][ni][3]), sc1[mi], acc_f[mi][ni][3]);
              }
            }
          }
        }

        if (kb + 1 < num_kb) {
          moe_cp_async_wait<1>();
        }
        __syncthreads();
        stg_cur = next_stg(stg_cur);
        stg_load = next_stg(stg_load);
      }
    } else {
      int sub_k = 0;
      int kb = 0;
      for (int step = 0; step < total_k64; ++step) {
        if (step + 2 < total_k64) {
          issue_cp_async_A_B(stg_load, step + 2);
        }
        moe_cp_async_commit();

        uint32_t ao = static_cast<uint32_t>(stg_cur) * kAStageBytes;
        uint32_t bo = static_cast<uint32_t>(stg_cur) * kBStageBytes;
        mma_k32(ao, bo, std::false_type{}, std::false_type{});
        mma_k32(ao, bo, std::false_type{}, std::true_type{});

        ++sub_k;
        if (sub_k == k64_per_kb) {
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            if (w_mi_mask & (1u << mi)) {
              int ar0 = smem.s_arows[warp_m + mi * 16 + gid];
              int ar1 = smem.s_arows[warp_m + mi * 16 + gid + 8];
              float sc0 = (ar0 >= 0) ? __ldg(scale + static_cast<int64_t>(ar0) * num_kb + kb) : 0.0f;
              float sc1 = (ar1 >= 0) ? __ldg(scale + static_cast<int64_t>(ar1) * num_kb + kb) : 0.0f;
#pragma unroll
              for (int ni = 0; ni < 4; ++ni) {
                acc_f[mi][ni][0] = fmaf(static_cast<float>(acc_i[mi][ni][0]), sc0, acc_f[mi][ni][0]);
                acc_f[mi][ni][1] = fmaf(static_cast<float>(acc_i[mi][ni][1]), sc0, acc_f[mi][ni][1]);
                acc_f[mi][ni][2] = fmaf(static_cast<float>(acc_i[mi][ni][2]), sc1, acc_f[mi][ni][2]);
                acc_f[mi][ni][3] = fmaf(static_cast<float>(acc_i[mi][ni][3]), sc1, acc_f[mi][ni][3]);
                acc_i[mi][ni][0] = acc_i[mi][ni][1] = acc_i[mi][ni][2] = acc_i[mi][ni][3] = 0;
              }
            }
          }
          sub_k = 0;
          ++kb;
        }

        if (step + 1 < total_k64) {
          moe_cp_async_wait<1>();
        }
        __syncthreads();
        stg_cur = next_stg(stg_cur);
        stg_load = next_stg(stg_load);
      }
    }
    moe_cp_async_wait<0>();
  }

  bool use_bf16_coal =
      (out_dtype_code == 1) && ((reinterpret_cast<uintptr_t>(out_ptr) & 15u) == 0u) && ((N & 7) == 0);
  if (use_bf16_coal) {
    __syncthreads();
  }
  if (w_mi_mask == 0u) return;

  float sr0[4], sr1[4];
#pragma unroll
  for (int ni = 0; ni < 4; ++ni) {
    int gn0 = block_n + warp_n + (ni << 3) + (tid4 << 1);
    if (gn0 < N) {
      sr0[ni] = __ldg(exp_srow + gn0);
      sr1[ni] = (gn0 + 1 < N) ? __ldg(exp_srow + gn0 + 1) : 0.0f;
    } else {
      sr0[ni] = 0.0f;
      sr1[ni] = 0.0f;
    }
  }

  if (use_bf16_coal) {
    auto* out_bf16 = reinterpret_cast<__nv_bfloat16*>(out_ptr);
    int r_sub = lane >> 2;
    int c_vec = lane & 3;
    int gn_vec = block_n + warp_n + (c_vec << 3);

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      if (w_mi_mask & (1u << mi)) {
        int lm0 = warp_m + mi * 16 + gid;
        int lm1 = lm0 + 8;
        int slot0 = smem.s_slots[lm0];
        int slot1 = smem.s_slots[lm1];
        float tw0 = (slot0 >= 0 && topk_weights != nullptr) ? topk_weights[slot0] : 1.0f;
        float tw1 = (slot1 >= 0 && topk_weights != nullptr) ? topk_weights[slot1] : 1.0f;

#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          int c_col = (ni << 3) + (tid4 << 1);
          __nv_bfloat162 b01 = __floats2bfloat162_rn(
              tw0 * sr0[ni] * acc_f[mi][ni][0],
              tw0 * sr1[ni] * acc_f[mi][ni][1]);
          __nv_bfloat162 b23 = __floats2bfloat162_rn(
              tw1 * sr0[ni] * acc_f[mi][ni][2],
              tw1 * sr1[ni] * acc_f[mi][ni][3]);
          *reinterpret_cast<uint32_t*>(&smem.u.epi_b16[warp_id][gid][c_col]) =
              *reinterpret_cast<const uint32_t*>(&b01);
          *reinterpret_cast<uint32_t*>(&smem.u.epi_b16[warp_id][gid + 8][c_col]) =
              *reinterpret_cast<const uint32_t*>(&b23);
        }
        __syncwarp();

        if (gn_vec < N) {
#pragma unroll
          for (int ch = 0; ch < 2; ++ch) {
            int r_loc = (ch << 3) + r_sub;
            int slot = smem.s_slots[warp_m + mi * 16 + r_loc];
            if (slot >= 0) {
              *reinterpret_cast<uint4*>(out_bf16 + static_cast<int64_t>(slot) * N + gn_vec) =
                  *reinterpret_cast<const uint4*>(&smem.u.epi_b16[warp_id][r_loc][c_vec << 3]);
            }
          }
        }
        __syncwarp();
      }
    }
    return;
  }

#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    if (w_mi_mask & (1u << mi)) {
      int lm0 = warp_m + mi * 16 + gid;
      int lm1 = lm0 + 8;
      int slot0 = smem.s_slots[lm0];
      int slot1 = smem.s_slots[lm1];
      float tw0 = (slot0 >= 0 && topk_weights != nullptr) ? topk_weights[slot0] : 1.0f;
      float tw1 = (slot1 >= 0 && topk_weights != nullptr) ? topk_weights[slot1] : 1.0f;

#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        int gn0 = block_n + warp_n + (ni << 3) + (tid4 << 1);
        if (gn0 < N) {
          if (slot0 >= 0) {
            store_moe_pair_safe(
                out_ptr, out_dtype_code, static_cast<int64_t>(slot0) * N, gn0, N,
                tw0 * sr0[ni] * acc_f[mi][ni][0], tw0 * sr1[ni] * acc_f[mi][ni][1]);
          }
          if (slot1 >= 0) {
            store_moe_pair_safe(
                out_ptr, out_dtype_code, static_cast<int64_t>(slot1) * N, gn0, N,
                tw1 * sr0[ni] * acc_f[mi][ni][2], tw1 * sr1[ni] * acc_f[mi][ni][3]);
          }
        }
      }
    }
  }
}

// General fallback Plain8 A8 kernel (arbitrary a8_block_size / unaligned K).
template <int MaxSlots, typename OutT>
__device__ __forceinline__ void moe_plain8_a8_chunk(
    const int8_t* __restrict__ a_i8,
    const uint32_t* __restrict__ a_u32,
    const float* __restrict__ scale,
    const uint8_t* __restrict__ w_row,
    const float* __restrict__ exp_srow,
    const float* __restrict__ topk_weights,
    OutT* __restrict__ out,
    const int32_t* __restrict__ s_slots,
    const int32_t* __restrict__ s_arows,
    int valid_cnt,
    int n,
    int N,
    int K,
    int num_kb,
    int u32_per_kb,
    int lane) {
  int k_u32_stride = K >> 2;
  bool vec16_ok = ((u32_per_kb & 3) == 0) && ((K & 15) == 0) &&
                  ((reinterpret_cast<uintptr_t>(w_row) & 15u) == 0u) &&
                  ((reinterpret_cast<uintptr_t>(a_i8) & 15u) == 0u);
  bool w_aligned4 = ((reinterpret_cast<uintptr_t>(w_row) & 3u) == 0u);

  float acc_f[MaxSlots];
#pragma unroll
  for (int i = 0; i < MaxSlots; ++i) acc_f[i] = 0.0f;

  for (int kb = 0; kb < num_kb; ++kb) {
    int32_t acc[MaxSlots];
#pragma unroll
    for (int i = 0; i < MaxSlots; ++i) acc[i] = 0;

    if (vec16_ok) {
      const uint4* w_u4 = reinterpret_cast<const uint4*>(w_row);
      const uint4* a_u4 = reinterpret_cast<const uint4*>(a_i8);
      int k_u4_stride = K >> 4;
      int u4_per_kb = u32_per_kb >> 2;
      int base4 = kb * u4_per_kb;
      for (int u = lane; u < u4_per_kb; u += 32) {
        uint4 wv = w_u4[base4 + u];
        wv.x ^= 0x80808080u;
        wv.y ^= 0x80808080u;
        wv.z ^= 0x80808080u;
        wv.w ^= 0x80808080u;
#pragma unroll
        for (int i = 0; i < MaxSlots; ++i) {
          if (i < valid_cnt) {
            uint4 av = __ldg(a_u4 + static_cast<int64_t>(s_arows[i]) * k_u4_stride + base4 + u);
            int32_t d = acc[i];
            d = __dp4a(static_cast<int>(wv.x), static_cast<int>(av.x), d);
            d = __dp4a(static_cast<int>(wv.y), static_cast<int>(av.y), d);
            d = __dp4a(static_cast<int>(wv.z), static_cast<int>(av.z), d);
            d = __dp4a(static_cast<int>(wv.w), static_cast<int>(av.w), d);
            acc[i] = d;
          }
        }
      }
    } else {
      const uint32_t* w_u32 = w_aligned4 ? reinterpret_cast<const uint32_t*>(w_row) : nullptr;
      int base = kb * u32_per_kb;
      for (int u = lane; u < u32_per_kb; u += 32) {
        uint32_t qw;
        if (w_aligned4) {
          qw = w_u32[base + u] ^ 0x80808080u;
        } else {
          int k = (base + u) << 2;
          uint32_t raw = static_cast<uint32_t>(w_row[k + 0])
                       | (static_cast<uint32_t>(w_row[k + 1]) << 8)
                       | (static_cast<uint32_t>(w_row[k + 2]) << 16)
                       | (static_cast<uint32_t>(w_row[k + 3]) << 24);
          qw = raw ^ 0x80808080u;
        }
#pragma unroll
        for (int i = 0; i < MaxSlots; ++i) {
          if (i < valid_cnt) {
            uint32_t aw = a_u32[static_cast<int64_t>(s_arows[i]) * k_u32_stride + base + u];
            acc[i] = __dp4a(static_cast<int>(qw), static_cast<int>(aw), acc[i]);
          }
        }
      }
    }

#pragma unroll
    for (int i = 0; i < MaxSlots; ++i) {
      if (i < valid_cnt) {
        int32_t d = acc[i];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) d += __shfl_xor_sync(0xFFFFFFFFu, d, off);
        if (lane == 0) {
          float sc = scale[static_cast<int64_t>(s_arows[i]) * num_kb + kb];
          acc_f[i] = fmaf(static_cast<float>(d), sc, acc_f[i]);
        }
      }
    }
  }

  if (lane == 0) {
    float sr = exp_srow[n];
#pragma unroll
    for (int i = 0; i < MaxSlots; ++i) {
      if (i < valid_cnt) {
        int32_t slot = s_slots[i];
        float val = sr * acc_f[i];
        if (topk_weights != nullptr) val *= topk_weights[slot];
        store_moe(out, static_cast<int64_t>(slot) * N + n, val);
      }
    }
  }
}

template <typename OutT>
__global__ void moe_plain8_a8_kernel(
    const int8_t* __restrict__ a_i8,
    const float* __restrict__ scale,
    const uint8_t* __restrict__ q_u8,
    const int64_t* __restrict__ expert_q_offsets,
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
    int b_a8,
    int num_valid_slots,
    int a_row_div,
    int block_size,
    int num_blocks_max) {
  constexpr int kWarpsPerBlock = 4;

  int bid_n = static_cast<int>(blockIdx.x);
  int bid_m = static_cast<int>(blockIdx.y) + static_cast<int>(blockIdx.z) * 65535;
  if (bid_m >= num_blocks_max) return;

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
  int u32_per_kb = b_a8 >> 2;

  for (int sub_m = 0; sub_m < block_size; sub_m += 16) {
    compact_moe_slots_16(
        tid, m_base, sub_m, block_size, num_valid_slots, a_row_div,
        sorted_token_ids, s_slots, s_arows, s_valid_cnt);
    __syncthreads();

    int valid_cnt = s_valid_cnt;
    if (valid_cnt == 0) {
      __syncthreads();
      continue;
    }

    if (active_n) {
      const uint8_t* w_row = exp_q + static_cast<int64_t>(n) * K;
      auto dispatch = [&](auto slots_tag) {
        constexpr int kMaxS = decltype(slots_tag)::value;
        moe_plain8_a8_chunk<kMaxS, OutT>(
            a_i8, a_u32, scale, w_row, exp_srow, topk_weights, out,
            s_slots, s_arows, valid_cnt, n, N, K, num_kb, u32_per_kb, lane);
      };
      if (valid_cnt == 1) dispatch(std::integral_constant<int, 1>{});
      else if (valid_cnt == 2) dispatch(std::integral_constant<int, 2>{});
      else if (valid_cnt <= 4) dispatch(std::integral_constant<int, 4>{});
      else if (valid_cnt <= 8) dispatch(std::integral_constant<int, 8>{});
      else dispatch(std::integral_constant<int, 16>{});
    }
    __syncthreads();
  }
}

template <int MaxSlots, typename InT, typename OutT>
__device__ __forceinline__ void moe_plain8_a16_chunk(
    const InT* __restrict__ x,
    const uint8_t* __restrict__ w_row,
    const float* __restrict__ exp_srow,
    const float* __restrict__ topk_weights,
    OutT* __restrict__ out,
    const int32_t* __restrict__ s_slots,
    const int32_t* __restrict__ s_arows,
    int valid_cnt,
    int n,
    int N,
    int K,
    int lane) {
  bool x_aligned = ((reinterpret_cast<uintptr_t>(x) & ((sizeof(InT) == 4) ? 15u : 7u)) == 0u);
  float acc[MaxSlots];
#pragma unroll
  for (int i = 0; i < MaxSlots; ++i) acc[i] = 0.0f;

  if ((K & 15) == 0 && (reinterpret_cast<uintptr_t>(w_row) & 15u) == 0u) {
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_row);
    int k16 = K >> 4;
    for (int idx = lane; idx < k16; idx += 32) {
      uint4 wv = w_u4[idx];
      uint32_t words[4] = {
          wv.x ^ 0x80808080u, wv.y ^ 0x80808080u,
          wv.z ^ 0x80808080u, wv.w ^ 0x80808080u,
      };
      int k_base = idx << 4;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        uint32_t pw = words[q];
        float w0 = static_cast<float>(static_cast<int8_t>((pw >> 0) & 0xFFu));
        float w1 = static_cast<float>(static_cast<int8_t>((pw >> 8) & 0xFFu));
        float w2 = static_cast<float>(static_cast<int8_t>((pw >> 16) & 0xFFu));
        float w3 = static_cast<float>(static_cast<int8_t>((pw >> 24) & 0xFFu));
        int k_off = k_base + (q << 2);
#pragma unroll
        for (int i = 0; i < MaxSlots; ++i) {
          if (i < valid_cnt) {
            float x0, x1, x2, x3;
            load_moe_f32x4(x + static_cast<int64_t>(s_arows[i]) * K + k_off, x0, x1, x2, x3, x_aligned);
            float a = acc[i];
            a = fmaf(w0, x0, a);
            a = fmaf(w1, x1, a);
            a = fmaf(w2, x2, a);
            a = fmaf(w3, x3, a);
            acc[i] = a;
          }
        }
      }
    }
  } else if ((K & 3) == 0 && (reinterpret_cast<uintptr_t>(w_row) & 3u) == 0u) {
    const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(w_row);
    int k4_len = K >> 2;
    for (int k4 = lane; k4 < k4_len; k4 += 32) {
      uint32_t pw = w_u32[k4] ^ 0x80808080u;
      float w0 = static_cast<float>(static_cast<int8_t>((pw >> 0) & 0xFFu));
      float w1 = static_cast<float>(static_cast<int8_t>((pw >> 8) & 0xFFu));
      float w2 = static_cast<float>(static_cast<int8_t>((pw >> 16) & 0xFFu));
      float w3 = static_cast<float>(static_cast<int8_t>((pw >> 24) & 0xFFu));
      int k = k4 << 2;
#pragma unroll
      for (int i = 0; i < MaxSlots; ++i) {
        if (i < valid_cnt) {
          float x0, x1, x2, x3;
          load_moe_f32x4(x + static_cast<int64_t>(s_arows[i]) * K + k, x0, x1, x2, x3, x_aligned);
          float a = acc[i];
          a = fmaf(w0, x0, a);
          a = fmaf(w1, x1, a);
          a = fmaf(w2, x2, a);
          a = fmaf(w3, x3, a);
          acc[i] = a;
        }
      }
    }
  } else {
    for (int k = lane; k < K; k += 32) {
      float wv = static_cast<float>(static_cast<int>(w_row[k]) - 128);
#pragma unroll
      for (int i = 0; i < MaxSlots; ++i) {
        if (i < valid_cnt) {
          acc[i] = fmaf(wv, load_moe_f32(x, static_cast<int64_t>(s_arows[i]) * K + k), acc[i]);
        }
      }
    }
  }

  float sr = (lane == 0) ? exp_srow[n] : 0.0f;
#pragma unroll
  for (int i = 0; i < MaxSlots; ++i) {
    if (i < valid_cnt) {
      float a = acc[i];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xFFFFFFFFu, a, off);
      if (lane == 0) {
        int32_t slot = s_slots[i];
        float val = sr * a;
        if (topk_weights != nullptr) val *= topk_weights[slot];
        store_moe(out, static_cast<int64_t>(slot) * N + n, val);
      }
    }
  }
}

template <typename InT, typename OutT>
__global__ void moe_plain8_a16_kernel(
    const InT* __restrict__ x,
    const uint8_t* __restrict__ q_u8,
    const int64_t* __restrict__ expert_q_offsets,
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
    int num_valid_slots,
    int a_row_div,
    int block_size,
    int num_blocks_max) {
  constexpr int kWarpsPerBlock = 4;

  int bid_n = static_cast<int>(blockIdx.x);
  int bid_m = static_cast<int>(blockIdx.y) + static_cast<int>(blockIdx.z) * 65535;
  if (bid_m >= num_blocks_max) return;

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
    compact_moe_slots_16(
        tid, m_base, sub_m, block_size, num_valid_slots, a_row_div,
        sorted_token_ids, s_slots, s_arows, s_valid_cnt);
    __syncthreads();

    int valid_cnt = s_valid_cnt;
    if (valid_cnt == 0) {
      __syncthreads();
      continue;
    }

    if (active_n) {
      const uint8_t* w_row = exp_q + static_cast<int64_t>(n) * K;
      auto dispatch = [&](auto slots_tag) {
        constexpr int kMaxS = decltype(slots_tag)::value;
        moe_plain8_a16_chunk<kMaxS, InT, OutT>(
            x, w_row, exp_srow, topk_weights, out,
            s_slots, s_arows, valid_cnt, n, N, K, lane);
      };
      if (valid_cnt == 1) dispatch(std::integral_constant<int, 1>{});
      else if (valid_cnt == 2) dispatch(std::integral_constant<int, 2>{});
      else if (valid_cnt <= 4) dispatch(std::integral_constant<int, 4>{});
      else if (valid_cnt <= 8) dispatch(std::integral_constant<int, 8>{});
      else dispatch(std::integral_constant<int, 16>{});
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
    int64_t a8_block_size,
    const std::optional<torch::Tensor>& sparse_bids = std::nullopt,
    const std::optional<torch::Tensor>& dense_bids = std::nullopt,
    const std::optional<torch::Tensor>& bucket_counts = std::nullopt,
    bool unique_experts_per_token = false) {
  TORCH_CHECK(out.is_cuda() && a_i8.is_cuda() && streams.is_cuda() && s_row.is_cuda(),
              "moe_packed_gemm: inputs must be CUDA");
  TORCH_CHECK(out.is_contiguous(), "moe_packed_gemm: out must be contiguous");
  TORCH_CHECK(out.dim() == 2 && a_i8.dim() == 2 && s_row.dim() == 2,
              "moe_packed_gemm: out, a_i8, and s_row must be 2D");
  TORCH_CHECK(streams.element_size() == 4, "moe_packed_gemm: streams must be 32-bit (u32/i32)");
  TORCH_CHECK(block_size > 0, "moe_packed_gemm: block_size must be > 0, got ", block_size);

  auto a_c = a_i8.contiguous();
  if ((reinterpret_cast<uintptr_t>(a_c.data_ptr()) & 15u) != 0u) {
    a_c = a_c.clone();
  }
  auto sc_c = scale.contiguous();
  auto st_c = s_tok.contiguous();
  auto w_c = streams.contiguous();
  if ((reinterpret_cast<uintptr_t>(w_c.data_ptr()) & 7u) != 0u) {
    w_c = w_c.clone();
  }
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
  int out_dt = moe_dtype_to_code(out.scalar_type());

  c10::cuda::CUDAGuard device_guard(out.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  bool a_aligned16 = ((reinterpret_cast<uintptr_t>(a_c.data_ptr()) & 15u) == 0u);
  bool w_aligned8 = ((reinterpret_cast<uintptr_t>(w_c.data_ptr()) & 7u) == 0u);
  bool mma_ok = ((K % 64) == 0) && ((eff_a8 % 64) == 0) && a_aligned16 && w_aligned8;
  bool use_mma64 = (block_size == 64) && mma_ok;
  bool use_mma16 = (block_size == 16) && mma_ok;

  // Active aligned blocks cannot exceed num_valid_slots (every emitted block holds >=1 slot).
  int64_t grid_blocks = std::min<int64_t>(num_blocks_max, num_valid_slots);

  FITQ_DISPATCH_CODE(code_id, {
    if (use_mma64) {
      int num_n_ctas = static_cast<int>((N + 127) / 128);
      dim3 grid = make_moe_grid3d(num_n_ctas, grid_blocks);
      int k64_per_kb = static_cast<int>(eff_a8 / 64);
      moe_packed_gemm_mma64x128_kernel<kCode><<<grid, dim3(256), 0, stream>>>(
          a_c.data_ptr<int8_t>(), sc_c.data_ptr<float>(), st_c.data_ptr<float>(),
          reinterpret_cast<const uint32_t*>(w_c.data_ptr()),
          expert_offsets_ptr, expert_code_ids_ptr, sr_c.data_ptr<float>(),
          sid_c.data_ptr<int32_t>(), eid_c.data_ptr<int32_t>(), ntp_c.data_ptr<int32_t>(),
          tw_ptr, out.data_ptr(), out_dt,
          static_cast<int>(E), static_cast<int>(N), static_cast<int>(K),
          num_kb, k64_per_kb, static_cast<int>(num_valid_slots), static_cast<int>(a_row_div),
          static_cast<int>(grid_blocks), unit_f);
    } else if (use_mma16) {
      int k64_per_kb = static_cast<int>(eff_a8 / 64);
      int dev_idx = out.device().index();
      int sm_count = fitq2_get_effective_sm_count(dev_idx);
      bool buckets_provided =
          sparse_bids.has_value() && dense_bids.has_value() && bucket_counts.has_value();
      bool do_hybrid = use_moe_hybrid16(num_kb, k64_per_kb, grid_blocks, sm_count, buckets_provided);
      bool skip_mma =
          do_hybrid && ((num_valid_slots < 3) || (unique_experts_per_token && num_valid_tokens <= 2));
      bool has_compacted = do_hybrid && buckets_provided;

      torch::Tensor sp_bids_c, dn_bids_c, bcnt_c;
      const int32_t* sp_map_ptr = nullptr;
      const int32_t* sp_cnt_ptr = nullptr;
      const int32_t* dn_map_ptr = nullptr;
      const int32_t* dn_cnt_ptr = nullptr;
      int64_t sparse_grid_blocks = grid_blocks;
      int64_t dense_grid_blocks = grid_blocks;
      if (has_compacted) {
        TORCH_CHECK(sparse_bids->is_cuda() && dense_bids->is_cuda() && bucket_counts->is_cuda(),
                    "moe_packed_gemm: sparse_bids, dense_bids, and bucket_counts must be CUDA");
        sp_bids_c = sparse_bids->to(torch::kInt32).contiguous();
        dn_bids_c = dense_bids->to(torch::kInt32).contiguous();
        bcnt_c = bucket_counts->to(torch::kInt32).contiguous();
        TORCH_CHECK(bcnt_c.numel() >= 2,
                    "moe_packed_gemm: bucket_counts must have at least 2 elements");
        sp_map_ptr = sp_bids_c.data_ptr<int32_t>();
        sp_cnt_ptr = bcnt_c.data_ptr<int32_t>();
        dn_map_ptr = dn_bids_c.data_ptr<int32_t>();
        dn_cnt_ptr = bcnt_c.data_ptr<int32_t>() + 1;
        sparse_grid_blocks = std::min<int64_t>(grid_blocks, sp_bids_c.numel());
        dense_grid_blocks =
            std::min<int64_t>(dn_bids_c.numel(), std::max<int64_t>(1, num_valid_slots / 3));
        if (dense_grid_blocks == 0) {
          skip_mma = true;
        }
      }

      bool run_sparse = do_hybrid && (sparse_grid_blocks > 0);
      int min_valid = do_hybrid ? 3 : 1;
      bool do_split4 = use_mma16x32_split4(
          K, num_kb, k64_per_kb, grid_blocks, sm_count, has_compacted, dense_grid_blocks);

      cudaStream_t mma_stream = stream;
      MoeAuxStreamState* aux = nullptr;
      if (run_sparse && !skip_mma) {
        auto& st = get_moe_aux_stream(dev_idx, stream);
        if (st.stream != nullptr) {
          aux = &st;
          mma_stream = st.stream;
          TORCH_CHECK(cudaEventRecord(aux->ev_fork, stream) == cudaSuccess,
                      "moe: cudaEventRecord(ev_fork) failed");
          TORCH_CHECK(cudaStreamWaitEvent(mma_stream, aux->ev_fork, 0) == cudaSuccess,
                      "moe: cudaStreamWaitEvent(ev_fork) failed");
        }
      }

      // Launch dense MMA first on aux_stream (longest-job-first), then sparse16 on main stream
      // so tiny sparse CTAs backfill any partial wave on the same SMs concurrently.
      if (!skip_mma) {
        if (do_split4) {
          int num_n_ctas = static_cast<int>((N + 31) / 32);
          dim3 grid = make_moe_grid3d(num_n_ctas, dense_grid_blocks);
          moe_packed_gemm_mma16x32_split4_kernel<kCode><<<grid, dim3(128), 0, mma_stream>>>(
              a_c.data_ptr<int8_t>(), sc_c.data_ptr<float>(), st_c.data_ptr<float>(),
              reinterpret_cast<const uint32_t*>(w_c.data_ptr()),
              expert_offsets_ptr, expert_code_ids_ptr, sr_c.data_ptr<float>(),
              sid_c.data_ptr<int32_t>(), eid_c.data_ptr<int32_t>(), ntp_c.data_ptr<int32_t>(),
              tw_ptr, out.data_ptr(), out_dt,
              static_cast<int>(E), static_cast<int>(N), static_cast<int>(K),
              num_kb, static_cast<int>(num_valid_slots), static_cast<int>(a_row_div),
              static_cast<int>(dense_grid_blocks), unit_f, min_valid,
              dn_map_ptr, dn_cnt_ptr);
        } else {
          int num_n_ctas = static_cast<int>((N + 127) / 128);
          dim3 grid = make_moe_grid3d(num_n_ctas, dense_grid_blocks);
          moe_packed_gemm_mma16x128_kernel<kCode><<<grid, dim3(128), 0, mma_stream>>>(
              a_c.data_ptr<int8_t>(), sc_c.data_ptr<float>(), st_c.data_ptr<float>(),
              reinterpret_cast<const uint32_t*>(w_c.data_ptr()),
              expert_offsets_ptr, expert_code_ids_ptr, sr_c.data_ptr<float>(),
              sid_c.data_ptr<int32_t>(), eid_c.data_ptr<int32_t>(), ntp_c.data_ptr<int32_t>(),
              tw_ptr, out.data_ptr(), out_dt,
              static_cast<int>(E), static_cast<int>(N), static_cast<int>(K),
              num_kb, k64_per_kb, static_cast<int>(num_valid_slots), static_cast<int>(a_row_div),
              static_cast<int>(dense_grid_blocks), unit_f, min_valid,
              dn_map_ptr, dn_cnt_ptr);
        }
      }

      if (run_sparse) {
        constexpr bool kSingleNt = (FitqCodeTraits<kCode>::kW >= 16);
        int splits = choose_moe_gemv_splits(
            K, num_kb, num_nt, sparse_grid_blocks, kSingleNt, sm_count);
        if (splits > 1 && num_kb < splits) splits = 1;
        int groups = 4 / splits;
        int nts_per_cta = kSingleNt ? groups : (groups * 2);
        int num_n_sp = static_cast<int>((num_nt + nts_per_cta - 1) / nts_per_cta);
        dim3 grid_sp = make_moe_grid3d(num_n_sp, sparse_grid_blocks);
        auto launch_sp = [&](auto splits_tag) {
          constexpr int kSp = decltype(splits_tag)::value;
          moe_packed_gemv_sparse16_kernel<kCode, kSp><<<grid_sp, 128, 0, stream>>>(
              a_c.data_ptr<int8_t>(), sc_c.data_ptr<float>(), st_c.data_ptr<float>(),
              reinterpret_cast<const uint32_t*>(w_c.data_ptr()),
              expert_offsets_ptr, expert_code_ids_ptr, sr_c.data_ptr<float>(),
              sid_c.data_ptr<int32_t>(), eid_c.data_ptr<int32_t>(), ntp_c.data_ptr<int32_t>(),
              tw_ptr, out.data_ptr(), out_dt,
              static_cast<int>(E), static_cast<int>(N), static_cast<int>(K),
              num_kb, static_cast<int>(num_valid_slots), static_cast<int>(a_row_div),
              static_cast<int>(sparse_grid_blocks), unit_f,
              sp_map_ptr, sp_cnt_ptr);
        };
        if (splits == 4) launch_sp(std::integral_constant<int, 4>{});
        else if (splits == 2) launch_sp(std::integral_constant<int, 2>{});
        else launch_sp(std::integral_constant<int, 1>{});
      }

      if (aux != nullptr) {
        TORCH_CHECK(cudaEventRecord(aux->ev_join, mma_stream) == cudaSuccess,
                    "moe: cudaEventRecord(ev_join) failed");
        TORCH_CHECK(cudaStreamWaitEvent(stream, aux->ev_join, 0) == cudaSuccess,
                    "moe: cudaStreamWaitEvent(ev_join) failed");
      }
    } else {
      // Adaptive CTA Split-K in {1, 2, 4} + kSingleNt (T::kW >= 16) + kBlock4 specialization.
      constexpr bool kSingleNt = (FitqCodeTraits<kCode>::kW >= 16);
      int kt_per_kb = static_cast<int>(eff_a8 / 16);
      int sm_count = fitq2_get_effective_sm_count(out.device().index());
      int splits = choose_moe_gemv_splits(K, num_kb, num_nt, grid_blocks, kSingleNt, sm_count);
      int groups = 4 / splits;
      int nts_per_cta = kSingleNt ? groups : (groups * 2);
      int num_n_ctas = static_cast<int>((num_nt + nts_per_cta - 1) / nts_per_cta);
      dim3 grid = make_moe_grid3d(num_n_ctas, grid_blocks);
      bool block4 = (block_size <= 4) && (kt_per_kb == 8) && (splits == 1 || num_kb >= splits);

      auto launch_gemv = [&](auto splits_tag, auto b4_tag) {
        constexpr int kSp = decltype(splits_tag)::value;
        constexpr bool kB4 = decltype(b4_tag)::value;
        moe_packed_gemv_kernel<kCode, kSp, kB4><<<grid, 128, 0, stream>>>(
            a_c.data_ptr<int8_t>(), sc_c.data_ptr<float>(), st_c.data_ptr<float>(),
            reinterpret_cast<const uint32_t*>(w_c.data_ptr()),
            expert_offsets_ptr, expert_code_ids_ptr, sr_c.data_ptr<float>(),
            sid_c.data_ptr<int32_t>(), eid_c.data_ptr<int32_t>(), ntp_c.data_ptr<int32_t>(),
            tw_ptr, out.data_ptr(), out_dt,
            static_cast<int>(E), static_cast<int>(N), static_cast<int>(K),
            num_kb, kt_per_kb, static_cast<int>(num_valid_slots), static_cast<int>(a_row_div),
            static_cast<int>(block_size), static_cast<int>(grid_blocks), unit_f);
      };
      auto dispatch_b4 = [&](auto splits_tag) {
        if (block4) launch_gemv(splits_tag, std::true_type{});
        else launch_gemv(splits_tag, std::false_type{});
      };
      if (splits == 4) dispatch_b4(std::integral_constant<int, 4>{});
      else if (splits == 2) dispatch_b4(std::integral_constant<int, 2>{});
      else dispatch_b4(std::integral_constant<int, 1>{});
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
    c10::ScalarType out_dtype,
    const std::optional<torch::Tensor>& sparse_bids,
    const std::optional<torch::Tensor>& dense_bids,
    const std::optional<torch::Tensor>& bucket_counts,
    bool unique_experts_per_token) {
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
      num_valid_tokens, top_k, a_row_div, block_size, code_id, unit, a8_block_size,
      sparse_bids, dense_bids, bucket_counts, unique_experts_per_token);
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

void moe_packed_gemm_mixed_fused_into(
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
    int64_t code_mask,
    const std::vector<double>& code_units,
    int64_t a8_block_size,
    const std::optional<torch::Tensor>& sparse_bids,
    const std::optional<torch::Tensor>& dense_bids,
    const std::optional<torch::Tensor>& bucket_counts,
    bool unique_experts_per_token) {
  TORCH_CHECK(out.is_cuda() && a_i8.is_cuda() && streams_flat.is_cuda() && s_row.is_cuda() &&
                  expert_stream_offsets.is_cuda() && expert_code_ids.is_cuda(),
              "moe_packed_gemm_mixed_fused_into: inputs must be CUDA");
  TORCH_CHECK(out.is_contiguous(), "moe_packed_gemm_mixed_fused_into: out must be contiguous");
  TORCH_CHECK(out.dim() == 2 && a_i8.dim() == 2 && s_row.dim() == 2,
              "moe_packed_gemm_mixed_fused_into: out, a_i8, and s_row must be 2D");
  TORCH_CHECK(streams_flat.element_size() == 4,
              "moe_packed_gemm_mixed_fused_into: streams_flat must be 32-bit (u32/i32)");
  TORCH_CHECK(block_size > 0,
              "moe_packed_gemm_mixed_fused_into: block_size must be > 0, got ", block_size);
  TORCH_CHECK(code_mask >= 0 && (code_mask & ~static_cast<int64_t>(0x7FFF)) == 0,
              "moe_packed_gemm_mixed_fused_into: invalid code_mask=", code_mask);
  TORCH_CHECK(code_units.size() == 15,
              "moe_packed_gemm_mixed_fused_into: code_units must have length 15, got ",
              code_units.size());

  uint32_t mask = static_cast<uint32_t>(code_mask);
  if (mask == 0u) return;

  auto a_c = a_i8.contiguous();
  if ((reinterpret_cast<uintptr_t>(a_c.data_ptr()) & 15u) != 0u) {
    a_c = a_c.clone();
  }
  auto sc_c = scale.contiguous();
  auto st_c = s_tok.contiguous();
  auto w_c = streams_flat.contiguous();
  if ((reinterpret_cast<uintptr_t>(w_c.data_ptr()) & 7u) != 0u) {
    w_c = w_c.clone();
  }
  auto sr_c = s_row.contiguous();
  auto sid_c = sorted_token_ids.to(torch::kInt32).contiguous();
  auto eid_c = expert_ids.to(torch::kInt32).contiguous();
  auto ntp_c = num_tokens_post_padded.to(torch::kInt32).contiguous();
  auto off_c = expert_stream_offsets.to(torch::kInt64).contiguous();
  auto cid_c = expert_code_ids.to(torch::kInt32).contiguous();

  TORCH_CHECK(a_c.scalar_type() == torch::kInt8, "moe_packed_gemm_mixed_fused_into: a_i8 must be int8");
  TORCH_CHECK(sc_c.scalar_type() == torch::kFloat32, "moe_packed_gemm_mixed_fused_into: scale must be float32");
  TORCH_CHECK(st_c.scalar_type() == torch::kFloat32, "moe_packed_gemm_mixed_fused_into: s_tok must be float32");
  TORCH_CHECK(sr_c.scalar_type() == torch::kFloat32, "moe_packed_gemm_mixed_fused_into: s_row must be float32");

  int64_t E = sr_c.size(0);
  int64_t N = out.size(1);
  int64_t K = a_c.size(1);
  TORCH_CHECK(sr_c.size(1) == N, "moe_packed_gemm_mixed_fused_into: s_row.size(1) != N");
  TORCH_CHECK(off_c.numel() == E && cid_c.numel() == E,
              "moe_packed_gemm_mixed_fused_into: offset/code tensors must have length E=", E);
  TORCH_CHECK((K % 16) == 0 && (N % 16) == 0,
              "moe_packed_gemm_mixed_fused_into: K and N must be multiples of 16");

  int64_t num_valid_slots = num_valid_tokens * top_k;
  int64_t num_blocks_max = eid_c.size(0);
  TORCH_CHECK(out.size(0) >= num_valid_slots,
              "moe_packed_gemm_mixed_fused_into: out.size(0) < num_valid_slots");
  if (num_valid_slots == 0 || num_blocks_max == 0 || N == 0) return;

  const float* tw_ptr = nullptr;
  torch::Tensor tw_c;
  if (topk_weights.has_value()) {
    tw_c = topk_weights->to(torch::kFloat32).contiguous();
    tw_ptr = tw_c.data_ptr<float>();
  }

  int64_t eff_a8 = (a8_block_size <= 0) ? K : a8_block_size;
  TORCH_CHECK((eff_a8 % 16) == 0 && (K % eff_a8) == 0,
              "moe_packed_gemm_mixed_fused_into: eff_a8 must be multiple of 16 dividing K");
  int num_kb = static_cast<int>(K / eff_a8);
  int64_t num_nt = N / 16;
  int out_dt = moe_dtype_to_code(out.scalar_type());
  int64_t grid_blocks = std::min<int64_t>(num_blocks_max, num_valid_slots);

  FitqCodeUnits units{};
  for (int i = 0; i < 15; ++i) {
    units.u[i] = static_cast<float>(code_units[i]);
  }

  c10::cuda::CUDAGuard device_guard(out.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  bool a_aligned16 = ((reinterpret_cast<uintptr_t>(a_c.data_ptr()) & 15u) == 0u);
  bool w_aligned8 = ((reinterpret_cast<uintptr_t>(w_c.data_ptr()) & 7u) == 0u);
  bool mma_ok = ((K % 64) == 0) && ((eff_a8 % 64) == 0) && a_aligned16 && w_aligned8;
  bool use_mma64 = (block_size == 64) && mma_ok;
  bool use_mma16 = (block_size == 16) && mma_ok;

  const auto* a_ptr = a_c.data_ptr<int8_t>();
  const auto* sc_ptr = sc_c.data_ptr<float>();
  const auto* st_ptr = st_c.data_ptr<float>();
  const auto* w_ptr = reinterpret_cast<const uint32_t*>(w_c.data_ptr());
  const auto* off_ptr = off_c.data_ptr<int64_t>();
  const auto* cid_ptr = cid_c.data_ptr<int32_t>();
  const auto* sr_ptr = sr_c.data_ptr<float>();
  const auto* sid_ptr = sid_c.data_ptr<int32_t>();
  const auto* eid_ptr = eid_c.data_ptr<int32_t>();
  const auto* ntp_ptr = ntp_c.data_ptr<int32_t>();
  void* out_ptr = out.data_ptr();

  if (use_mma64) {
    int num_n_ctas = static_cast<int>((N + 127) / 128);
    dim3 grid = make_moe_grid3d(num_n_ctas, grid_blocks);
    int k64_per_kb = static_cast<int>(eff_a8 / 64);
    auto launch_mma64_single = [&](int cid) {
      FITQ_DISPATCH_CODE(cid, {
        moe_packed_gemm_mma64x128_kernel<kCode><<<grid, dim3(256), 0, stream>>>(
            a_ptr, sc_ptr, st_ptr, w_ptr, off_ptr, cid_ptr, sr_ptr,
            sid_ptr, eid_ptr, ntp_ptr, tw_ptr, out_ptr, out_dt,
            static_cast<int>(E), static_cast<int>(N), static_cast<int>(K),
            num_kb, k64_per_kb, static_cast<int>(num_valid_slots), static_cast<int>(a_row_div),
            static_cast<int>(grid_blocks), units.u[cid]);
      });
    };
    auto launch_mma64_band = [&](auto band_tag) {
      constexpr int kBand = decltype(band_tag)::value;
      moe_packed_gemm_mma64x128_mixed_band_kernel<kBand><<<grid, dim3(256), 0, stream>>>(
          a_ptr, sc_ptr, st_ptr, w_ptr, off_ptr, cid_ptr, sr_ptr,
          sid_ptr, eid_ptr, ntp_ptr, tw_ptr, out_ptr, out_dt,
          static_cast<int>(E), static_cast<int>(N), static_cast<int>(K),
          num_kb, static_cast<int>(num_valid_slots), static_cast<int>(a_row_div),
          static_cast<int>(grid_blocks), units);
    };

    if ((mask & (mask - 1u)) == 0u) {
      launch_mma64_single(__builtin_ctz(mask));
    } else if (k64_per_kb == 2 && num_kb > 1 && (mask & ~kBandMid2Mask) == 0u) {
      launch_mma64_band(std::integral_constant<int, BAND_MID2>{});
    } else if (k64_per_kb == 2 && num_kb > 1 && (mask & ~kBandMid3Mask) == 0u) {
      launch_mma64_band(std::integral_constant<int, BAND_MID3>{});
    } else if (k64_per_kb == 2 && num_kb > 1 && (mask & ~kBandCore4Mask) == 0u) {
      launch_mma64_band(std::integral_constant<int, BAND_CORE4>{});
    } else if (k64_per_kb == 2 && num_kb > 1 && (mask & ~kBandHi3Mask) == 0u) {
      launch_mma64_band(std::integral_constant<int, BAND_HI3>{});
    } else if (k64_per_kb == 2 && num_kb > 1 && (mask & ~kBandAudio3Mask) == 0u) {
      launch_mma64_band(std::integral_constant<int, BAND_AUDIO3>{});
    } else {
      for (int cid = 0; cid < 15; ++cid) {
        if (mask & (1u << cid)) launch_mma64_single(cid);
      }
    }
    return;
  }

  if (use_mma16) {
    int k64_per_kb = static_cast<int>(eff_a8 / 64);
    int dev_idx = out.device().index();
    int sm_count = fitq2_get_effective_sm_count(dev_idx);
    bool buckets_provided =
        sparse_bids.has_value() && dense_bids.has_value() && bucket_counts.has_value();
    bool do_hybrid = use_moe_hybrid16(num_kb, k64_per_kb, grid_blocks, sm_count, buckets_provided);
    bool skip_mma =
        do_hybrid && ((num_valid_slots < 3) || (unique_experts_per_token && num_valid_tokens <= 2));
    bool has_compacted = do_hybrid && buckets_provided;

    torch::Tensor sp_bids_c, dn_bids_c, bcnt_c;
    const int32_t* sp_map_ptr = nullptr;
    const int32_t* sp_cnt_ptr = nullptr;
    const int32_t* dn_map_ptr = nullptr;
    const int32_t* dn_cnt_ptr = nullptr;
    int64_t sparse_grid_blocks = grid_blocks;
    int64_t dense_grid_blocks = grid_blocks;
    if (has_compacted) {
      TORCH_CHECK(sparse_bids->is_cuda() && dense_bids->is_cuda() && bucket_counts->is_cuda(),
                  "moe_packed_gemm_mixed_fused_into: sparse_bids, dense_bids, and bucket_counts must be CUDA");
      sp_bids_c = sparse_bids->to(torch::kInt32).contiguous();
      dn_bids_c = dense_bids->to(torch::kInt32).contiguous();
      bcnt_c = bucket_counts->to(torch::kInt32).contiguous();
      TORCH_CHECK(bcnt_c.numel() >= 2,
                  "moe_packed_gemm_mixed_fused_into: bucket_counts must have at least 2 elements");
      sp_map_ptr = sp_bids_c.data_ptr<int32_t>();
      sp_cnt_ptr = bcnt_c.data_ptr<int32_t>();
      dn_map_ptr = dn_bids_c.data_ptr<int32_t>();
      dn_cnt_ptr = bcnt_c.data_ptr<int32_t>() + 1;
      sparse_grid_blocks = std::min<int64_t>(grid_blocks, sp_bids_c.numel());
      dense_grid_blocks = std::min<int64_t>(dn_bids_c.numel(), std::max<int64_t>(1, num_valid_slots / 3));
      if (dense_grid_blocks == 0) {
        skip_mma = true;
      }
    }

    bool run_sparse = do_hybrid && (sparse_grid_blocks > 0);
    int min_valid = do_hybrid ? 3 : 1;
    bool do_split4 = use_mma16x32_split4(
        K, num_kb, k64_per_kb, grid_blocks, sm_count, has_compacted, dense_grid_blocks);
    int num_n_ctas = do_split4 ? static_cast<int>((N + 31) / 32) : static_cast<int>((N + 127) / 128);
    dim3 grid_mma = make_moe_grid3d(num_n_ctas, std::max<int64_t>(1, dense_grid_blocks));

    cudaStream_t mma_stream = stream;
    MoeAuxStreamState* aux = nullptr;
    if (run_sparse && !skip_mma) {
      auto& st = get_moe_aux_stream(dev_idx, stream);
      if (st.stream != nullptr) {
        aux = &st;
        mma_stream = st.stream;
        TORCH_CHECK(cudaEventRecord(aux->ev_fork, stream) == cudaSuccess,
                    "moe: cudaEventRecord(ev_fork) failed");
        TORCH_CHECK(cudaStreamWaitEvent(mma_stream, aux->ev_fork, 0) == cudaSuccess,
                    "moe: cudaStreamWaitEvent(ev_fork) failed");
      }
    }

    auto launch_mma16_single = [&](int cid) {
      FITQ_DISPATCH_CODE(cid, {
        if (!skip_mma) {
          if (do_split4) {
            moe_packed_gemm_mma16x32_split4_kernel<kCode><<<grid_mma, dim3(128), 0, mma_stream>>>(
                a_ptr, sc_ptr, st_ptr, w_ptr, off_ptr, cid_ptr, sr_ptr,
                sid_ptr, eid_ptr, ntp_ptr, tw_ptr, out_ptr, out_dt,
                static_cast<int>(E), static_cast<int>(N), static_cast<int>(K),
                num_kb, static_cast<int>(num_valid_slots), static_cast<int>(a_row_div),
                static_cast<int>(dense_grid_blocks), units.u[cid], min_valid,
                dn_map_ptr, dn_cnt_ptr);
          } else {
            moe_packed_gemm_mma16x128_kernel<kCode><<<grid_mma, dim3(128), 0, mma_stream>>>(
                a_ptr, sc_ptr, st_ptr, w_ptr, off_ptr, cid_ptr, sr_ptr,
                sid_ptr, eid_ptr, ntp_ptr, tw_ptr, out_ptr, out_dt,
                static_cast<int>(E), static_cast<int>(N), static_cast<int>(K),
                num_kb, k64_per_kb, static_cast<int>(num_valid_slots), static_cast<int>(a_row_div),
                static_cast<int>(dense_grid_blocks), units.u[cid], min_valid,
                dn_map_ptr, dn_cnt_ptr);
          }
        }
        if (run_sparse) {
          constexpr bool kSingleNt = (FitqCodeTraits<kCode>::kW >= 16);
          int splits = choose_moe_gemv_splits(
              K, num_kb, num_nt, sparse_grid_blocks, kSingleNt, sm_count);
          if (splits > 1 && num_kb < splits) splits = 1;
          int groups = 4 / splits;
          int nts_per_cta = kSingleNt ? groups : (groups * 2);
          int num_n_sp = static_cast<int>((num_nt + nts_per_cta - 1) / nts_per_cta);
          dim3 grid_sp = make_moe_grid3d(num_n_sp, sparse_grid_blocks);
          auto launch_sp = [&](auto splits_tag) {
            constexpr int kSp = decltype(splits_tag)::value;
            moe_packed_gemv_sparse16_kernel<kCode, kSp><<<grid_sp, 128, 0, stream>>>(
                a_ptr, sc_ptr, st_ptr, w_ptr, off_ptr, cid_ptr, sr_ptr,
                sid_ptr, eid_ptr, ntp_ptr, tw_ptr, out_ptr, out_dt,
                static_cast<int>(E), static_cast<int>(N), static_cast<int>(K),
                num_kb, static_cast<int>(num_valid_slots), static_cast<int>(a_row_div),
                static_cast<int>(sparse_grid_blocks), units.u[cid],
                sp_map_ptr, sp_cnt_ptr);
          };
          if (splits == 4) launch_sp(std::integral_constant<int, 4>{});
          else if (splits == 2) launch_sp(std::integral_constant<int, 2>{});
          else launch_sp(std::integral_constant<int, 1>{});
        }
      });
    };

    auto launch_mma16_band = [&](auto band_tag) {
      constexpr int kBand = decltype(band_tag)::value;
      if (!skip_mma) {
        if (do_split4) {
          moe_packed_gemm_mma16x32_split4_mixed_band_kernel<kBand><<<grid_mma, dim3(128), 0, mma_stream>>>(
              a_ptr, sc_ptr, st_ptr, w_ptr, off_ptr, cid_ptr, sr_ptr,
              sid_ptr, eid_ptr, ntp_ptr, tw_ptr, out_ptr, out_dt,
              static_cast<int>(E), static_cast<int>(N), static_cast<int>(K),
              num_kb, static_cast<int>(num_valid_slots), static_cast<int>(a_row_div),
              static_cast<int>(dense_grid_blocks), units, min_valid,
              dn_map_ptr, dn_cnt_ptr);
        } else {
          moe_packed_gemm_mma16x128_mixed_band_kernel<kBand><<<grid_mma, dim3(128), 0, mma_stream>>>(
              a_ptr, sc_ptr, st_ptr, w_ptr, off_ptr, cid_ptr, sr_ptr,
              sid_ptr, eid_ptr, ntp_ptr, tw_ptr, out_ptr, out_dt,
              static_cast<int>(E), static_cast<int>(N), static_cast<int>(K),
              num_kb, k64_per_kb, static_cast<int>(num_valid_slots), static_cast<int>(a_row_div),
              static_cast<int>(dense_grid_blocks), units, min_valid,
              dn_map_ptr, dn_cnt_ptr);
        }
      }
      if (run_sparse) {
        constexpr bool kSingleNt = moe_band_is_single_nt<kBand>();
        int splits = choose_moe_gemv_splits(
            K, num_kb, num_nt, sparse_grid_blocks, kSingleNt, sm_count);
        if (splits > 1 && num_kb < splits) splits = 1;
        int groups = 4 / splits;
        int nts_per_cta = kSingleNt ? groups : (groups * 2);
        int num_n_sp = static_cast<int>((num_nt + nts_per_cta - 1) / nts_per_cta);
        dim3 grid_sp = make_moe_grid3d(num_n_sp, sparse_grid_blocks);
        auto launch_sp = [&](auto splits_tag) {
          constexpr int kSp = decltype(splits_tag)::value;
          moe_packed_gemv_sparse16_mixed_band_kernel<kBand, kSp><<<grid_sp, 128, 0, stream>>>(
              a_ptr, sc_ptr, st_ptr, w_ptr, off_ptr, cid_ptr, sr_ptr,
              sid_ptr, eid_ptr, ntp_ptr, tw_ptr, out_ptr, out_dt,
              static_cast<int>(E), static_cast<int>(N), static_cast<int>(K),
              num_kb, static_cast<int>(num_valid_slots), static_cast<int>(a_row_div),
              static_cast<int>(sparse_grid_blocks), units,
              sp_map_ptr, sp_cnt_ptr);
        };
        if (splits == 4) launch_sp(std::integral_constant<int, 4>{});
        else if (splits == 2) launch_sp(std::integral_constant<int, 2>{});
        else launch_sp(std::integral_constant<int, 1>{});
      }
    };

    if ((mask & (mask - 1u)) == 0u) {
      launch_mma16_single(__builtin_ctz(mask));
    } else if (k64_per_kb == 2 && (mask & ~kBandMid2Mask) == 0u) {
      launch_mma16_band(std::integral_constant<int, BAND_MID2>{});
    } else if (k64_per_kb == 2 && (mask & ~kBandMid3Mask) == 0u) {
      launch_mma16_band(std::integral_constant<int, BAND_MID3>{});
    } else if (k64_per_kb == 2 && (mask & ~kBandCore4Mask) == 0u) {
      launch_mma16_band(std::integral_constant<int, BAND_CORE4>{});
    } else if (k64_per_kb == 2 && (mask & ~kBandHi3Mask) == 0u) {
      launch_mma16_band(std::integral_constant<int, BAND_HI3>{});
    } else if (k64_per_kb == 2 && (mask & ~kBandAudio3Mask) == 0u) {
      launch_mma16_band(std::integral_constant<int, BAND_AUDIO3>{});
    } else {
      for (int cid = 0; cid < 15; ++cid) {
        if (mask & (1u << cid)) launch_mma16_single(cid);
      }
    }

    if (aux != nullptr) {
      TORCH_CHECK(cudaEventRecord(aux->ev_join, mma_stream) == cudaSuccess,
                  "moe: cudaEventRecord(ev_join) failed");
      TORCH_CHECK(cudaStreamWaitEvent(stream, aux->ev_join, 0) == cudaSuccess,
                  "moe: cudaStreamWaitEvent(ev_join) failed");
    }
    return;
  }

  int kt_per_kb = static_cast<int>(eff_a8 / 16);
  int sm_count = fitq2_get_effective_sm_count(out.device().index());
  bool block4_base = (block_size <= 4) && (kt_per_kb == 8);

  auto launch_single = [&](int cid) {
    FITQ_DISPATCH_CODE(cid, {
      constexpr bool kSingleNt = (FitqCodeTraits<kCode>::kW >= 16);
      int splits = choose_moe_gemv_splits(K, num_kb, num_nt, grid_blocks, kSingleNt, sm_count);
      bool block4 = block4_base && (splits == 1 || num_kb >= splits);
      int groups = 4 / splits;
      int nts_per_cta = kSingleNt ? groups : (groups * 2);
      int num_n_ctas = static_cast<int>((num_nt + nts_per_cta - 1) / nts_per_cta);
      dim3 grid = make_moe_grid3d(num_n_ctas, grid_blocks);

      auto run_single = [&](auto splits_tag, auto b4_tag) {
        constexpr int kSp = decltype(splits_tag)::value;
        constexpr bool kB4 = decltype(b4_tag)::value;
        moe_packed_gemv_kernel<kCode, kSp, kB4><<<grid, 128, 0, stream>>>(
            a_ptr, sc_ptr, st_ptr, w_ptr, off_ptr, cid_ptr, sr_ptr,
            sid_ptr, eid_ptr, ntp_ptr, tw_ptr, out_ptr, out_dt,
            static_cast<int>(E), static_cast<int>(N), static_cast<int>(K),
            num_kb, kt_per_kb, static_cast<int>(num_valid_slots), static_cast<int>(a_row_div),
            static_cast<int>(block_size), static_cast<int>(grid_blocks), units.u[cid]);
      };
      auto dispatch_b4 = [&](auto splits_tag) {
        if (block4) run_single(splits_tag, std::true_type{});
        else run_single(splits_tag, std::false_type{});
      };
      if (splits == 4) dispatch_b4(std::integral_constant<int, 4>{});
      else if (splits == 2) dispatch_b4(std::integral_constant<int, 2>{});
      else dispatch_b4(std::integral_constant<int, 1>{});
    });
  };

  auto launch_band = [&](auto band_tag) {
    constexpr int kBand = decltype(band_tag)::value;
    constexpr bool kSingleNt = moe_band_is_single_nt<kBand>();
    int splits = choose_moe_gemv_splits(K, num_kb, num_nt, grid_blocks, kSingleNt, sm_count);
    bool block4 = block4_base && (splits == 1 || num_kb >= splits);
    int groups = 4 / splits;
    int nts_per_cta = kSingleNt ? groups : (groups * 2);
    int num_n_ctas = static_cast<int>((num_nt + nts_per_cta - 1) / nts_per_cta);
    dim3 grid = make_moe_grid3d(num_n_ctas, grid_blocks);

    auto run_band = [&](auto splits_tag, auto b4_tag) {
      constexpr int kSp = decltype(splits_tag)::value;
      constexpr bool kB4 = decltype(b4_tag)::value;
      moe_packed_gemv_mixed_band_kernel<kBand, kSp, kB4><<<grid, 128, 0, stream>>>(
          a_ptr, sc_ptr, st_ptr, w_ptr, off_ptr, cid_ptr, sr_ptr,
          sid_ptr, eid_ptr, ntp_ptr, tw_ptr, out_ptr, out_dt,
          static_cast<int>(E), static_cast<int>(N), static_cast<int>(K),
          num_kb, kt_per_kb, static_cast<int>(num_valid_slots), static_cast<int>(a_row_div),
          static_cast<int>(block_size), static_cast<int>(grid_blocks), units);
    };
    auto dispatch_b4 = [&](auto splits_tag) {
      if (block4) run_band(splits_tag, std::true_type{});
      else run_band(splits_tag, std::false_type{});
    };
    if (splits == 4) dispatch_b4(std::integral_constant<int, 4>{});
    else if (splits == 2) dispatch_b4(std::integral_constant<int, 2>{});
    else dispatch_b4(std::integral_constant<int, 1>{});
  };

  // Single-code fast path (zero fused switch overhead).
  if ((mask & (mask - 1u)) == 0u) {
    int cid = __builtin_ctz(mask);
    launch_single(cid);
    return;
  }

  // Single-launch fused multi-code band selection (tightest L1-resident kSingleNt bands first).
  if ((mask & ~kBandMid2Mask) == 0u) {
    launch_band(std::integral_constant<int, BAND_MID2>{});
  } else if ((mask & ~kBandMid3Mask) == 0u) {
    launch_band(std::integral_constant<int, BAND_MID3>{});
  } else if ((mask & ~kBandCore4Mask) == 0u) {
    launch_band(std::integral_constant<int, BAND_CORE4>{});
  } else if ((mask & ~kBandHi3Mask) == 0u) {
    launch_band(std::integral_constant<int, BAND_HI3>{});
  } else if ((mask & ~kBandAudio3Mask) == 0u) {
    launch_band(std::integral_constant<int, BAND_AUDIO3>{});
  } else if ((mask & ~kBandMid8Mask) == 0u) {
    launch_band(std::integral_constant<int, BAND_MID8>{});
  } else if ((mask & ~kBandLow8Mask) == 0u) {
    launch_band(std::integral_constant<int, BAND_LOW8>{});
  } else if ((mask & ~kBandHigh5Mask) == 0u) {
    launch_band(std::integral_constant<int, BAND_HIGH5>{});
  } else {
    // General fallback for arbitrary cross-band combinations.
    for (int cid = 0; cid < 15; ++cid) {
      if (mask & (1u << cid)) launch_single(cid);
    }
  }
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
  int num_n_ctas = static_cast<int>((num_nt + 1) / 2);  // kNtsPerCta = 2
  dim3 grid = make_moe_grid3d(num_n_ctas, num_blocks_max);
  float unit_f = static_cast<float>(unit);

  c10::cuda::CUDAGuard device_guard(out.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  FITQ_DISPATCH_CODE(target_code_id, {
    moe_packed_a16_gemm_kernel<kCode><<<grid, 256, 0, stream>>>(
        x_c.data_ptr(), in_dt,
        reinterpret_cast<const uint32_t*>(w_c.data_ptr()),
        off_ptr, cid_ptr, sr_c.data_ptr<float>(),
        sid_c.data_ptr<int32_t>(), eid_c.data_ptr<int32_t>(), ntp_c.data_ptr<int32_t>(),
        tw_ptr, out.data_ptr(), out_dt,
        static_cast<int>(E), static_cast<int>(N), static_cast<int>(K),
        static_cast<int>(num_valid_slots), static_cast<int>(a_row_div),
        static_cast<int>(block_size), static_cast<int>(num_blocks_max), unit_f);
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
    int64_t a8_block_size,
    const std::optional<torch::Tensor>& sparse_bids,
    const std::optional<torch::Tensor>& dense_bids,
    const std::optional<torch::Tensor>& bucket_counts,
    bool unique_experts_per_token) {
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

  c10::ScalarType out_dtype = out.scalar_type();
  c10::cuda::CUDAGuard device_guard(out.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  if (scale.has_value()) {
    TORCH_CHECK(scale->is_cuda(), "moe_plain8_gemm_into (A8): scale must be CUDA");
    TORCH_CHECK(a_c.scalar_type() == torch::kInt8,
                "moe_plain8_gemm_into (A8): a_or_x must be int8");
    if ((reinterpret_cast<uintptr_t>(a_c.data_ptr()) & 15u) != 0u) {
      a_c = a_c.clone();
    }
    auto sc_c = scale->contiguous();
    TORCH_CHECK(sc_c.scalar_type() == torch::kFloat32,
                "moe_plain8_gemm_into (A8): scale must be float32");
    int64_t eff_a8 = (a8_block_size <= 0) ? K : a8_block_size;
    TORCH_CHECK((K % 4) == 0 && (eff_a8 % 4) == 0 && (K % eff_a8) == 0,
                "moe_plain8_gemm_into (A8): K=", K, " and eff_a8=", eff_a8,
                " must be multiples of 4 with eff_a8 dividing K");
    int num_kb = static_cast<int>(K / eff_a8);
    TORCH_CHECK(sc_c.dim() == 2 && sc_c.size(0) == a_c.size(0) && sc_c.size(1) == num_kb,
                "moe_plain8_gemm_into (A8): scale shape mismatch, expected [",
                a_c.size(0), ", ", num_kb, "], got ", sc_c.sizes());
    int out_dt = moe_dtype_to_code(out_dtype);

    // Active aligned blocks cannot exceed num_valid_slots (every emitted block holds >= 1 slot).
    int64_t grid_blocks = std::min<int64_t>(num_blocks_max, num_valid_slots);
    bool a_aligned16 = ((reinterpret_cast<uintptr_t>(a_c.data_ptr()) & 15u) == 0u);
    bool mma_ok = ((K % 64) == 0) && ((eff_a8 % 64) == 0) && a_aligned16;
    bool b128_gemv_ok = (eff_a8 == 128) && ((K % 128) == 0) && a_aligned16;
    bool is_mixed = (cid_ptr != nullptr);
    int dev_idx = out.device().index();
    int sm_count = fitq2_get_effective_sm_count(dev_idx);

    const auto* a_ptr = a_c.data_ptr<int8_t>();
    const auto* sc_ptr = sc_c.data_ptr<float>();
    const auto* q_ptr = q_c.data_ptr<uint8_t>();
    const auto* sr_ptr = sr_c.data_ptr<float>();
    const auto* sid_ptr = sid_c.data_ptr<int32_t>();
    const auto* eid_ptr = eid_c.data_ptr<int32_t>();
    const auto* ntp_ptr = ntp_c.data_ptr<int32_t>();
    void* out_ptr = out.data_ptr();

    auto launch_b128_gemv = [&](int64_t g_blocks, bool block4) {
      int64_t num_row_groups = (N + 3) / 4;
      int64_t eff_blocks = is_mixed ? std::max<int64_t>(1, g_blocks / 3) : g_blocks;
      int splits = choose_moe_gemv_splits(K, num_kb, num_row_groups, eff_blocks, true, sm_count);
      if (splits > 1 && num_kb < splits) splits = 1;
      int rows_per_cta = (4 / splits) * 4;
      int num_n_ctas = static_cast<int>((N + rows_per_cta - 1) / rows_per_cta);
      dim3 grid = make_moe_grid3d(num_n_ctas, g_blocks);
      auto run = [&](auto splits_tag, auto b4_tag) {
        constexpr int kSp = decltype(splits_tag)::value;
        constexpr bool kB4 = decltype(b4_tag)::value;
        moe_plain8_a8_gemv_b128_kernel<kSp, kB4><<<grid, 128, 0, stream>>>(
            a_ptr, sc_ptr, q_ptr, off_ptr, cid_ptr, sr_ptr,
            sid_ptr, eid_ptr, ntp_ptr, tw_ptr, out_ptr, out_dt,
            static_cast<int>(E), static_cast<int>(N), static_cast<int>(K),
            num_kb, static_cast<int>(num_valid_slots), static_cast<int>(a_row_div),
            static_cast<int>(block_size), static_cast<int>(g_blocks));
      };
      auto dispatch_b4 = [&](auto splits_tag) {
        if (block4) run(splits_tag, std::true_type{});
        else run(splits_tag, std::false_type{});
      };
      if (splits == 4) dispatch_b4(std::integral_constant<int, 4>{});
      else if (splits == 2) dispatch_b4(std::integral_constant<int, 2>{});
      else dispatch_b4(std::integral_constant<int, 1>{});
    };

    if (block_size == 64 && mma_ok) {
      int k64_per_kb = static_cast<int>(eff_a8 / 64);
      int num_n_ctas = static_cast<int>((N + 127) / 128);
      dim3 grid = make_moe_grid3d(num_n_ctas, grid_blocks);
      moe_plain8_a8_mma64x128_kernel<<<grid, dim3(256), 0, stream>>>(
          a_ptr, sc_ptr, q_ptr, off_ptr, cid_ptr, sr_ptr,
          sid_ptr, eid_ptr, ntp_ptr, tw_ptr, out_ptr, out_dt,
          static_cast<int>(E), static_cast<int>(N), static_cast<int>(K),
          num_kb, k64_per_kb, static_cast<int>(num_valid_slots),
          static_cast<int>(a_row_div), static_cast<int>(grid_blocks));
      return;
    }

    if (block_size == 16 && mma_ok) {
      int k64_per_kb = static_cast<int>(eff_a8 / 64);
      bool buckets_provided =
          sparse_bids.has_value() && dense_bids.has_value() && bucket_counts.has_value();

      // For small decode batches (<= 32 routed slots) with block-128 A8 and no pre-compacted
      // dense/sparse bucket split, a single full-warp GEMV pass reads every weight once for
      // valid_cnt <= 4 with zero aux-stream fork/join overhead.
      if (!buckets_provided && b128_gemv_ok && num_valid_slots <= 32) {
        launch_b128_gemv(grid_blocks, false);
        return;
      }

      bool do_hybrid = use_moe_hybrid16(num_kb, k64_per_kb, grid_blocks, sm_count, buckets_provided);
      bool skip_mma =
          do_hybrid && ((num_valid_slots < 3) || (unique_experts_per_token && num_valid_tokens <= 2));
      bool has_compacted = do_hybrid && buckets_provided;

      torch::Tensor sp_bids_c, dn_bids_c, bcnt_c;
      const int32_t* sp_map_ptr = nullptr;
      const int32_t* sp_cnt_ptr = nullptr;
      const int32_t* dn_map_ptr = nullptr;
      const int32_t* dn_cnt_ptr = nullptr;
      int64_t sparse_grid_blocks = grid_blocks;
      int64_t dense_grid_blocks = grid_blocks;
      if (has_compacted) {
        TORCH_CHECK(sparse_bids->is_cuda() && dense_bids->is_cuda() && bucket_counts->is_cuda(),
                    "moe_plain8_gemm_into: sparse_bids, dense_bids, and bucket_counts must be CUDA");
        sp_bids_c = sparse_bids->to(torch::kInt32).contiguous();
        dn_bids_c = dense_bids->to(torch::kInt32).contiguous();
        bcnt_c = bucket_counts->to(torch::kInt32).contiguous();
        TORCH_CHECK(bcnt_c.numel() >= 2,
                    "moe_plain8_gemm_into: bucket_counts must have at least 2 elements");
        sp_map_ptr = sp_bids_c.data_ptr<int32_t>();
        sp_cnt_ptr = bcnt_c.data_ptr<int32_t>();
        dn_map_ptr = dn_bids_c.data_ptr<int32_t>();
        dn_cnt_ptr = bcnt_c.data_ptr<int32_t>() + 1;
        sparse_grid_blocks = std::min<int64_t>(grid_blocks, sp_bids_c.numel());
        dense_grid_blocks =
            std::min<int64_t>(dn_bids_c.numel(), std::max<int64_t>(1, num_valid_slots / 3));
        if (dense_grid_blocks == 0) {
          skip_mma = true;
        }
      }

      bool run_sparse = do_hybrid && (sparse_grid_blocks > 0);
      int min_valid = do_hybrid ? 3 : 1;
      bool do_split4 = use_mma16x32_split4(
          K, num_kb, k64_per_kb, grid_blocks, sm_count, has_compacted, dense_grid_blocks);

      cudaStream_t mma_stream = stream;
      MoeAuxStreamState* aux = nullptr;
      if (run_sparse && !skip_mma) {
        auto& st = get_moe_aux_stream(dev_idx, stream);
        if (st.stream != nullptr) {
          aux = &st;
          mma_stream = st.stream;
          TORCH_CHECK(cudaEventRecord(aux->ev_fork, stream) == cudaSuccess,
                      "moe_plain8: cudaEventRecord(ev_fork) failed");
          TORCH_CHECK(cudaStreamWaitEvent(mma_stream, aux->ev_fork, 0) == cudaSuccess,
                      "moe_plain8: cudaStreamWaitEvent(ev_fork) failed");
        }
      }

      if (!skip_mma) {
        if (do_split4) {
          int num_n_ctas = static_cast<int>((N + 31) / 32);
          dim3 grid_mma = make_moe_grid3d(num_n_ctas, dense_grid_blocks);
          moe_plain8_a8_mma16x32_split4_kernel<<<grid_mma, dim3(128), 0, mma_stream>>>(
              a_ptr, sc_ptr, q_ptr, off_ptr, cid_ptr, sr_ptr,
              sid_ptr, eid_ptr, ntp_ptr, tw_ptr, out_ptr, out_dt,
              static_cast<int>(E), static_cast<int>(N), static_cast<int>(K),
              num_kb, static_cast<int>(num_valid_slots), static_cast<int>(a_row_div),
              static_cast<int>(dense_grid_blocks), min_valid, dn_map_ptr, dn_cnt_ptr);
        } else {
          int num_n_ctas = static_cast<int>((N + 127) / 128);
          dim3 grid_mma = make_moe_grid3d(num_n_ctas, dense_grid_blocks);
          moe_plain8_a8_mma16x128_kernel<<<grid_mma, dim3(128), 0, mma_stream>>>(
              a_ptr, sc_ptr, q_ptr, off_ptr, cid_ptr, sr_ptr,
              sid_ptr, eid_ptr, ntp_ptr, tw_ptr, out_ptr, out_dt,
              static_cast<int>(E), static_cast<int>(N), static_cast<int>(K),
              num_kb, k64_per_kb, static_cast<int>(num_valid_slots), static_cast<int>(a_row_div),
              static_cast<int>(dense_grid_blocks), min_valid, dn_map_ptr, dn_cnt_ptr);
        }
      }

      if (run_sparse) {
        int64_t num_row_groups = (N + 3) / 4;
        int64_t eff_sp = is_mixed ? std::max<int64_t>(1, sparse_grid_blocks / 3) : sparse_grid_blocks;
        int splits = choose_moe_gemv_splits(K, num_kb, num_row_groups, eff_sp, true, sm_count);
        if (splits > 1 && num_kb < splits) splits = 1;
        int rows_per_cta = (4 / splits) * 4;
        int num_n_sp = static_cast<int>((N + rows_per_cta - 1) / rows_per_cta);
        dim3 grid_sp = make_moe_grid3d(num_n_sp, sparse_grid_blocks);
        auto launch_sp = [&](auto splits_tag) {
          constexpr int kSp = decltype(splits_tag)::value;
          moe_plain8_a8_sparse16_b128_kernel<kSp><<<grid_sp, 128, 0, stream>>>(
              a_ptr, sc_ptr, q_ptr, off_ptr, cid_ptr, sr_ptr,
              sid_ptr, eid_ptr, ntp_ptr, tw_ptr, out_ptr, out_dt,
              static_cast<int>(E), static_cast<int>(N), static_cast<int>(K),
              num_kb, static_cast<int>(num_valid_slots), static_cast<int>(a_row_div),
              static_cast<int>(sparse_grid_blocks), sp_map_ptr, sp_cnt_ptr);
        };
        if (splits == 4) launch_sp(std::integral_constant<int, 4>{});
        else if (splits == 2) launch_sp(std::integral_constant<int, 2>{});
        else launch_sp(std::integral_constant<int, 1>{});
      }

      if (aux != nullptr) {
        TORCH_CHECK(cudaEventRecord(aux->ev_join, mma_stream) == cudaSuccess,
                    "moe_plain8: cudaEventRecord(ev_join) failed");
        TORCH_CHECK(cudaStreamWaitEvent(stream, aux->ev_join, 0) == cudaSuccess,
                    "moe_plain8: cudaStreamWaitEvent(ev_join) failed");
      }
      return;
    }

    if (b128_gemv_ok) {
      launch_b128_gemv(grid_blocks, block_size <= 4);
      return;
    }

    // General fallback for arbitrary a8_block_size or K % 16 != 0.
    constexpr int kWarpsPerBlock = 4;
    int num_n_ctas = static_cast<int>((N + kWarpsPerBlock - 1) / kWarpsPerBlock);
    dim3 grid = make_moe_grid3d(num_n_ctas, grid_blocks);
    dim3 block(kWarpsPerBlock * 32);

    if (out_dtype == torch::kFloat32) {
      moe_plain8_a8_kernel<float><<<grid, block, 0, stream>>>(
          a_ptr, sc_ptr, q_ptr, off_ptr, cid_ptr, sr_ptr,
          sid_ptr, eid_ptr, ntp_ptr, tw_ptr, out.data_ptr<float>(),
          static_cast<int>(E), static_cast<int>(N), static_cast<int>(K),
          num_kb, static_cast<int>(eff_a8), static_cast<int>(num_valid_slots),
          static_cast<int>(a_row_div), static_cast<int>(block_size), static_cast<int>(grid_blocks));
    } else if (out_dtype == torch::kBFloat16) {
      moe_plain8_a8_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
          a_ptr, sc_ptr, q_ptr, off_ptr, cid_ptr, sr_ptr,
          sid_ptr, eid_ptr, ntp_ptr, tw_ptr,
          reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
          static_cast<int>(E), static_cast<int>(N), static_cast<int>(K),
          num_kb, static_cast<int>(eff_a8), static_cast<int>(num_valid_slots),
          static_cast<int>(a_row_div), static_cast<int>(block_size), static_cast<int>(grid_blocks));
    } else if (out_dtype == torch::kFloat16) {
      moe_plain8_a8_kernel<__half><<<grid, block, 0, stream>>>(
          a_ptr, sc_ptr, q_ptr, off_ptr, cid_ptr, sr_ptr,
          sid_ptr, eid_ptr, ntp_ptr, tw_ptr,
          reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
          static_cast<int>(E), static_cast<int>(N), static_cast<int>(K),
          num_kb, static_cast<int>(eff_a8), static_cast<int>(num_valid_slots),
          static_cast<int>(a_row_div), static_cast<int>(block_size), static_cast<int>(grid_blocks));
    } else {
      TORCH_CHECK(false, "moe_plain8_gemm_into (A8): unsupported out_dtype ", out_dtype);
    }
  } else {
    constexpr int kWarpsPerBlock = 4;
    int num_n_ctas = static_cast<int>((N + kWarpsPerBlock - 1) / kWarpsPerBlock);
    dim3 grid = make_moe_grid3d(num_n_ctas, num_blocks_max);
    dim3 block(kWarpsPerBlock * 32);

    auto launch = [&](auto* x_ptr, auto* o_ptr) {
      using InT = std::remove_const_t<std::remove_pointer_t<decltype(x_ptr)>>;
      using OutT = std::remove_pointer_t<decltype(o_ptr)>;
      moe_plain8_a16_kernel<InT, OutT><<<grid, block, 0, stream>>>(
          x_ptr, q_c.data_ptr<uint8_t>(), off_ptr, cid_ptr, sr_c.data_ptr<float>(),
          sid_c.data_ptr<int32_t>(), eid_c.data_ptr<int32_t>(), ntp_c.data_ptr<int32_t>(),
          tw_ptr, o_ptr,
          static_cast<int>(E), static_cast<int>(N), static_cast<int>(K),
          static_cast<int>(num_valid_slots), static_cast<int>(a_row_div),
          static_cast<int>(block_size), static_cast<int>(num_blocks_max));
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
