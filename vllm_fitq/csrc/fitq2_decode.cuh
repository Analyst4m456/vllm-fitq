// SPDX-License-Identifier: Apache-2.0
// Independent FITQ 2.0 15-code LUT-free trellis unpacker (`FORMAT.md` v2.0 §2-§3).
//
// P1 optimizations:
// - Branchless `extract_tile_fine<FQ5>` (0 branches, single LOP3+AND, bit-exact).
// - Compile-time `kFitqK0Val` / `kFitqK1Val` eliminating __constant__ bank replays.
// - Half-warp register + `__shfl_sync` coarse decode + row-hoisted pre-scaled fine
//   extraction (`decode_tile_row_shfl`) across all 15 codes (1 LDS.32 + 1 SHFL for
//   kKSc=8/kL=32 codes fq2/3/4/5/6, 0 smem bank conflicts, ITS-safe half_mask).
#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace vllm_fitq {

enum FitqCodeId : int {
  FQ0P5  = 0,
  FQ0P75 = 1,
  FQ1    = 2,
  FQ1P25 = 3,
  FQ1P5  = 4,
  FQ1P75 = 5,
  FQ2    = 6,
  FQ2P5  = 7,
  FQ3    = 8,
  FQ3P5  = 9,
  FQ4    = 10,
  FQ4P5  = 11,
  FQ5    = 12,
  FQ5P5  = 13,
  FQ6    = 14,
};

enum FitqFamily : int {
  FAM_V16_LIN  = 0,
  FAM_V16_TERN = 1,
  FAM_U4_V8    = 2,
  FAM_Q2       = 3,
  FAM_Q3       = 4,
  FAM_Q4       = 5,
};

// Frozen FITQ 2.0 hash multipliers (FORMAT.md §2) as compile-time immediates (0 LDC replay).
__host__ __device__ __forceinline__ constexpr uint32_t fitq_k0_val(int phase) {
  return (phase & 2) ? ((phase & 1) ? 0xED744423u : 0x67BC822Du)
                     : ((phase & 1) ? 0x56A38BFBu : 0xA4B0A0D3u);
}

__host__ __device__ __forceinline__ constexpr uint32_t fitq_k1_val(int phase) {
  return (phase & 2) ? ((phase & 1) ? 0x6764AA37u : 0x30541CA5u)
                     : ((phase & 1) ? 0xE0A3BAE7u : 0xCA260199u);
}

__device__ __forceinline__ uint32_t fitq_k0_dyn(int phase) {
  return fitq_k0_val(phase);
}

__device__ __forceinline__ uint32_t fitq_k1_dyn(int phase) {
  return fitq_k1_val(phase);
}

template <int CodeId>
struct FitqCodeTraits;

#define DEFINE_FITQ_TRAITS(ID, FAM, _V, _L, _KSC, _FB, _SC, _DELTA, _W, _WC, _WF, _XOR, _CENTRE) \
  template <>                                                                                    \
  struct FitqCodeTraits<ID> {                                                                    \
    static constexpr int kCodeId = ID;                                                           \
    static constexpr int kFamily = FAM;                                                          \
    static constexpr int kV = _V;                                                                \
    static constexpr int kL = _L;                                                                \
    static constexpr int kKSc = _KSC;                                                            \
    static constexpr int kFBits = _FB;                                                           \
    static constexpr int kSc = _SC;                                                              \
    static constexpr int kDelta = _DELTA;                                                        \
    static constexpr int kW = _W;                                                                \
    static constexpr int kWc = _WC;                                                              \
    static constexpr int kWf = _WF;                                                              \
    static constexpr int kSteps = 256 / _V;                                                      \
    static constexpr int kCoarseBits = (256 / _V) * _KSC;                                        \
    static constexpr bool kNeedsXor80 = _XOR;                                                    \
    static constexpr float kCentre = _CENTRE;                                                    \
    static constexpr float kCentreEff = _XOR ? (_CENTRE - 128.0f) : _CENTRE;                     \
  };

DEFINE_FITQ_TRAITS(FQ0P5,  FAM_V16_LIN,  16, 32,  8, 0, 1, 0,  4,  4,  0, false,   1.5f)
DEFINE_FITQ_TRAITS(FQ0P75, FAM_V16_TERN, 16, 32, 12, 0, 1, 0,  6,  6,  0, false,   1.0f)
DEFINE_FITQ_TRAITS(FQ1,    FAM_U4_V8,     8, 32,  8, 0, 1, 0,  8,  8,  0, false,   7.5f)
DEFINE_FITQ_TRAITS(FQ1P25, FAM_Q2,        8, 32, 10, 0, 1, 0, 10, 10,  0, false,  15.0f)
DEFINE_FITQ_TRAITS(FQ1P5,  FAM_Q2,        8, 32, 12, 0, 1, 0, 12, 12,  0, false,  15.0f)
DEFINE_FITQ_TRAITS(FQ1P75, FAM_Q2,        4, 32,  7, 0, 1, 0, 14, 14,  0, false,  15.0f)
DEFINE_FITQ_TRAITS(FQ2,    FAM_Q3,        4, 32,  8, 0, 1, 0, 16, 16,  0, false,  22.5f)
DEFINE_FITQ_TRAITS(FQ2P5,  FAM_Q3,        4, 32, 10, 0, 1, 0, 20, 20,  0, false,  22.5f)
DEFINE_FITQ_TRAITS(FQ3,    FAM_Q2,        4, 32,  8, 1, 1, 8, 24, 16,  8, false,  19.0f)
DEFINE_FITQ_TRAITS(FQ3P5,  FAM_Q2,        4, 24,  6, 2, 1, 4, 28, 12, 16, false,  21.0f)
DEFINE_FITQ_TRAITS(FQ4,    FAM_Q3,        4, 32,  8, 2, 1, 4, 32, 16, 16, false,  28.5f)
DEFINE_FITQ_TRAITS(FQ4P5,  FAM_Q3,        4, 32, 10, 2, 1, 4, 36, 20, 16, false,  28.5f)
DEFINE_FITQ_TRAITS(FQ5,    FAM_Q3,        4, 32,  8, 3, 4, 7, 40, 16, 24, true,  114.5f)
DEFINE_FITQ_TRAITS(FQ5P5,  FAM_Q3,        4, 24,  6, 4, 3, 4, 44, 12, 32, true,   97.5f)
DEFINE_FITQ_TRAITS(FQ6,    FAM_Q4,        4, 32,  8, 4, 3, 4, 48, 16, 32, true,  120.0f)

#undef DEFINE_FITQ_TRAITS

// Helper macro to dispatch compile-time CodeId 0..14 cleanly.
#define FITQ_DISPATCH_CODE(CODE_ID, ...)                                      \
  do {                                                                        \
    switch (CODE_ID) {                                                        \
      case ::vllm_fitq::FQ0P5:  { constexpr int kCode = ::vllm_fitq::FQ0P5;  __VA_ARGS__; break; } \
      case ::vllm_fitq::FQ0P75: { constexpr int kCode = ::vllm_fitq::FQ0P75; __VA_ARGS__; break; } \
      case ::vllm_fitq::FQ1:    { constexpr int kCode = ::vllm_fitq::FQ1;    __VA_ARGS__; break; } \
      case ::vllm_fitq::FQ1P25: { constexpr int kCode = ::vllm_fitq::FQ1P25; __VA_ARGS__; break; } \
      case ::vllm_fitq::FQ1P5:  { constexpr int kCode = ::vllm_fitq::FQ1P5;  __VA_ARGS__; break; } \
      case ::vllm_fitq::FQ1P75: { constexpr int kCode = ::vllm_fitq::FQ1P75; __VA_ARGS__; break; } \
      case ::vllm_fitq::FQ2:    { constexpr int kCode = ::vllm_fitq::FQ2;    __VA_ARGS__; break; } \
      case ::vllm_fitq::FQ2P5:  { constexpr int kCode = ::vllm_fitq::FQ2P5;  __VA_ARGS__; break; } \
      case ::vllm_fitq::FQ3:    { constexpr int kCode = ::vllm_fitq::FQ3;    __VA_ARGS__; break; } \
      case ::vllm_fitq::FQ3P5:  { constexpr int kCode = ::vllm_fitq::FQ3P5;  __VA_ARGS__; break; } \
      case ::vllm_fitq::FQ4:    { constexpr int kCode = ::vllm_fitq::FQ4;    __VA_ARGS__; break; } \
      case ::vllm_fitq::FQ4P5:  { constexpr int kCode = ::vllm_fitq::FQ4P5;  __VA_ARGS__; break; } \
      case ::vllm_fitq::FQ5:    { constexpr int kCode = ::vllm_fitq::FQ5;    __VA_ARGS__; break; } \
      case ::vllm_fitq::FQ5P5:  { constexpr int kCode = ::vllm_fitq::FQ5P5;  __VA_ARGS__; break; } \
      case ::vllm_fitq::FQ6:    { constexpr int kCode = ::vllm_fitq::FQ6;    __VA_ARGS__; break; } \
      default:                                                                \
        TORCH_CHECK(false, "Invalid FITQ 2.0 code_id: ", CODE_ID);            \
    }                                                                         \
  } while (0)

// Extract the circular L-bit MSB-first state window for step `t` in a full 256-value tile.
// For all 15 FITQ 2.0 full tiles, B = kSteps * kKSc == 32 * kWc exactly.
template <int CodeId>
__device__ __forceinline__ uint32_t extract_tile_state(
    const uint32_t* __restrict__ w, int t) {
  using T = FitqCodeTraits<CodeId>;
  static_assert(T::kCoarseBits == 32 * T::kWc, "Full tile must fill Wc u32 words");
  int s0 = (t + 1) * T::kKSc - T::kL;
  if (s0 < 0) s0 += T::kCoarseBits;
  int j = s0 >> 5;
  int off = s0 & 31;
  uint32_t hi = w[j];
  uint32_t lo = w[(j + 1 == T::kWc) ? 0 : (j + 1)];
  uint32_t win = __funnelshift_l(lo, hi, off);
  if constexpr (T::kL < 32) {
    win >>= (32 - T::kL);
  }
  return win;
}

// Extract the 4-lane planar fine uint32 word for step `t` (`V == 4`, `f_bits in 1..4`).
// Branchless for all f_bits including kFBits == 3 (fq5).
template <int CodeId>
__device__ __forceinline__ uint32_t extract_tile_fine(
    const uint32_t* __restrict__ wf, int t) {
  using T = FitqCodeTraits<CodeId>;
  if constexpr (T::kFBits == 0) {
    return 0u;
  } else if constexpr (T::kFBits == 1) {
    return (wf[t >> 3] >> (t & 7)) & 0x01010101u;
  } else if constexpr (T::kFBits == 2) {
    return (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
  } else if constexpr (T::kFBits == 3) {
    int g = t >> 3;
    int s = t & 7;
    bool hi = (s >= 6);
    int idx0 = hi ? (s & 1) : (s >> 1);
    int idx1 = idx0 + static_cast<int>(hi);
    int sh0 = hi ? s : ((s & 1) * 3);
    int sh1 = 4 + (s & 1);
    uint32_t m0 = hi ? ((s & 1) ? 0x01010101u : 0x03030303u) : 0x07070707u;
    uint32_t a = wf[3 * g + idx0] >> sh0;
    uint32_t b = wf[3 * g + idx1] >> sh1;
    return ((a & m0) | (b & ~m0)) & 0x07070707u;
  } else {  // kFBits == 4
    return (wf[t >> 1] >> (4 * (t & 1))) & 0x0F0F0F0Fu;
  }
}

// Combine coarse 4-byte word `cw` and optional fine 4-byte word `fw`, then apply signed-i8 XOR if needed.
template <int CodeId, bool SignedI8>
__device__ __forceinline__ uint32_t combine_and_lower(uint32_t cw, uint32_t fw) {
  using T = FitqCodeTraits<CodeId>;
  uint32_t q;
  if constexpr (T::kFBits == 0) {
    q = cw;
  } else if constexpr (T::kSc == 1 && T::kDelta == 8) {
    q = cw + (fw << 3);
  } else if constexpr (T::kSc == 1 && T::kDelta == 4) {
    q = cw + (fw << 2);
  } else if constexpr (T::kSc == 4 && T::kDelta == 7) {
    q = (cw << 2) + (fw * 7u);
  } else if constexpr (T::kSc == 3 && T::kDelta == 4) {
    q = (cw * 3u) + (fw << 2);
  } else {
    q = cw * static_cast<uint32_t>(T::kSc) + fw * static_cast<uint32_t>(T::kDelta);
  }
  if constexpr (SignedI8 && T::kNeedsXor80) {
    q ^= 0x80808080u;
  }
  return q;
}

// ============================================================================
// Direct-LDG register tile struct + coalesced loader + warp-converged register
// decoder (V3: ZERO SMEM, ZERO cp.async, ZERO WARPSYNC, compile-time 0xFFFFFFFFu
// mask -> 0 VOTEU/MATCH/REDUX/BRA.DIV, and coalesced LDG.64 + 4 SHFL for FQ5).
// ============================================================================
template <int CodeId>
struct FitqRawTile {
  uint32_t wc0;
  uint32_t wc1;  // only live when kWc > 16 (fq2p5, fq4p5)
  uint32_t wf0;  // only live when kFBits in {1, 2}
  uint2 wf2;     // only live when kFBits in {3, 4}
};

template <int CodeId, bool Aligned8 = true>
__device__ __forceinline__ FitqRawTile<CodeId> load_raw_tile_ldg(
    const uint32_t* __restrict__ tile_g, int r) {
  using T = FitqCodeTraits<CodeId>;
  FitqRawTile<CodeId> raw{};
  if constexpr (T::kWc >= 16) {
    raw.wc0 = __ldg(tile_g + r);
  } else {
    raw.wc0 = (r < T::kWc) ? __ldg(tile_g + r) : 0u;
  }
  if constexpr (T::kWc > 16) {
    raw.wc1 = (r < (T::kWc - 16)) ? __ldg(tile_g + 16 + r) : 0u;
  }
  if constexpr (T::kFBits == 1) {
    raw.wf0 = __ldg(tile_g + T::kWc + (r >> 1));
  } else if constexpr (T::kFBits == 2) {
    raw.wf0 = __ldg(tile_g + T::kWc + r);
  } else if constexpr (T::kFBits == 3) {
    if (r < 12) {
      if constexpr (Aligned8) {
        raw.wf2 = __ldg(reinterpret_cast<const uint2*>(tile_g + T::kWc) + r);
      } else {
        const uint32_t* fp = tile_g + T::kWc + (r << 1);
        raw.wf2 = make_uint2(__ldg(fp), __ldg(fp + 1));
      }
    } else {
      raw.wf2 = make_uint2(0u, 0u);
    }
  } else if constexpr (T::kFBits == 4) {
    if constexpr (Aligned8) {
      raw.wf2 = __ldg(reinterpret_cast<const uint2*>(tile_g + T::kWc) + r);
    } else {
      const uint32_t* fp = tile_g + T::kWc + (r << 1);
      raw.wf2 = make_uint2(__ldg(fp), __ldg(fp + 1));
    }
  }
  return raw;
}

template <int CodeId, bool SignedI8 = true, unsigned kShflMask = 0xFFFFFFFFu>
__device__ __forceinline__ void decode_raw_tile_shfl(
    const FitqRawTile<CodeId>& raw, int r, uint32_t out_q4[4]) {
  using T = FitqCodeTraits<CodeId>;

  if constexpr (T::kV == 16) {
    int s0 = (r + 1) * T::kKSc - T::kL;
    if (s0 < 0) s0 += T::kCoarseBits;
    int j = s0 >> 5;
    int off = s0 & 31;
    int j1 = (j + 1 == T::kWc) ? 0 : (j + 1);
    uint32_t hi = __shfl_sync(kShflMask, raw.wc0, j, 16);
    uint32_t lo = __shfl_sync(kShflMask, raw.wc0, j1, 16);
    uint32_t st = __funnelshift_l(lo, hi, off);
    uint32_t A = st * fitq_k0_dyn(r);
    if constexpr (T::kFamily == FAM_V16_LIN) {
      out_q4[0] = A & 0x03030303u;
      out_q4[1] = (A >> 2) & 0x03030303u;
      out_q4[2] = (A >> 4) & 0x03030303u;
      out_q4[3] = (A >> 6) & 0x03030303u;
    } else {
      uint32_t S = A - ((A >> 1) & 0x55555555u);
      out_q4[0] = S & 0x03030303u;
      out_q4[1] = (S >> 2) & 0x03030303u;
      out_q4[2] = (S >> 4) & 0x03030303u;
      out_q4[3] = (S >> 6) & 0x03030303u;
    }
  } else if constexpr (T::kV == 8) {
    uint32_t st[2];
    if constexpr (T::kKSc == 8 && T::kL == 32) {
      int q = r >> 1;
      int odd = r & 1;
      uint32_t w_prev = __shfl_sync(kShflMask, raw.wc0, (q - 1) & 7, 16);
      uint32_t w_me = __shfl_sync(kShflMask, raw.wc0, q, 16);
      st[0] = __funnelshift_l(w_me, w_prev, odd ? 24 : 8);
      st[1] = odd ? w_me : __funnelshift_l(w_me, w_prev, 16);
    } else {
      int s0_0 = (2 * r + 1) * T::kKSc - T::kL;
      if (s0_0 < 0) s0_0 += T::kCoarseBits;
      int j0 = s0_0 >> 5;
      int off0 = s0_0 & 31;
      int j1 = (j0 + 1 == T::kWc) ? 0 : (j0 + 1);
      int j2 = (j1 + 1 == T::kWc) ? 0 : (j1 + 1);
      uint32_t w0 = __shfl_sync(kShflMask, raw.wc0, j0, 16);
      uint32_t w1 = __shfl_sync(kShflMask, raw.wc0, j1, 16);
      uint32_t w2 = __shfl_sync(kShflMask, raw.wc0, j2, 16);
      st[0] = __funnelshift_l(w1, w0, off0);
      int bo1 = off0 + T::kKSc;
      uint32_t hi1 = (bo1 < 32) ? w0 : w1;
      uint32_t lo1 = (bo1 < 32) ? w1 : w2;
      st[1] = __funnelshift_l(lo1, hi1, bo1 & 31);
    }
    int odd_r = r & 1;
    uint32_t k0_0 = odd_r ? fitq_k0_val(2) : fitq_k0_val(0);
    uint32_t k0_1 = odd_r ? fitq_k0_val(3) : fitq_k0_val(1);
    if constexpr (T::kFamily == FAM_U4_V8) {
      uint32_t A0 = st[0] * k0_0;
      uint32_t A1 = st[1] * k0_1;
      out_q4[0] = A0 & 0x0F0F0F0Fu;
      out_q4[1] = (A0 >> 4) & 0x0F0F0F0Fu;
      out_q4[2] = A1 & 0x0F0F0F0Fu;
      out_q4[3] = (A1 >> 4) & 0x0F0F0F0Fu;
    } else {
      uint32_t k1_0 = odd_r ? fitq_k1_val(2) : fitq_k1_val(0);
      uint32_t k1_1 = odd_r ? fitq_k1_val(3) : fitq_k1_val(1);
      uint32_t A0 = st[0] * k0_0;
      uint32_t B0 = st[0] * k1_0;
      out_q4[0] = A0 - 15u * ((A0 >> 4) & 0x0F0F0F0Fu);
      out_q4[1] = B0 - 15u * ((B0 >> 4) & 0x0F0F0F0Fu);
      uint32_t A1 = st[1] * k0_1;
      uint32_t B1 = st[1] * k1_1;
      out_q4[2] = A1 - 15u * ((A1 >> 4) & 0x0F0F0F0Fu);
      out_q4[3] = B1 - 15u * ((B1 >> 4) & 0x0F0F0F0Fu);
    }
  } else {
    uint32_t st[4];
    if constexpr (T::kKSc == 8 && T::kL == 32) {
      uint32_t w_prev = __shfl_sync(kShflMask, raw.wc0, (r - 1) & 15, 16);
      st[0] = __funnelshift_l(raw.wc0, w_prev, 8);
      st[1] = __funnelshift_l(raw.wc0, w_prev, 16);
      st[2] = __funnelshift_l(raw.wc0, w_prev, 24);
      st[3] = raw.wc0;
    } else if constexpr (T::kWc <= 16) {
      int s0_0 = (4 * r + 1) * T::kKSc - T::kL;
      if (s0_0 < 0) s0_0 += T::kCoarseBits;
      int j0 = s0_0 >> 5;
      int off0 = s0_0 & 31;
      int j1 = (j0 + 1 == T::kWc) ? 0 : (j0 + 1);
      int j2 = (j1 + 1 == T::kWc) ? 0 : (j1 + 1);
      uint32_t w0 = __shfl_sync(kShflMask, raw.wc0, j0, 16);
      uint32_t w1 = __shfl_sync(kShflMask, raw.wc0, j1, 16);
      uint32_t w2 = __shfl_sync(kShflMask, raw.wc0, j2, 16);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int bo = off0 + j * T::kKSc;
        uint32_t hi = (bo < 32) ? w0 : w1;
        uint32_t lo = (bo < 32) ? w1 : w2;
        uint32_t win = __funnelshift_l(lo, hi, bo & 31);
        if constexpr (T::kL < 32) {
          win >>= (32 - T::kL);
        }
        st[j] = win;
      }
    } else {
      int s0_0 = (4 * r + 1) * T::kKSc - T::kL;
      if (s0_0 < 0) s0_0 += T::kCoarseBits;
      int j0 = s0_0 >> 5;
      int off0 = s0_0 & 31;
      int j1 = (j0 + 1 == T::kWc) ? 0 : (j0 + 1);
      int j2 = (j1 + 1 == T::kWc) ? 0 : (j1 + 1);
      auto fetch20 = [&](int idx) -> uint32_t {
        uint32_t lv = __shfl_sync(kShflMask, raw.wc0, idx & 15, 16);
        uint32_t hv = __shfl_sync(kShflMask, raw.wc1, idx & 3, 16);
        return (idx < 16) ? lv : hv;
      };
      uint32_t w0 = fetch20(j0);
      uint32_t w1 = fetch20(j1);
      uint32_t w2 = fetch20(j2);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int bo = off0 + j * T::kKSc;
        uint32_t hi = (bo < 32) ? w0 : w1;
        uint32_t lo = (bo < 32) ? w1 : w2;
        st[j] = __funnelshift_l(lo, hi, bo & 31);
      }
    }

    uint32_t fw_val[4];
    if constexpr (T::kFBits == 1) {
      uint32_t wf_sh = (r & 1) ? (raw.wf0 >> 1) : (raw.wf0 << 3);
      fw_val[0] =  wf_sh       & 0x08080808u;
      fw_val[1] = (wf_sh >> 1) & 0x08080808u;
      fw_val[2] = (wf_sh >> 2) & 0x08080808u;
      fw_val[3] = (wf_sh >> 3) & 0x08080808u;
    } else if constexpr (T::kFBits == 2) {
      fw_val[0] = (raw.wf0 << 2) & 0x0C0C0C0Cu;
      fw_val[1] =  raw.wf0       & 0x0C0C0C0Cu;
      fw_val[2] = (raw.wf0 >> 2) & 0x0C0C0C0Cu;
      fw_val[3] = (raw.wf0 >> 4) & 0x0C0C0C0Cu;
    } else if constexpr (T::kFBits == 3) {
      // FQ5: coalesced LDG.64 in lanes 0..11 + 4 SHFL.IDX (3x fewer LSU sectors!).
      int g = r >> 1;
      bool odd = (r & 1) != 0;
      int sa = (3 * g) >> 1;
      int sb = sa + 1;
      uint32_t ax = __shfl_sync(kShflMask, raw.wf2.x, sa, 16);
      uint32_t ay = __shfl_sync(kShflMask, raw.wf2.y, sa, 16);
      uint32_t bx = __shfl_sync(kShflMask, raw.wf2.x, sb, 16);
      uint32_t by = __shfl_sync(kShflMask, raw.wf2.y, sb, 16);
      bool go = (g & 1) != 0;
      uint32_t w0 = go ? ay : ax;
      uint32_t w1 = go ? bx : ay;
      uint32_t w2 = go ? by : bx;
      uint32_t w_01 = odd ? w2 : w0;
      fw_val[0] =  w_01       & 0x07070707u;
      fw_val[1] = (w_01 >> 3) & 0x07070707u;
      fw_val[2] = odd ? (((w0 >> 6) & 0x03030303u) | ((w1 >> 4) & 0x04040404u))
                      : (w1 & 0x07070707u);
      fw_val[3] = odd ? (((w1 >> 7) & 0x01010101u) | ((w2 >> 5) & 0x06060606u))
                      : ((w1 >> 3) & 0x07070707u);
    } else if constexpr (T::kFBits == 4) {
      fw_val[0] = (raw.wf2.x << 2) & 0x3C3C3C3Cu;
      fw_val[1] = (raw.wf2.x >> 2) & 0x3C3C3C3Cu;
      fw_val[2] = (raw.wf2.y << 2) & 0x3C3C3C3Cu;
      fw_val[3] = (raw.wf2.y >> 2) & 0x3C3C3C3Cu;
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
      uint32_t s = st[j];
      uint32_t A = s * fitq_k0_val(j);
      uint32_t cw;
      if constexpr (T::kFamily == FAM_Q2) {
        cw = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
      } else if constexpr (T::kFamily == FAM_Q3) {
        uint32_t B = s * fitq_k1_val(j);
        cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B & 0x0F0F0F0Fu);
      } else {
        uint32_t B = s * fitq_k1_val(j);
        cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) +
             (B - 15u * ((B >> 4) & 0x0F0F0F0Fu));
      }
      uint32_t q;
      if constexpr (T::kFBits == 0) {
        q = cw;
      } else if constexpr (T::kFBits == 1 || T::kFBits == 2) {
        q = cw + fw_val[j];
      } else if constexpr (T::kFBits == 3) {
        q = (cw << 2) + (fw_val[j] * 7u);
      } else {
        q = (cw * 3u) + fw_val[j];
      }
      if constexpr (SignedI8 && T::kNeedsXor80) {
        q ^= 0x80808080u;
      }
      out_q4[j] = q;
    }
  }
}

// Half-warp-cooperative fast decoder (ALL 16 lanes r=0..15 in `half_mask` MUST call together!).
// Uses 1-2 LDS.32 + __shfl_sync for coarse states and row-hoisted pre-scaled fine extraction.
// `tile_w` must be 8-byte aligned in shared memory (guaranteed by alignas(16) and even kW).
template <int CodeId, bool SignedI8 = true>
__device__ __forceinline__ void decode_tile_row_shfl(
    const uint32_t* __restrict__ tile_w,
    int r,
    unsigned half_mask,
    uint32_t out_q4[4]) {
  using T = FitqCodeTraits<CodeId>;

  if constexpr (T::kV == 16) {
    // 1 step produces all 16 values of row `r` (kWc = 4 for fq0p5, 6 for fq0p75).
    uint32_t w_cur = (r < T::kWc) ? tile_w[r] : 0u;
    int s0 = (r + 1) * T::kKSc - T::kL;
    if (s0 < 0) s0 += T::kCoarseBits;
    int j = s0 >> 5;
    int off = s0 & 31;
    int j1 = (j + 1 == T::kWc) ? 0 : (j + 1);
    uint32_t hi = __shfl_sync(half_mask, w_cur, j, 16);
    uint32_t lo = __shfl_sync(half_mask, w_cur, j1, 16);
    uint32_t st = __funnelshift_l(lo, hi, off);
    uint32_t A = st * fitq_k0_dyn(r);
    if constexpr (T::kFamily == FAM_V16_LIN) {
      out_q4[0] = A & 0x03030303u;
      out_q4[1] = (A >> 2) & 0x03030303u;
      out_q4[2] = (A >> 4) & 0x03030303u;
      out_q4[3] = (A >> 6) & 0x03030303u;
    } else {  // FAM_V16_TERN
      uint32_t S = A - ((A >> 1) & 0x55555555u);
      out_q4[0] = S & 0x03030303u;
      out_q4[1] = (S >> 2) & 0x03030303u;
      out_q4[2] = (S >> 4) & 0x03030303u;
      out_q4[3] = (S >> 6) & 0x03030303u;
    }
  } else if constexpr (T::kV == 8) {
    // 2 steps per row (`2*r`, `2*r + 1`), each producing 2 quads (8 values).
    uint32_t w_cur = (r < T::kWc) ? tile_w[r] : 0u;
    uint32_t st[2];
    if constexpr (T::kKSc == 8 && T::kL == 32) {
      // FQ1 (kWc = 8): 1 LDS.32 + 2 SHFL
      int q = r >> 1;
      int odd = r & 1;
      uint32_t w_prev = __shfl_sync(half_mask, w_cur, (q - 1) & 7, 16);
      uint32_t w_me = __shfl_sync(half_mask, w_cur, q, 16);
      st[0] = __funnelshift_l(w_me, w_prev, odd ? 24 : 8);
      st[1] = odd ? w_me : __funnelshift_l(w_me, w_prev, 16);
    } else {
      // FQ1P25 (kWc=10, kKSc=10), FQ1P5 (kWc=12, kKSc=12): 1 LDS.32 + 3 SHFL
      int s0_0 = (2 * r + 1) * T::kKSc - T::kL;
      if (s0_0 < 0) s0_0 += T::kCoarseBits;
      int j0 = s0_0 >> 5;
      int off0 = s0_0 & 31;
      int j1 = (j0 + 1 == T::kWc) ? 0 : (j0 + 1);
      int j2 = (j1 + 1 == T::kWc) ? 0 : (j1 + 1);
      uint32_t w0 = __shfl_sync(half_mask, w_cur, j0, 16);
      uint32_t w1 = __shfl_sync(half_mask, w_cur, j1, 16);
      uint32_t w2 = __shfl_sync(half_mask, w_cur, j2, 16);
      st[0] = __funnelshift_l(w1, w0, off0);
      int bo1 = off0 + T::kKSc;
      uint32_t hi1 = (bo1 < 32) ? w0 : w1;
      uint32_t lo1 = (bo1 < 32) ? w1 : w2;
      st[1] = __funnelshift_l(lo1, hi1, bo1 & 31);
    }

    int odd_r = r & 1;
    uint32_t k0_0 = odd_r ? fitq_k0_val(2) : fitq_k0_val(0);
    uint32_t k0_1 = odd_r ? fitq_k0_val(3) : fitq_k0_val(1);
    if constexpr (T::kFamily == FAM_U4_V8) {
      uint32_t A0 = st[0] * k0_0;
      uint32_t A1 = st[1] * k0_1;
      out_q4[0] = A0 & 0x0F0F0F0Fu;
      out_q4[1] = (A0 >> 4) & 0x0F0F0F0Fu;
      out_q4[2] = A1 & 0x0F0F0F0Fu;
      out_q4[3] = (A1 >> 4) & 0x0F0F0F0Fu;
    } else {  // FAM_Q2
      uint32_t k1_0 = odd_r ? fitq_k1_val(2) : fitq_k1_val(0);
      uint32_t k1_1 = odd_r ? fitq_k1_val(3) : fitq_k1_val(1);
      uint32_t A0 = st[0] * k0_0;
      uint32_t B0 = st[0] * k1_0;
      out_q4[0] = A0 - 15u * ((A0 >> 4) & 0x0F0F0F0Fu);
      out_q4[1] = B0 - 15u * ((B0 >> 4) & 0x0F0F0F0Fu);
      uint32_t A1 = st[1] * k0_1;
      uint32_t B1 = st[1] * k1_1;
      out_q4[2] = A1 - 15u * ((A1 >> 4) & 0x0F0F0F0Fu);
      out_q4[3] = B1 - 15u * ((B1 >> 4) & 0x0F0F0F0Fu);
    }
  } else {
    // V == 4: 4 steps per row (`4*r + 0..3`), phase ph == j == 0..3.
    uint32_t st[4];
    if constexpr (T::kKSc == 8 && T::kL == 32) {
      // FQ2, FQ3, FQ4, FQ5, FQ6 (kWc = 16): 1 LDS.32 + 1 SHFL + 3 immediate SHF.L!
      uint32_t w_cur = tile_w[r];
      uint32_t w_prev = __shfl_sync(half_mask, w_cur, (r - 1) & 15, 16);
      st[0] = __funnelshift_l(w_cur, w_prev, 8);
      st[1] = __funnelshift_l(w_cur, w_prev, 16);
      st[2] = __funnelshift_l(w_cur, w_prev, 24);
      st[3] = w_cur;
    } else if constexpr (T::kWc <= 16) {
      // FQ1P75 (kWc=14, kKSc=7, kL=32), FQ3P5 & FQ5P5 (kWc=12, kKSc=6, kL=24): 1 LDS.32 + 3 SHFL.
      uint32_t w_cur = (r < T::kWc) ? tile_w[r] : 0u;
      int s0_0 = (4 * r + 1) * T::kKSc - T::kL;
      if (s0_0 < 0) s0_0 += T::kCoarseBits;
      int j0 = s0_0 >> 5;
      int off0 = s0_0 & 31;
      int j1 = (j0 + 1 == T::kWc) ? 0 : (j0 + 1);
      int j2 = (j1 + 1 == T::kWc) ? 0 : (j1 + 1);
      uint32_t w0 = __shfl_sync(half_mask, w_cur, j0, 16);
      uint32_t w1 = __shfl_sync(half_mask, w_cur, j1, 16);
      uint32_t w2 = __shfl_sync(half_mask, w_cur, j2, 16);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int bo = off0 + j * T::kKSc;
        uint32_t hi = (bo < 32) ? w0 : w1;
        uint32_t lo = (bo < 32) ? w1 : w2;
        uint32_t win = __funnelshift_l(lo, hi, bo & 31);
        if constexpr (T::kL < 32) {
          win >>= (32 - T::kL);
        }
        st[j] = win;
      }
    } else {
      // FQ2P5 & FQ4P5 (kWc = 20, kKSc = 10, kL = 32): 2 LDS.32 + unconditional SHFL pairs (ITS-safe!).
      uint32_t w_lo = tile_w[r];
      uint32_t w_hi = (r < (T::kWc - 16)) ? tile_w[16 + r] : 0u;
      int s0_0 = (4 * r + 1) * T::kKSc - T::kL;
      if (s0_0 < 0) s0_0 += T::kCoarseBits;
      int j0 = s0_0 >> 5;
      int off0 = s0_0 & 31;
      int j1 = (j0 + 1 == T::kWc) ? 0 : (j0 + 1);
      int j2 = (j1 + 1 == T::kWc) ? 0 : (j1 + 1);
      auto fetch20 = [&](int idx) -> uint32_t {
        uint32_t lv = __shfl_sync(half_mask, w_lo, idx & 15, 16);
        uint32_t hv = __shfl_sync(half_mask, w_hi, idx & 3, 16);
        return (idx < 16) ? lv : hv;
      };
      uint32_t w0 = fetch20(j0);
      uint32_t w1 = fetch20(j1);
      uint32_t w2 = fetch20(j2);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int bo = off0 + j * T::kKSc;
        uint32_t hi = (bo < 32) ? w0 : w1;
        uint32_t lo = (bo < 32) ? w1 : w2;
        st[j] = __funnelshift_l(lo, hi, bo & 31);
      }
    }

    // Row-hoisted pre-scaled fine extraction (eliminates redundant LDS and shifts).
    const uint32_t* wf = tile_w + T::kWc;
    uint32_t fw_val[4];
    if constexpr (T::kFBits == 1) {
      // FQ3 (kDelta = 8): 1 LDS.32, pre-shifted into bit 3 of each byte (0x08080808u).
      uint32_t w = wf[r >> 1];
      uint32_t wf_sh = (r & 1) ? (w >> 1) : (w << 3);
      fw_val[0] =  wf_sh       & 0x08080808u;
      fw_val[1] = (wf_sh >> 1) & 0x08080808u;
      fw_val[2] = (wf_sh >> 2) & 0x08080808u;
      fw_val[3] = (wf_sh >> 3) & 0x08080808u;
    } else if constexpr (T::kFBits == 2) {
      // FQ3P5, FQ4, FQ4P5 (kDelta = 4): 1 LDS.32, pre-shifted into bits [3:2] (0x0C0C0C0Cu).
      uint32_t w = wf[r];
      fw_val[0] = (w << 2) & 0x0C0C0C0Cu;
      fw_val[1] =  w       & 0x0C0C0C0Cu;
      fw_val[2] = (w >> 2) & 0x0C0C0C0Cu;
      fw_val[3] = (w >> 4) & 0x0C0C0C0Cu;
    } else if constexpr (T::kFBits == 3) {
      // FQ5 (kSc = 4, kDelta = 7): 3 conflict-free LDS.32, branchless even/odd row select.
      int g = r >> 1;
      bool odd = (r & 1) != 0;
      uint32_t w0 = wf[3 * g + 0];
      uint32_t w1 = wf[3 * g + 1];
      uint32_t w2 = wf[3 * g + 2];
      uint32_t w_01 = odd ? w2 : w0;
      fw_val[0] =  w_01       & 0x07070707u;
      fw_val[1] = (w_01 >> 3) & 0x07070707u;
      fw_val[2] = odd ? (((w0 >> 6) & 0x03030303u) | ((w1 >> 4) & 0x04040404u))
                      : (w1 & 0x07070707u);
      fw_val[3] = odd ? (((w1 >> 7) & 0x01010101u) | ((w2 >> 5) & 0x06060606u))
                      : ((w1 >> 3) & 0x07070707u);
    } else if constexpr (T::kFBits == 4) {
      // FQ5P5, FQ6 (kSc = 3, kDelta = 4): 1 LDS.64, pre-shifted into bits [5:2] (0x3C3C3C3Cu).
      uint2 w01 = reinterpret_cast<const uint2*>(wf)[r];
      fw_val[0] = (w01.x << 2) & 0x3C3C3C3Cu;
      fw_val[1] = (w01.x >> 2) & 0x3C3C3C3Cu;
      fw_val[2] = (w01.y << 2) & 0x3C3C3C3Cu;
      fw_val[3] = (w01.y >> 2) & 0x3C3C3C3Cu;
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
      uint32_t s = st[j];
      uint32_t A = s * fitq_k0_val(j);
      uint32_t cw;
      if constexpr (T::kFamily == FAM_Q2) {
        cw = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
      } else if constexpr (T::kFamily == FAM_Q3) {
        uint32_t B = s * fitq_k1_val(j);
        cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B & 0x0F0F0F0Fu);
      } else {  // FAM_Q4
        uint32_t B = s * fitq_k1_val(j);
        cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) +
             (B - 15u * ((B >> 4) & 0x0F0F0F0Fu));
      }

      uint32_t q;
      if constexpr (T::kFBits == 0) {
        q = cw;
      } else if constexpr (T::kFBits == 1 || T::kFBits == 2) {
        // fw_val[j] is already pre-scaled by kDelta (8 or 4).
        q = cw + fw_val[j];
      } else if constexpr (T::kFBits == 3) {
        // FQ5: kSc = 4, kDelta = 7.
        q = (cw << 2) + (fw_val[j] * 7u);
      } else {
        // FQ5P5, FQ6: kSc = 3, kDelta = 4 (fw_val[j] already shifted left by 2).
        q = (cw * 3u) + fw_val[j];
      }
      if constexpr (SignedI8 && T::kNeedsXor80) {
        q ^= 0x80808080u;
      }
      out_q4[j] = q;
    }
  }
}

// Single-lane standalone decoder (kept for callers without full 16-lane half-warp participation).
template <int CodeId, bool SignedI8 = true>
__device__ __forceinline__ void decode_tile_row(
    const uint32_t* __restrict__ tile_w, int r, uint32_t out_q4[4]) {
  using T = FitqCodeTraits<CodeId>;

  if constexpr (T::kV == 16) {
    int t = r;
    uint32_t st = extract_tile_state<CodeId>(tile_w, t);
    uint32_t A = st * fitq_k0_dyn(t);
    if constexpr (T::kFamily == FAM_V16_LIN) {
      out_q4[0] = A & 0x03030303u;
      out_q4[1] = (A >> 2) & 0x03030303u;
      out_q4[2] = (A >> 4) & 0x03030303u;
      out_q4[3] = (A >> 6) & 0x03030303u;
    } else {
      uint32_t S = A - ((A >> 1) & 0x55555555u);
      out_q4[0] = S & 0x03030303u;
      out_q4[1] = (S >> 2) & 0x03030303u;
      out_q4[2] = (S >> 4) & 0x03030303u;
      out_q4[3] = (S >> 6) & 0x03030303u;
    }
  } else if constexpr (T::kV == 8) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      int t = (r << 1) | h;
      uint32_t st = extract_tile_state<CodeId>(tile_w, t);
      uint32_t A = st * fitq_k0_dyn(t);
      if constexpr (T::kFamily == FAM_U4_V8) {
        out_q4[2 * h + 0] = A & 0x0F0F0F0Fu;
        out_q4[2 * h + 1] = (A >> 4) & 0x0F0F0F0Fu;
      } else {
        uint32_t B = st * fitq_k1_dyn(t);
        out_q4[2 * h + 0] = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
        out_q4[2 * h + 1] = B - 15u * ((B >> 4) & 0x0F0F0F0Fu);
      }
    }
  } else {
    const uint32_t* wf = tile_w + T::kWc;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int t = (r << 2) | j;
      uint32_t st = extract_tile_state<CodeId>(tile_w, t);
      uint32_t A = st * fitq_k0_val(j);
      uint32_t cw;
      if constexpr (T::kFamily == FAM_Q2) {
        cw = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
      } else if constexpr (T::kFamily == FAM_Q3) {
        uint32_t B = st * fitq_k1_val(j);
        cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B & 0x0F0F0F0Fu);
      } else {
        uint32_t B = st * fitq_k1_val(j);
        cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) +
             (B - 15u * ((B >> 4) & 0x0F0F0F0Fu));
      }
      uint32_t fw = extract_tile_fine<CodeId>(wf, t);
      out_q4[j] = combine_and_lower<CodeId, SignedI8>(cw, fw);
    }
  }
}

// General short-ring bit-exact state extractor (for packedrow tail rings where B may not be 32*Wc).
__device__ __forceinline__ uint32_t extract_ring_state_general(
    const uint32_t* __restrict__ w, int n_steps, int kS_c, int L, int t) {
  int B = n_steps * kS_c;
  int end_bit = (t + 1) * kS_c;
  uint32_t st = 0u;
  for (int i = 0; i < L; ++i) {
    int pos = end_bit - L + i;
    pos %= B;
    if (pos < 0) pos += B;
    uint32_t bit = (w[pos >> 5] >> (31 - (pos & 31))) & 1u;
    st = (st << 1) | bit;
  }
  return st;
}

// Decode one step `t` of an arbitrary-length ring (`ring_vals <= 256`, `n_steps = ring_vals / V`)
// into `out_q[0..V-1]` as raw uint8 values (used for packedrow full & tail rings).
template <int CodeId>
__device__ __forceinline__ void decode_ring_step_general(
    const uint32_t* __restrict__ w,
    int n_steps,
    int t,
    uint8_t* __restrict__ out_q) {
  using T = FitqCodeTraits<CodeId>;
  int wc = (n_steps * T::kKSc + 31) / 32;
  uint32_t st = (n_steps * T::kKSc == 32 * wc && n_steps == T::kSteps)
                    ? extract_tile_state<CodeId>(w, t)
                    : extract_ring_state_general(w, n_steps, T::kKSc, T::kL, t);
  uint32_t A = st * fitq_k0_dyn(t);
  uint32_t B = st * fitq_k1_dyn(t);
  uint32_t fw = (T::kFBits > 0) ? extract_tile_fine<CodeId>(w + wc, t) : 0u;

  constexpr int nq = T::kV / 4;
#pragma unroll
  for (int qi = 0; qi < nq; ++qi) {
    uint32_t cw = 0u;
    if constexpr (T::kFamily == FAM_V16_LIN) {
      cw = (A >> (2 * qi)) & 0x03030303u;
    } else if constexpr (T::kFamily == FAM_V16_TERN) {
      uint32_t S = A - ((A >> 1) & 0x55555555u);
      cw = (S >> (2 * qi)) & 0x03030303u;
    } else if constexpr (T::kFamily == FAM_U4_V8) {
      cw = (qi == 0) ? (A & 0x0F0F0F0Fu) : ((A >> 4) & 0x0F0F0F0Fu);
    } else if constexpr (T::kFamily == FAM_Q2) {
      uint32_t X = (qi == 0) ? A : B;
      cw = X - 15u * ((X >> 4) & 0x0F0F0F0Fu);
    } else if constexpr (T::kFamily == FAM_Q3) {
      cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B & 0x0F0F0F0Fu);
    } else {
      cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) +
           (B - 15u * ((B >> 4) & 0x0F0F0F0Fu));
    }
    uint32_t qw = combine_and_lower<CodeId, false>(cw, (qi == 0) ? fw : 0u);
    out_q[4 * qi + 0] = static_cast<uint8_t>((qw >> 0) & 0xFFu);
    out_q[4 * qi + 1] = static_cast<uint8_t>((qw >> 8) & 0xFFu);
    out_q[4 * qi + 2] = static_cast<uint8_t>((qw >> 16) & 0xFFu);
    out_q[4 * qi + 3] = static_cast<uint8_t>((qw >> 24) & 0xFFu);
  }
}

// Fast compile-time full-256-piece ring step decoder (zero runtime wc/tail branching).
template <int CodeId>
__device__ __forceinline__ void decode_full_ring_step(
    const uint32_t* __restrict__ w,
    int t,
    uint8_t* __restrict__ out_q) {
  using T = FitqCodeTraits<CodeId>;
  uint32_t st = extract_tile_state<CodeId>(w, t);
  uint32_t A = st * fitq_k0_dyn(t);
  uint32_t B = st * fitq_k1_dyn(t);
  uint32_t fw = (T::kFBits > 0) ? extract_tile_fine<CodeId>(w + T::kWc, t) : 0u;

  constexpr int nq = T::kV / 4;
#pragma unroll
  for (int qi = 0; qi < nq; ++qi) {
    uint32_t cw = 0u;
    if constexpr (T::kFamily == FAM_V16_LIN) {
      cw = (A >> (2 * qi)) & 0x03030303u;
    } else if constexpr (T::kFamily == FAM_V16_TERN) {
      uint32_t S = A - ((A >> 1) & 0x55555555u);
      cw = (S >> (2 * qi)) & 0x03030303u;
    } else if constexpr (T::kFamily == FAM_U4_V8) {
      cw = (qi == 0) ? (A & 0x0F0F0F0Fu) : ((A >> 4) & 0x0F0F0F0Fu);
    } else if constexpr (T::kFamily == FAM_Q2) {
      uint32_t X = (qi == 0) ? A : B;
      cw = X - 15u * ((X >> 4) & 0x0F0F0F0Fu);
    } else if constexpr (T::kFamily == FAM_Q3) {
      cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B & 0x0F0F0F0Fu);
    } else {
      cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) +
           (B - 15u * ((B >> 4) & 0x0F0F0F0Fu));
    }
    uint32_t qw = combine_and_lower<CodeId, false>(cw, (qi == 0) ? fw : 0u);
    out_q[4 * qi + 0] = static_cast<uint8_t>((qw >> 0) & 0xFFu);
    out_q[4 * qi + 1] = static_cast<uint8_t>((qw >> 8) & 0xFFu);
    out_q[4 * qi + 2] = static_cast<uint8_t>((qw >> 16) & 0xFFu);
    out_q[4 * qi + 3] = static_cast<uint8_t>((qw >> 24) & 0xFFu);
  }
}

}  // namespace vllm_fitq
