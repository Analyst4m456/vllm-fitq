// SPDX-License-Identifier: Apache-2.0
// Clean-room FITQ 2.0 15-code LUT-free trellis unpacker (`FORMAT.md` v2.0 §2-§3).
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

// Frozen FITQ 2.0 hash multipliers (FORMAT.md §2).
__device__ __constant__ static const uint32_t kFitqK0[4] = {
    0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u,
};
__device__ __constant__ static const uint32_t kFitqK1[4] = {
    0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u,
};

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
    if (s == 0) return wf[3 * g + 0] & 0x07070707u;
    if (s == 1) return (wf[3 * g + 0] >> 3) & 0x07070707u;
    if (s == 2) return wf[3 * g + 1] & 0x07070707u;
    if (s == 3) return (wf[3 * g + 1] >> 3) & 0x07070707u;
    if (s == 4) return wf[3 * g + 2] & 0x07070707u;
    if (s == 5) return (wf[3 * g + 2] >> 3) & 0x07070707u;
    if (s == 6) {
      return ((wf[3 * g + 0] >> 6) & 0x03030303u) |
             ((wf[3 * g + 1] >> 4) & 0x04040404u);
    }
    return ((wf[3 * g + 1] >> 7) & 0x01010101u) |
           ((wf[3 * g + 2] >> 5) & 0x06060606u);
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

// Compute the 4 packed int8x4 words (16 contiguous K elements) for row `r` (0..15) of a 16x16 tile.
// When SignedI8=true: returns signed int8x4 ready for __dp4a / mma.sync.s8 (XOR 0x80 applied for fq5/fq5p5/fq6).
// When SignedI8=false: returns raw unsigned uint8x4 code values q in [0, 240].
template <int CodeId, bool SignedI8 = true>
__device__ __forceinline__ void decode_tile_row(
    const uint32_t* __restrict__ tile_w, int r, uint32_t out_q4[4]) {
  using T = FitqCodeTraits<CodeId>;

  if constexpr (T::kV == 16) {
    // 1 step produces all 16 values of row `r` (4 quads).
    int t = r;
    uint32_t st = extract_tile_state<CodeId>(tile_w, t);
    uint32_t A = st * kFitqK0[t & 3];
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
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      int t = (r << 1) | h;
      uint32_t st = extract_tile_state<CodeId>(tile_w, t);
      uint32_t A = st * kFitqK0[t & 3];
      if constexpr (T::kFamily == FAM_U4_V8) {
        out_q4[2 * h + 0] = A & 0x0F0F0F0Fu;
        out_q4[2 * h + 1] = (A >> 4) & 0x0F0F0F0Fu;
      } else {  // FAM_Q2
        uint32_t B = st * kFitqK1[t & 3];
        out_q4[2 * h + 0] = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
        out_q4[2 * h + 1] = B - 15u * ((B >> 4) & 0x0F0F0F0Fu);
      }
    }
  } else {
    // V == 4: 4 steps per row (`4*r + 0..3`), phase ph == j == 0..3.
    const uint32_t* wf = tile_w + T::kWc;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int t = (r << 2) | j;
      uint32_t st = extract_tile_state<CodeId>(tile_w, t);
      uint32_t A = st * kFitqK0[j];
      uint32_t cw;
      if constexpr (T::kFamily == FAM_Q2) {
        cw = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
      } else if constexpr (T::kFamily == FAM_Q3) {
        uint32_t B = st * kFitqK1[j];
        cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B & 0x0F0F0F0Fu);
      } else {  // FAM_Q4
        uint32_t B = st * kFitqK1[j];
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
// into `out_q[0..V-1]` as raw uint8 values (used for packedrow tail rings).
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
  uint32_t A = st * kFitqK0[t & 3];
  uint32_t B = st * kFitqK1[t & 3];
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

}  // namespace vllm_fitq
