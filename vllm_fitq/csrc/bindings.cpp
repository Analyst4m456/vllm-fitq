// SPDX-License-Identifier: Apache-2.0
// Pybind11 bindings for vllm_fitq._C CUDA kernels.
#include "fitq2_ops.h"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/extension.h>

namespace {

c10::ScalarType decode_dtype_code(int64_t code) {
  switch (code) {
    case 0: return torch::kFloat32;
    case 1: return torch::kBFloat16;
    case 2: return torch::kFloat16;
    default:
      TORCH_CHECK(false, "Invalid out_dtype_code: ", code, " (expected 0=f32, 1=bf16, 2=f16)");
  }
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "Independent FITQ 2.0 sm_80+ CUDA kernels";

  m.def("rot_a8_quant", &vllm_fitq::rot_a8_quant,
        "Stage 1: sign_in + Sylvester FWHT + block-128 dynamic A8 + S_tok");

  m.def("moe_rot_a8_quant", &vllm_fitq::moe_rot_a8_quant,
        "Stage 1 (MoE): per-expert sign_in + Sylvester FWHT + block-128 dynamic A8 + S_tok");

  m.def("inv_rot_out",
        [](const torch::Tensor& y_rot, const std::optional<torch::Tensor>& out_signs,
           int64_t rot_out, int64_t out_dtype_code) {
          return vllm_fitq::inv_rot_out(y_rot, out_signs, rot_out, decode_dtype_code(out_dtype_code));
        },
        "Stage 4: inverse output Sylvester FWHT + out_signs");

  m.def("moe_inv_rot_out",
        [](const torch::Tensor& y_rot, const torch::Tensor& out_signs,
           const torch::Tensor& expert_per_row, int64_t rot_out, int64_t out_dtype_code) {
          return vllm_fitq::moe_inv_rot_out(
              y_rot, out_signs, expert_per_row, rot_out, decode_dtype_code(out_dtype_code));
        },
        "Stage 4 (MoE): per-expert inverse output Sylvester FWHT + out_signs");

  m.def("moe_inv_rot_out_combine",
        [](const torch::Tensor& y_rot, const torch::Tensor& out_signs,
           const torch::Tensor& expert_per_row, const torch::Tensor& topk_weights,
           int64_t num_tokens, int64_t top_k, int64_t rot_out, int64_t out_dtype_code) {
          return vllm_fitq::moe_inv_rot_out_combine(
              y_rot, out_signs, expert_per_row, topk_weights,
              num_tokens, top_k, rot_out, decode_dtype_code(out_dtype_code));
        },
        "Fused Stage 4 (MoE w2): inv_rot_out(128) + topk_weights + FP32-accumulated combine");

  m.def("moe_inv_rot_silu_rot_a8", &vllm_fitq::moe_inv_rot_silu_rot_a8,
        "Fused mid-MoE: w13 inv_rot_out(128) + SiLU-and-mul (optional clamp) + w2 rot_a8_quant(128)");

  m.def("packed_gemv",
        [](const torch::Tensor& a_i8, const torch::Tensor& scale, const torch::Tensor& s_tok,
           const torch::Tensor& streams, const torch::Tensor& s_row,
           int64_t code_id, double unit, int64_t a8_block_size, int64_t out_dtype_code) {
          return vllm_fitq::packed_gemv(
              a_i8, scale, s_tok, streams, s_row, code_id, unit, a8_block_size,
              decode_dtype_code(out_dtype_code));
        },
        "Regime A: dp4a GEMV over input-major [K/16, N/16, W] tiles");

  m.def("packed_gemm_mma",
        [](const torch::Tensor& a_i8, const torch::Tensor& scale, const torch::Tensor& s_tok,
           const torch::Tensor& streams, const torch::Tensor& s_row,
           int64_t code_id, double unit, int64_t a8_block_size, int64_t out_dtype_code) {
          return vllm_fitq::packed_gemm_mma(
              a_i8, scale, s_tok, streams, s_row, code_id, unit, a8_block_size,
              decode_dtype_code(out_dtype_code));
        },
        "Regime B: sm_80+ mma.sync.m16n8k32 INT8 Tensor Core GEMM");

  m.def("packed_block_dots", &vllm_fitq::packed_block_dots,
        "Exact int32 block-128 dot products for FITQ 2.0 conformance testing");

  m.def("packed_a16_matmul",
        [](const torch::Tensor& x, const torch::Tensor& streams, const torch::Tensor& s_row,
           int64_t code_id, double unit, int64_t out_dtype_code) {
          return vllm_fitq::packed_a16_matmul(
              x, streams, s_row, code_id, unit, decode_dtype_code(out_dtype_code));
        },
        "Unrotated A16 packed matmul (rot_in == 1)");

  m.def("plain8_a8_matmul",
        [](const torch::Tensor& a_i8, const torch::Tensor& scale, const torch::Tensor& q_u8,
           const torch::Tensor& s_row, int64_t a8_block_size, int64_t out_dtype_code) {
          return vllm_fitq::plain8_a8_matmul(
              a_i8, scale, q_u8, s_row, a8_block_size, decode_dtype_code(out_dtype_code));
        },
        "Plain8 A8 matmul (rot_in > 1)");

  m.def("plain8_a16_matmul",
        [](const torch::Tensor& x, const torch::Tensor& q_u8, const torch::Tensor& s_row,
           int64_t out_dtype_code) {
          return vllm_fitq::plain8_a16_matmul(x, q_u8, s_row, decode_dtype_code(out_dtype_code));
        },
        "Plain8 A16 matmul (rot_in == 1)");

  m.def("dequant_packed_weight", &vllm_fitq::dequant_packed_weight,
        "Dequantize input-major packed weight to rotated FP32 [N, K]");

  m.def("embedding_int8row",
        [](const torch::Tensor& indices, const torch::Tensor& q_u8, const torch::Tensor& scales,
           int64_t out_dtype_code) {
          return vllm_fitq::embedding_int8row(indices, q_u8, scales, decode_dtype_code(out_dtype_code));
        },
        "int8row embedding table lookup");

  m.def("embedding_packedrow",
        [](const torch::Tensor& indices, const torch::Tensor& streams, const torch::Tensor& scales,
           int64_t d, int64_t code_id, double unit, int64_t out_dtype_code) {
          return vllm_fitq::embedding_packedrow(
              indices, streams, scales, d, code_id, unit, decode_dtype_code(out_dtype_code));
        },
        "packedrow embedding table lookup");

  m.def("dequant_packedrow",
        [](const torch::Tensor& streams, const torch::Tensor& scales,
           int64_t d, int64_t code_id, double unit, int64_t out_dtype_code) {
          return vllm_fitq::dequant_packedrow(
              streams, scales, d, code_id, unit, decode_dtype_code(out_dtype_code));
        },
        "Full dequantize of packedrow table");

  m.def("int8row_matmul",
        [](const torch::Tensor& x, const torch::Tensor& q_u8, const torch::Tensor& scales,
           int64_t out_dtype_code) {
          return vllm_fitq::int8row_matmul(
              x, q_u8, scales, decode_dtype_code(out_dtype_code));
        },
        "On-the-fly int8row LM-head matmul (zero multi-GB temp allocation)");

  m.def("packedrow_matmul",
        [](const torch::Tensor& x, const torch::Tensor& streams, const torch::Tensor& scales,
           int64_t d, int64_t code_id, double unit, int64_t out_dtype_code) {
          return vllm_fitq::packedrow_matmul(
              x, streams, scales, d, code_id, unit, decode_dtype_code(out_dtype_code));
        },
        "On-the-fly packedrow LM-head matmul (zero multi-GB temp allocation)");

  m.def("moe_packed_gemm",
        [](const torch::Tensor& a_i8, const torch::Tensor& scale, const torch::Tensor& s_tok,
           const torch::Tensor& streams, const torch::Tensor& s_row,
           const torch::Tensor& sorted_token_ids, const torch::Tensor& expert_ids,
           const torch::Tensor& num_tokens_post_padded,
           const std::optional<torch::Tensor>& topk_weights,
           int64_t num_valid_tokens, int64_t top_k, int64_t a_row_div,
           int64_t block_size, int64_t code_id, double unit, int64_t a8_block_size,
           int64_t out_dtype_code) {
          return vllm_fitq::moe_packed_gemm(
              a_i8, scale, s_tok, streams, s_row,
              sorted_token_ids, expert_ids, num_tokens_post_padded, topk_weights,
              num_valid_tokens, top_k, a_row_div, block_size, code_id, unit, a8_block_size,
              decode_dtype_code(out_dtype_code));
        },
        "Grouped MoE GEMV/MMA kernel (CUDA Graph safe)");

  m.def("moe_packed_gemm_mixed_into", &vllm_fitq::moe_packed_gemm_mixed_into,
        "Grouped MoE mixed-code GEMV/MMA writing in-place into out (CUDA Graph safe)");

  m.def("moe_packed_gemm_mixed_fused_into", &vllm_fitq::moe_packed_gemm_mixed_fused_into,
        "Grouped MoE fused multi-code GEMV/MMA writing in-place into out (single-launch decode, CUDA Graph safe)");

  m.def("moe_packed_a16_gemm_into", &vllm_fitq::moe_packed_a16_gemm_into,
        "Grouped MoE unrotated A16 packed GEMM writing in-place into out (rot_in == 1)");

  m.def("moe_plain8_gemm_into", &vllm_fitq::moe_plain8_gemm_into,
        "Grouped MoE plain8 A8/A16 GEMM writing in-place into out (CUDA Graph safe)");
}
