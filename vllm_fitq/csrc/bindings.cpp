// SPDX-License-Identifier: Apache-2.0
// Pybind11 bindings for vllm_fitq._C CUDA kernels and shared device SM tuning.
#include "fitq2_device_tuning.cuh"
#include "fitq2_ops.h"

#include <cuda_runtime_api.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/extension.h>
#include <atomic>

namespace vllm_fitq {
namespace {

std::atomic<int> g_hw_sm_cache[kFitqMaxDevices]{};
std::atomic<int> g_sm_override[kFitqMaxDevices]{};

int resolve_cuda_device(int dev) {
  if (dev < 0) {
    int cur = -1;
    cudaError_t err = cudaGetDevice(&cur);
    TORCH_CHECK(err == cudaSuccess && cur >= 0,
                "fitq2_device_tuning: cudaGetDevice failed: ", cudaGetErrorString(err));
    return cur;
  }
  return dev;
}

int query_hw_sm_count(int dev) {
  if (dev >= 0 && dev < kFitqMaxDevices) {
    int cached = g_hw_sm_cache[dev].load(std::memory_order_relaxed);
    if (cached > 0) {
      return cached;
    }
  }
  int sm_count = 0;
  cudaError_t err = cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);
  TORCH_CHECK(err == cudaSuccess && sm_count > 0,
              "fitq2_get_effective_sm_count: cudaDeviceGetAttribute(cudaDevAttrMultiProcessorCount, dev=",
              dev, ") failed: ", cudaGetErrorString(err));
  if (dev >= 0 && dev < kFitqMaxDevices) {
    g_hw_sm_cache[dev].store(sm_count, std::memory_order_relaxed);
  }
  return sm_count;
}

}  // namespace

int fitq2_get_effective_sm_count(int dev) {
  dev = resolve_cuda_device(dev);
  if (dev >= 0 && dev < kFitqMaxDevices) {
    int ov = g_sm_override[dev].load(std::memory_order_relaxed);
    if (ov > 0) {
      return ov;
    }
  }
  return query_hw_sm_count(dev);
}

int fitq2_set_device_tuning(int dev, int sm_count_override) {
  dev = resolve_cuda_device(dev);
  TORCH_CHECK(dev >= 0 && dev < kFitqMaxDevices,
              "fitq2_set_device_tuning: device index out of range: ", dev,
              " (expected 0..", kFitqMaxDevices - 1, ")");
  if (sm_count_override <= 0) {
    g_sm_override[dev].store(0, std::memory_order_relaxed);
    return query_hw_sm_count(dev);
  }
  g_sm_override[dev].store(sm_count_override, std::memory_order_relaxed);
  return sm_count_override;
}

}  // namespace vllm_fitq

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

  m.def("set_device_tuning", &vllm_fitq::fitq2_set_device_tuning,
        pybind11::arg("device") = -1,
        pybind11::arg("sm_count") = 0,
        "Set (sm_count > 0) or reset (sm_count <= 0) effective SM count for a CUDA device");

  m.def("get_device_sm_count", &vllm_fitq::fitq2_get_effective_sm_count,
        pybind11::arg("device") = -1,
        "Query effective SM count for a CUDA device (override if set, else hardware attribute)");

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
           int64_t num_tokens, int64_t top_k, int64_t rot_out, int64_t out_dtype_code,
           int64_t expert_id_offset) {
          return vllm_fitq::moe_inv_rot_out_combine(
              y_rot, out_signs, expert_per_row, topk_weights,
              num_tokens, top_k, rot_out, decode_dtype_code(out_dtype_code),
              expert_id_offset);
        },
        pybind11::arg("y_rot"), pybind11::arg("out_signs"), pybind11::arg("expert_per_row"),
        pybind11::arg("topk_weights"), pybind11::arg("num_tokens"), pybind11::arg("top_k"),
        pybind11::arg("rot_out"), pybind11::arg("out_dtype_code"),
        pybind11::arg("expert_id_offset") = 0,
        "Fused Stage 4 (MoE w2): inv_rot_out(128) + topk_weights + FP32-accumulated combine");

  m.def("moe_inv_rot_silu_rot_a8", &vllm_fitq::moe_inv_rot_silu_rot_a8,
        pybind11::arg("w13_rot"), pybind11::arg("w13_out_signs"), pybind11::arg("w2_sign_in"),
        pybind11::arg("expert_per_row"), pybind11::arg("w2_shared_sign"),
        pybind11::arg("rot_out"), pybind11::arg("rot_in"), pybind11::arg("a8_block_size"),
        pybind11::arg("clamp_limit"), pybind11::arg("expert_id_offset") = 0,
        pybind11::arg("return_block_sum") = true,
        "Fused mid-MoE: w13 inv_rot_out(128) + SiLU-and-mul (optional clamp) + w2 rot_a8_quant(128)");

  m.def("moe_prep_rot_align_16", &vllm_fitq::moe_prep_rot_align_16,
        "Single-launch decode MoE prep: 1-CTA align+Pigeonhole classify (block 0) + rot128_a8 (blocks 1..M)");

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
           int64_t out_dtype_code,
           const std::optional<torch::Tensor>& sparse_bids,
           const std::optional<torch::Tensor>& dense_bids,
           const std::optional<torch::Tensor>& bucket_counts,
           bool unique_experts_per_token) {
          return vllm_fitq::moe_packed_gemm(
              a_i8, scale, s_tok, streams, s_row,
              sorted_token_ids, expert_ids, num_tokens_post_padded, topk_weights,
              num_valid_tokens, top_k, a_row_div, block_size, code_id, unit, a8_block_size,
              decode_dtype_code(out_dtype_code),
              sparse_bids, dense_bids, bucket_counts, unique_experts_per_token);
        },
        pybind11::arg("a_i8"), pybind11::arg("scale"), pybind11::arg("s_tok"),
        pybind11::arg("streams"), pybind11::arg("s_row"),
        pybind11::arg("sorted_token_ids"), pybind11::arg("expert_ids"),
        pybind11::arg("num_tokens_post_padded"), pybind11::arg("topk_weights"),
        pybind11::arg("num_valid_tokens"), pybind11::arg("top_k"),
        pybind11::arg("a_row_div"), pybind11::arg("block_size"),
        pybind11::arg("code_id"), pybind11::arg("unit"), pybind11::arg("a8_block_size"),
        pybind11::arg("out_dtype_code"),
        pybind11::arg("sparse_bids") = std::nullopt,
        pybind11::arg("dense_bids") = std::nullopt,
        pybind11::arg("bucket_counts") = std::nullopt,
        pybind11::arg("unique_experts_per_token") = false,
        "Grouped MoE GEMV/MMA kernel (CUDA Graph safe, optional Pigeonhole compaction)");

  m.def("moe_packed_gemm_mixed_into", &vllm_fitq::moe_packed_gemm_mixed_into,
        "Grouped MoE mixed-code GEMV/MMA writing in-place into out (CUDA Graph safe)");

  m.def("moe_packed_gemm_mixed_fused_into", &vllm_fitq::moe_packed_gemm_mixed_fused_into,
        pybind11::arg("out"), pybind11::arg("a_i8"), pybind11::arg("scale"), pybind11::arg("s_tok"),
        pybind11::arg("streams_flat"), pybind11::arg("expert_stream_offsets"),
        pybind11::arg("expert_code_ids"), pybind11::arg("s_row"),
        pybind11::arg("sorted_token_ids"), pybind11::arg("expert_ids"),
        pybind11::arg("num_tokens_post_padded"), pybind11::arg("topk_weights"),
        pybind11::arg("num_valid_tokens"), pybind11::arg("top_k"),
        pybind11::arg("a_row_div"), pybind11::arg("block_size"),
        pybind11::arg("code_mask"), pybind11::arg("code_units"),
        pybind11::arg("a8_block_size"),
        pybind11::arg("sparse_bids") = std::nullopt,
        pybind11::arg("dense_bids") = std::nullopt,
        pybind11::arg("bucket_counts") = std::nullopt,
        pybind11::arg("unique_experts_per_token") = false,
        "Grouped MoE fused multi-code GEMV/MMA writing in-place into out (single-launch decode & prefill, CUDA Graph safe)");

  m.def("moe_packed_a16_gemm_into", &vllm_fitq::moe_packed_a16_gemm_into,
        "Grouped MoE unrotated A16 packed GEMM writing in-place into out (rot_in == 1)");

  m.def("moe_plain8_gemm_into", &vllm_fitq::moe_plain8_gemm_into,
        pybind11::arg("out"), pybind11::arg("a_or_x"), pybind11::arg("scale"),
        pybind11::arg("q_u8"), pybind11::arg("expert_q_offsets"),
        pybind11::arg("expert_code_ids"), pybind11::arg("s_row"),
        pybind11::arg("sorted_token_ids"), pybind11::arg("expert_ids"),
        pybind11::arg("num_tokens_post_padded"), pybind11::arg("topk_weights"),
        pybind11::arg("num_valid_tokens"), pybind11::arg("top_k"),
        pybind11::arg("a_row_div"), pybind11::arg("block_size"),
        pybind11::arg("a8_block_size"),
        pybind11::arg("sparse_bids") = std::nullopt,
        pybind11::arg("dense_bids") = std::nullopt,
        pybind11::arg("bucket_counts") = std::nullopt,
        pybind11::arg("unique_experts_per_token") = false,
        "Grouped MoE plain8 A8/A16 GEMM writing in-place into out (CUDA Graph safe, optional Pigeonhole compaction)");
}
