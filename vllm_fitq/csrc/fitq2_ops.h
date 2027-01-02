// SPDX-License-Identifier: Apache-2.0
// Independent FITQ 2.0 CUDA kernel declarations.
#pragma once

#include <torch/extension.h>
#include <optional>
#include <vector>

namespace vllm_fitq {

// Stage 1: sign_in flip + normalized Sylvester FWHT + block-128 dynamic INT8 A8 + S_tok.
// Returns {a_i8 [M, K], scale [M, K/b_a8], S_tok [M], block_sum [M, K/b_a8]}.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
rot_a8_quant(
    const torch::Tensor& x,
    const std::optional<torch::Tensor>& sign_in,
    int64_t rot_in,
    int64_t a8_block_size);

// Stage 1 (MoE indexed variant): per-expert sign_in [E_local, ceil(K/32)] + FWHT + A8 + S_tok.
// Rows with expert_per_row[m] < 0 (or >= E_local) are cleanly zeroed (EP non-local slots).
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
moe_rot_a8_quant(
    const torch::Tensor& x,
    const torch::Tensor& sign_in,
    const torch::Tensor& expert_per_row,
    int64_t rot_in,
    int64_t a8_block_size);

// Stage 4: normalized Sylvester FWHT (block rot_out) + out_signs flip -> cast to out_dtype.
torch::Tensor inv_rot_out(
    const torch::Tensor& y_rot,
    const std::optional<torch::Tensor>& out_signs,
    int64_t rot_out,
    c10::ScalarType out_dtype);

// Stage 4 (MoE indexed variant): per-expert out_signs [E, ceil(N/32)] with expert_per_row [M_rows].
torch::Tensor moe_inv_rot_out(
    const torch::Tensor& y_rot,
    const torch::Tensor& out_signs,
    const torch::Tensor& expert_per_row,
    int64_t rot_out,
    c10::ScalarType out_dtype);

// Fused Stage 4 (MoE w2) + topk_weights multiply + FP32-accumulated combine -> [M, D].
// Eliminates intermediate [M*top_k, D] BF16 roundtrip and 3 separate epilogue launches.
torch::Tensor moe_inv_rot_out_combine(
    const torch::Tensor& y_rot,
    const torch::Tensor& out_signs,
    const torch::Tensor& expert_per_row,
    const torch::Tensor& topk_weights,
    int64_t num_tokens,
    int64_t top_k,
    int64_t rot_out,
    c10::ScalarType out_dtype,
    int64_t expert_id_offset = 0);

// Fused mid-MoE transition: w13 inv_rot_out(128) + SiLU-and-mul (optional clamp) + w2 rot_a8_quant(128).
// Eliminates [M*top_k, 2*I] and [M*top_k, I] intermediate global memory roundtrips.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
moe_inv_rot_silu_rot_a8(
    const torch::Tensor& w13_rot,
    const torch::Tensor& w13_out_signs,
    const torch::Tensor& w2_sign_in,
    const torch::Tensor& expert_per_row,
    bool w2_shared_sign,
    int64_t rot_out,
    int64_t rot_in,
    int64_t a8_block_size,
    double clamp_limit,
    int64_t expert_id_offset = 0,
    bool return_block_sum = true);

// Single-launch decode MoE prep co-kernel (block_size=16, R <= 512, num_local_experts <= 512):
// block 0 runs 1-CTA moe_align_and_classify_16 (Pigeonhole-compacted sparse/dense block lists),
// blocks 1..M run rot128_a8_128_fused_stok (20 warps, bsum=nullptr).
std::tuple<
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor>
moe_prep_rot_align_16(
    const torch::Tensor& x,
    const std::optional<torch::Tensor>& sign_in,
    const torch::Tensor& topk_ids,
    const std::optional<torch::Tensor>& expert_map,
    int64_t global_num_experts,
    int64_t num_local_experts);

// Stage 2+3 Regime A (decode, small M): dp4a GEMV over input-major [K/16, N/16, W] tiles.
// Output is FP32 [M, N] (when rot_out > 1) or out_dtype [M, N] (when rot_out == 1).
torch::Tensor packed_gemv(
    const torch::Tensor& a_i8,
    const torch::Tensor& scale,
    const torch::Tensor& s_tok,
    const torch::Tensor& streams,
    const torch::Tensor& s_row,
    int64_t code_id,
    double unit,
    int64_t a8_block_size,
    c10::ScalarType out_dtype);

// Diagnostic / conformance helper: compute exact int32 block-128 dot products [M, N, K/b_a8].
// Returns signed-i8 dots (for fq5/fq5p5/fq6) or direct unsigned-q dots (for fq0p5..fq4p5).
torch::Tensor packed_block_dots(
    const torch::Tensor& a_i8,
    const torch::Tensor& streams,
    int64_t code_id,
    int64_t a8_block_size);

// Unrotated A16 GEMV/GEMM for rot_in == 1 packed weights (no dynamic A8).
torch::Tensor packed_a16_matmul(
    const torch::Tensor& x,
    const torch::Tensor& streams,
    const torch::Tensor& s_row,
    int64_t code_id,
    double unit,
    c10::ScalarType out_dtype);

// Plain8 A8 GEMV/GEMM (rot_in > 1) and A16 (rot_in == 1).
torch::Tensor plain8_a8_matmul(
    const torch::Tensor& a_i8,
    const torch::Tensor& scale,
    const torch::Tensor& q_u8,
    const torch::Tensor& s_row,
    int64_t a8_block_size,
    c10::ScalarType out_dtype);

torch::Tensor plain8_a16_matmul(
    const torch::Tensor& x,
    const torch::Tensor& q_u8,
    const torch::Tensor& s_row,
    c10::ScalarType out_dtype);

// Full dequantize of input-major [K/16, N/16, W] packed weight -> rotated FP32 [N, K] (for tests / fallback).
torch::Tensor dequant_packed_weight(
    const torch::Tensor& streams,
    const torch::Tensor& s_row,
    int64_t code_id,
    double unit);

// Table lookups for int8row and packedrow (embeddings / LM head).
torch::Tensor embedding_int8row(
    const torch::Tensor& indices,
    const torch::Tensor& q_u8,
    const torch::Tensor& scales,
    c10::ScalarType out_dtype);

torch::Tensor embedding_packedrow(
    const torch::Tensor& indices,
    const torch::Tensor& streams,
    const torch::Tensor& scales,
    int64_t d,
    int64_t code_id,
    double unit,
    c10::ScalarType out_dtype);

torch::Tensor dequant_packedrow(
    const torch::Tensor& streams,
    const torch::Tensor& scales,
    int64_t d,
    int64_t code_id,
    double unit,
    c10::ScalarType out_dtype);

// On-the-fly LM-head matmul for int8row and packedrow (zero multi-GB temp allocation).
torch::Tensor int8row_matmul(
    const torch::Tensor& x,
    const torch::Tensor& q_u8,
    const torch::Tensor& scales,
    c10::ScalarType out_dtype);

torch::Tensor packedrow_matmul(
    const torch::Tensor& x,
    const torch::Tensor& streams,
    const torch::Tensor& scales,
    int64_t d,
    int64_t code_id,
    double unit,
    c10::ScalarType out_dtype);

// Stage 2+3 Regime B (prefill / batch, M > 8): sm_80+ mma.sync.m16n8k32 INT8 Tensor Core GEMM.
torch::Tensor packed_gemm_mma(
    const torch::Tensor& a_i8,
    const torch::Tensor& scale,
    const torch::Tensor& s_tok,
    const torch::Tensor& streams,
    const torch::Tensor& s_row,
    int64_t code_id,
    double unit,
    int64_t a8_block_size,
    c10::ScalarType out_dtype);

// Internal helper: sm_80+ INT8 Tensor Core GEMM for plain8_a8 (returns nullopt if shape/alignment ineligible).
std::optional<torch::Tensor> plain8_a8_mma_try(
    const torch::Tensor& a_i8,
    const torch::Tensor& scale,
    const torch::Tensor& q_u8,
    const torch::Tensor& s_row,
    int64_t eff_a8,
    c10::ScalarType out_dtype);

// Grouped MoE GEMV/GEMM (M1 uniform code per MoE layer, CUDA Graph compatible, zero host sync).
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
    const std::optional<torch::Tensor>& sparse_bids = std::nullopt,
    const std::optional<torch::Tensor>& dense_bids = std::nullopt,
    const std::optional<torch::Tensor>& bucket_counts = std::nullopt,
    bool unique_experts_per_token = false);

// Grouped MoE mixed-code GEMV/MMA writing in-place into `out` [num_valid_slots, N].
// Processes only blocks whose expert_code_ids[expert_id] == target_code_id.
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
    int64_t a8_block_size);

// Grouped MoE fused multi-code GEMV/MMA writing in-place into `out` [num_valid_slots, N].
// Dispatches all packed codes in `code_mask` (bit i = FitqCodeId i) via a single CTA-uniform
// fused kernel launch for decode GEMV (4 overlapping code bands + exact fallback) and loops
// per-code inside C++ for prefill MMA.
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
    const std::optional<torch::Tensor>& sparse_bids = std::nullopt,
    const std::optional<torch::Tensor>& dense_bids = std::nullopt,
    const std::optional<torch::Tensor>& bucket_counts = std::nullopt,
    bool unique_experts_per_token = false);

// Grouped MoE unrotated A16 packed GEMM (rot_in == 1, FORMAT.md §4) writing in-place into `out`.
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
    double unit);

// Grouped MoE plain8 GEMM (A8 when scale is present, A16 when nullopt) writing in-place into `out`.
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
    const std::optional<torch::Tensor>& sparse_bids = std::nullopt,
    const std::optional<torch::Tensor>& dense_bids = std::nullopt,
    const std::optional<torch::Tensor>& bucket_counts = std::nullopt,
    bool unique_experts_per_token = false);

}  // namespace vllm_fitq
