# SPDX-License-Identifier: Apache-2.0
"""torch.library custom_op wrappers for vllm_fitq._C CUDA kernels.

Registered with FakeTensor implementations so `torch.compile` and vLLM piecewise
CUDA Graph capture trace through every FITQ 2.0 op with zero graph breaks.
"""
from __future__ import annotations

import torch

from vllm_fitq import _C

_DTYPE_TO_CODE: dict[torch.dtype, int] = {
    torch.float32: 0,
    torch.bfloat16: 1,
    torch.float16: 2,
}
_CODE_TO_DTYPE: dict[int, torch.dtype] = {v: k for k, v in _DTYPE_TO_CODE.items()}

# Default decode->prefill MMA crossover threshold (Regime A vs Regime B).
DEFAULT_MMA_THRESHOLD = 4


def dtype_to_code(dtype: torch.dtype) -> int:
    code = _DTYPE_TO_CODE.get(dtype)
    if code is None:
        raise ValueError(f"Unsupported FITQ output dtype: {dtype}")
    return code


@torch.library.custom_op("vllm_fitq::rot_a8_quant", mutates_args=())
def _op_rot_a8_quant(
    x: torch.Tensor,
    sign_in: torch.Tensor | None,
    rot_in: int,
    a8_block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _C.rot_a8_quant(x, sign_in, rot_in, a8_block_size)


@_op_rot_a8_quant.register_fake
def _fake_rot_a8_quant(
    x: torch.Tensor,
    sign_in: torch.Tensor | None,
    rot_in: int,
    a8_block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    M, K = x.shape
    eff_a8 = K if a8_block_size <= 0 else a8_block_size
    nb = K // eff_a8
    return (
        torch.empty((M, K), device=x.device, dtype=torch.int8),
        torch.empty((M, nb), device=x.device, dtype=torch.float32),
        torch.empty((M,), device=x.device, dtype=torch.float32),
        torch.empty((M, nb), device=x.device, dtype=torch.int32),
    )


@torch.library.custom_op("vllm_fitq::moe_rot_a8_quant", mutates_args=())
def _op_moe_rot_a8_quant(
    x: torch.Tensor,
    sign_in: torch.Tensor,
    expert_per_row: torch.Tensor,
    rot_in: int,
    a8_block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _C.moe_rot_a8_quant(x, sign_in, expert_per_row, rot_in, a8_block_size)


@_op_moe_rot_a8_quant.register_fake
def _fake_moe_rot_a8_quant(
    x: torch.Tensor,
    sign_in: torch.Tensor,
    expert_per_row: torch.Tensor,
    rot_in: int,
    a8_block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    M, K = x.shape
    eff_a8 = K if a8_block_size <= 0 else a8_block_size
    nb = K // eff_a8
    return (
        torch.empty((M, K), device=x.device, dtype=torch.int8),
        torch.empty((M, nb), device=x.device, dtype=torch.float32),
        torch.empty((M,), device=x.device, dtype=torch.float32),
        torch.empty((M, nb), device=x.device, dtype=torch.int32),
    )


@torch.library.custom_op("vllm_fitq::inv_rot_out", mutates_args=())
def _op_inv_rot_out(
    y_rot: torch.Tensor,
    out_signs: torch.Tensor | None,
    rot_out: int,
    out_dtype_code: int,
) -> torch.Tensor:
    return _C.inv_rot_out(y_rot, out_signs, rot_out, out_dtype_code)


@_op_inv_rot_out.register_fake
def _fake_inv_rot_out(
    y_rot: torch.Tensor,
    out_signs: torch.Tensor | None,
    rot_out: int,
    out_dtype_code: int,
) -> torch.Tensor:
    return torch.empty(
        y_rot.shape, device=y_rot.device, dtype=_CODE_TO_DTYPE[out_dtype_code]
    )


@torch.library.custom_op("vllm_fitq::moe_inv_rot_out", mutates_args=())
def _op_moe_inv_rot_out(
    y_rot: torch.Tensor,
    out_signs: torch.Tensor,
    expert_per_row: torch.Tensor,
    rot_out: int,
    out_dtype_code: int,
) -> torch.Tensor:
    return _C.moe_inv_rot_out(y_rot, out_signs, expert_per_row, rot_out, out_dtype_code)


@_op_moe_inv_rot_out.register_fake
def _fake_moe_inv_rot_out(
    y_rot: torch.Tensor,
    out_signs: torch.Tensor,
    expert_per_row: torch.Tensor,
    rot_out: int,
    out_dtype_code: int,
) -> torch.Tensor:
    return torch.empty(
        y_rot.shape, device=y_rot.device, dtype=_CODE_TO_DTYPE[out_dtype_code]
    )


@torch.library.custom_op("vllm_fitq::moe_inv_rot_out_combine", mutates_args=())
def _op_moe_inv_rot_out_combine(
    y_rot: torch.Tensor,
    out_signs: torch.Tensor,
    expert_per_row: torch.Tensor,
    topk_weights: torch.Tensor,
    num_tokens: int,
    top_k: int,
    rot_out: int,
    out_dtype_code: int,
    expert_id_offset: int = 0,
) -> torch.Tensor:
    return _C.moe_inv_rot_out_combine(
        y_rot,
        out_signs,
        expert_per_row,
        topk_weights,
        num_tokens,
        top_k,
        rot_out,
        out_dtype_code,
        expert_id_offset,
    )


@_op_moe_inv_rot_out_combine.register_fake
def _fake_moe_inv_rot_out_combine(
    y_rot: torch.Tensor,
    out_signs: torch.Tensor,
    expert_per_row: torch.Tensor,
    topk_weights: torch.Tensor,
    num_tokens: int,
    top_k: int,
    rot_out: int,
    out_dtype_code: int,
    expert_id_offset: int = 0,
) -> torch.Tensor:
    return torch.empty(
        (num_tokens, y_rot.shape[1]),
        device=y_rot.device,
        dtype=_CODE_TO_DTYPE[out_dtype_code],
    )


@torch.library.custom_op("vllm_fitq::moe_inv_rot_silu_rot_a8", mutates_args=())
def _op_moe_inv_rot_silu_rot_a8(
    w13_rot: torch.Tensor,
    w13_out_signs: torch.Tensor,
    w2_sign_in: torch.Tensor,
    expert_per_row: torch.Tensor,
    w2_shared_sign: bool,
    rot_out: int,
    rot_in: int,
    a8_block_size: int,
    clamp_limit: float,
    expert_id_offset: int = 0,
    return_block_sum: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _C.moe_inv_rot_silu_rot_a8(
        w13_rot,
        w13_out_signs,
        w2_sign_in,
        expert_per_row,
        w2_shared_sign,
        rot_out,
        rot_in,
        a8_block_size,
        clamp_limit,
        expert_id_offset,
        return_block_sum,
    )


@_op_moe_inv_rot_silu_rot_a8.register_fake
def _fake_moe_inv_rot_silu_rot_a8(
    w13_rot: torch.Tensor,
    w13_out_signs: torch.Tensor,
    w2_sign_in: torch.Tensor,
    expert_per_row: torch.Tensor,
    w2_shared_sign: bool,
    rot_out: int,
    rot_in: int,
    a8_block_size: int,
    clamp_limit: float,
    expert_id_offset: int = 0,
    return_block_sum: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    R = w13_rot.shape[0]
    I = w13_rot.shape[1] // 2
    nb = I // a8_block_size
    bsum = (
        torch.empty((R, nb), device=w13_rot.device, dtype=torch.int32)
        if return_block_sum
        else torch.empty((0,), device=w13_rot.device, dtype=torch.int32)
    )
    return (
        torch.empty((R, I), device=w13_rot.device, dtype=torch.int8),
        torch.empty((R, nb), device=w13_rot.device, dtype=torch.float32),
        torch.empty((R,), device=w13_rot.device, dtype=torch.float32),
        bsum,
    )


@torch.library.custom_op("vllm_fitq::moe_prep_rot_align_16", mutates_args=())
def _op_moe_prep_rot_align_16(
    x: torch.Tensor,
    sign_in: torch.Tensor | None,
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor | None,
    global_num_experts: int,
    num_local_experts: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    return _C.moe_prep_rot_align_16(
        x, sign_in, topk_ids, expert_map, global_num_experts, num_local_experts
    )


@_op_moe_prep_rot_align_16.register_fake
def _fake_moe_prep_rot_align_16(
    x: torch.Tensor,
    sign_in: torch.Tensor | None,
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor | None,
    global_num_experts: int,
    num_local_experts: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    M, K = x.shape
    R = M * topk_ids.shape[1]
    nb = K // 128
    max_blocks = max(1, R)
    max_dense = max(1, R // 3)
    dev = x.device
    return (
        torch.empty((M, K), device=dev, dtype=torch.int8),
        torch.empty((M, nb), device=dev, dtype=torch.float32),
        torch.empty((M,), device=dev, dtype=torch.float32),
        torch.empty((max_blocks * 16,), device=dev, dtype=torch.int32),
        torch.empty((max_blocks,), device=dev, dtype=torch.int32),
        torch.empty((1,), device=dev, dtype=torch.int32),
        torch.empty((max_blocks,), device=dev, dtype=torch.int32),
        torch.empty((max_dense,), device=dev, dtype=torch.int32),
        torch.empty((2,), device=dev, dtype=torch.int32),
    )


@torch.library.custom_op("vllm_fitq::packed_matmul", mutates_args=())
def _op_packed_matmul(
    a_i8: torch.Tensor,
    scale: torch.Tensor,
    s_tok: torch.Tensor,
    streams: torch.Tensor,
    s_row: torch.Tensor,
    code_id: int,
    unit: float,
    a8_block_size: int,
    out_dtype_code: int,
    regime: int,  # 0=auto, 1=gemv, 2=mma
) -> torch.Tensor:
    use_mma = (regime == 2) or (regime == 0 and a_i8.shape[0] > DEFAULT_MMA_THRESHOLD)
    if use_mma:
        return _C.packed_gemm_mma(
            a_i8, scale, s_tok, streams, s_row, code_id, unit, a8_block_size, out_dtype_code
        )
    return _C.packed_gemv(
        a_i8, scale, s_tok, streams, s_row, code_id, unit, a8_block_size, out_dtype_code
    )


@_op_packed_matmul.register_fake
def _fake_packed_matmul(
    a_i8: torch.Tensor,
    scale: torch.Tensor,
    s_tok: torch.Tensor,
    streams: torch.Tensor,
    s_row: torch.Tensor,
    code_id: int,
    unit: float,
    a8_block_size: int,
    out_dtype_code: int,
    regime: int,
) -> torch.Tensor:
    M = a_i8.shape[0]
    N = streams.shape[1] * 16
    return torch.empty((M, N), device=a_i8.device, dtype=_CODE_TO_DTYPE[out_dtype_code])


@torch.library.custom_op("vllm_fitq::packed_a16_matmul", mutates_args=())
def _op_packed_a16_matmul(
    x: torch.Tensor,
    streams: torch.Tensor,
    s_row: torch.Tensor,
    code_id: int,
    unit: float,
    out_dtype_code: int,
) -> torch.Tensor:
    return _C.packed_a16_matmul(x, streams, s_row, code_id, unit, out_dtype_code)


@_op_packed_a16_matmul.register_fake
def _fake_packed_a16_matmul(
    x: torch.Tensor,
    streams: torch.Tensor,
    s_row: torch.Tensor,
    code_id: int,
    unit: float,
    out_dtype_code: int,
) -> torch.Tensor:
    M = x.shape[0]
    N = streams.shape[1] * 16
    return torch.empty((M, N), device=x.device, dtype=_CODE_TO_DTYPE[out_dtype_code])


@torch.library.custom_op("vllm_fitq::plain8_a8_matmul", mutates_args=())
def _op_plain8_a8_matmul(
    a_i8: torch.Tensor,
    scale: torch.Tensor,
    q_u8: torch.Tensor,
    s_row: torch.Tensor,
    a8_block_size: int,
    out_dtype_code: int,
) -> torch.Tensor:
    return _C.plain8_a8_matmul(a_i8, scale, q_u8, s_row, a8_block_size, out_dtype_code)


@_op_plain8_a8_matmul.register_fake
def _fake_plain8_a8_matmul(
    a_i8: torch.Tensor,
    scale: torch.Tensor,
    q_u8: torch.Tensor,
    s_row: torch.Tensor,
    a8_block_size: int,
    out_dtype_code: int,
) -> torch.Tensor:
    return torch.empty(
        (a_i8.shape[0], q_u8.shape[0]),
        device=a_i8.device,
        dtype=_CODE_TO_DTYPE[out_dtype_code],
    )


@torch.library.custom_op("vllm_fitq::plain8_a16_matmul", mutates_args=())
def _op_plain8_a16_matmul(
    x: torch.Tensor,
    q_u8: torch.Tensor,
    s_row: torch.Tensor,
    out_dtype_code: int,
) -> torch.Tensor:
    return _C.plain8_a16_matmul(x, q_u8, s_row, out_dtype_code)


@_op_plain8_a16_matmul.register_fake
def _fake_plain8_a16_matmul(
    x: torch.Tensor,
    q_u8: torch.Tensor,
    s_row: torch.Tensor,
    out_dtype_code: int,
) -> torch.Tensor:
    return torch.empty(
        (x.shape[0], q_u8.shape[0]),
        device=x.device,
        dtype=_CODE_TO_DTYPE[out_dtype_code],
    )


@torch.library.custom_op("vllm_fitq::embedding_int8row", mutates_args=())
def _op_embedding_int8row(
    indices: torch.Tensor,
    q_u8: torch.Tensor,
    scales: torch.Tensor,
    out_dtype_code: int,
) -> torch.Tensor:
    return _C.embedding_int8row(indices, q_u8, scales, out_dtype_code)


@_op_embedding_int8row.register_fake
def _fake_embedding_int8row(
    indices: torch.Tensor,
    q_u8: torch.Tensor,
    scales: torch.Tensor,
    out_dtype_code: int,
) -> torch.Tensor:
    return torch.empty(
        (*indices.shape, q_u8.shape[1]),
        device=q_u8.device,
        dtype=_CODE_TO_DTYPE[out_dtype_code],
    )


@torch.library.custom_op("vllm_fitq::embedding_packedrow", mutates_args=())
def _op_embedding_packedrow(
    indices: torch.Tensor,
    streams: torch.Tensor,
    scales: torch.Tensor,
    d: int,
    code_id: int,
    unit: float,
    out_dtype_code: int,
) -> torch.Tensor:
    return _C.embedding_packedrow(indices, streams, scales, d, code_id, unit, out_dtype_code)


@_op_embedding_packedrow.register_fake
def _fake_embedding_packedrow(
    indices: torch.Tensor,
    streams: torch.Tensor,
    scales: torch.Tensor,
    d: int,
    code_id: int,
    unit: float,
    out_dtype_code: int,
) -> torch.Tensor:
    return torch.empty(
        (*indices.shape, d),
        device=streams.device,
        dtype=_CODE_TO_DTYPE[out_dtype_code],
    )


@torch.library.custom_op("vllm_fitq::dequant_packedrow", mutates_args=())
def _op_dequant_packedrow(
    streams: torch.Tensor,
    scales: torch.Tensor,
    d: int,
    code_id: int,
    unit: float,
    out_dtype_code: int,
) -> torch.Tensor:
    return _C.dequant_packedrow(streams, scales, d, code_id, unit, out_dtype_code)


@_op_dequant_packedrow.register_fake
def _fake_dequant_packedrow(
    streams: torch.Tensor,
    scales: torch.Tensor,
    d: int,
    code_id: int,
    unit: float,
    out_dtype_code: int,
) -> torch.Tensor:
    return torch.empty(
        (streams.shape[0], d),
        device=streams.device,
        dtype=_CODE_TO_DTYPE[out_dtype_code],
    )


@torch.library.custom_op("vllm_fitq::int8row_matmul", mutates_args=())
def _op_int8row_matmul(
    x: torch.Tensor,
    q_u8: torch.Tensor,
    scales: torch.Tensor,
    out_dtype_code: int,
) -> torch.Tensor:
    return _C.int8row_matmul(x, q_u8, scales, out_dtype_code)


@_op_int8row_matmul.register_fake
def _fake_int8row_matmul(
    x: torch.Tensor,
    q_u8: torch.Tensor,
    scales: torch.Tensor,
    out_dtype_code: int,
) -> torch.Tensor:
    return torch.empty(
        (x.shape[0], q_u8.shape[0]),
        device=x.device,
        dtype=_CODE_TO_DTYPE[out_dtype_code],
    )


@torch.library.custom_op("vllm_fitq::packedrow_matmul", mutates_args=())
def _op_packedrow_matmul(
    x: torch.Tensor,
    streams: torch.Tensor,
    scales: torch.Tensor,
    d: int,
    code_id: int,
    unit: float,
    out_dtype_code: int,
) -> torch.Tensor:
    return _C.packedrow_matmul(x, streams, scales, d, code_id, unit, out_dtype_code)


@_op_packedrow_matmul.register_fake
def _fake_packedrow_matmul(
    x: torch.Tensor,
    streams: torch.Tensor,
    scales: torch.Tensor,
    d: int,
    code_id: int,
    unit: float,
    out_dtype_code: int,
) -> torch.Tensor:
    return torch.empty(
        (x.shape[0], streams.shape[0]),
        device=x.device,
        dtype=_CODE_TO_DTYPE[out_dtype_code],
    )


@torch.library.custom_op("vllm_fitq::moe_packed_gemm", mutates_args=())
def _op_moe_packed_gemm(
    a_i8: torch.Tensor,
    scale: torch.Tensor,
    s_tok: torch.Tensor,
    streams: torch.Tensor,
    s_row: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    topk_weights: torch.Tensor | None,
    num_valid_tokens: int,
    top_k: int,
    a_row_div: int,
    block_size: int,
    code_id: int,
    unit: float,
    a8_block_size: int,
    out_dtype_code: int,
) -> torch.Tensor:
    return _C.moe_packed_gemm(
        a_i8,
        scale,
        s_tok,
        streams,
        s_row,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        topk_weights,
        num_valid_tokens,
        top_k,
        a_row_div,
        block_size,
        code_id,
        unit,
        a8_block_size,
        out_dtype_code,
    )


@_op_moe_packed_gemm.register_fake
def _fake_moe_packed_gemm(
    a_i8: torch.Tensor,
    scale: torch.Tensor,
    s_tok: torch.Tensor,
    streams: torch.Tensor,
    s_row: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    topk_weights: torch.Tensor | None,
    num_valid_tokens: int,
    top_k: int,
    a_row_div: int,
    block_size: int,
    code_id: int,
    unit: float,
    a8_block_size: int,
    out_dtype_code: int,
) -> torch.Tensor:
    N = streams.shape[2] * 16
    return torch.empty(
        (num_valid_tokens * top_k, N),
        device=a_i8.device,
        dtype=_CODE_TO_DTYPE[out_dtype_code],
    )


@torch.library.custom_op("vllm_fitq::moe_packed_gemm_mixed_into", mutates_args=("out",))
def _op_moe_packed_gemm_mixed_into(
    out: torch.Tensor,
    a_i8: torch.Tensor,
    scale: torch.Tensor,
    s_tok: torch.Tensor,
    streams_flat: torch.Tensor,
    expert_stream_offsets: torch.Tensor,
    expert_code_ids: torch.Tensor,
    s_row: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    topk_weights: torch.Tensor | None,
    num_valid_tokens: int,
    top_k: int,
    a_row_div: int,
    block_size: int,
    target_code_id: int,
    unit: float,
    a8_block_size: int,
) -> None:
    _C.moe_packed_gemm_mixed_into(
        out,
        a_i8,
        scale,
        s_tok,
        streams_flat,
        expert_stream_offsets,
        expert_code_ids,
        s_row,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        topk_weights,
        num_valid_tokens,
        top_k,
        a_row_div,
        block_size,
        target_code_id,
        unit,
        a8_block_size,
    )


@_op_moe_packed_gemm_mixed_into.register_fake
def _fake_moe_packed_gemm_mixed_into(
    out: torch.Tensor,
    a_i8: torch.Tensor,
    scale: torch.Tensor,
    s_tok: torch.Tensor,
    streams_flat: torch.Tensor,
    expert_stream_offsets: torch.Tensor,
    expert_code_ids: torch.Tensor,
    s_row: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    topk_weights: torch.Tensor | None,
    num_valid_tokens: int,
    top_k: int,
    a_row_div: int,
    block_size: int,
    target_code_id: int,
    unit: float,
    a8_block_size: int,
) -> None:
    return None


@torch.library.custom_op("vllm_fitq::moe_packed_gemm_mixed_fused_into", mutates_args=("out",))
def _op_moe_packed_gemm_mixed_fused_into(
    out: torch.Tensor,
    a_i8: torch.Tensor,
    scale: torch.Tensor,
    s_tok: torch.Tensor,
    streams_flat: torch.Tensor,
    expert_stream_offsets: torch.Tensor,
    expert_code_ids: torch.Tensor,
    s_row: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    topk_weights: torch.Tensor | None,
    num_valid_tokens: int,
    top_k: int,
    a_row_div: int,
    block_size: int,
    code_mask: int,
    code_units: list[float],
    a8_block_size: int,
    sparse_bids: torch.Tensor | None = None,
    dense_bids: torch.Tensor | None = None,
    bucket_counts: torch.Tensor | None = None,
    unique_experts_per_token: bool = False,
) -> None:
    _C.moe_packed_gemm_mixed_fused_into(
        out,
        a_i8,
        scale,
        s_tok,
        streams_flat,
        expert_stream_offsets,
        expert_code_ids,
        s_row,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        topk_weights,
        num_valid_tokens,
        top_k,
        a_row_div,
        block_size,
        code_mask,
        code_units,
        a8_block_size,
        sparse_bids,
        dense_bids,
        bucket_counts,
        unique_experts_per_token,
    )


@_op_moe_packed_gemm_mixed_fused_into.register_fake
def _fake_moe_packed_gemm_mixed_fused_into(
    out: torch.Tensor,
    a_i8: torch.Tensor,
    scale: torch.Tensor,
    s_tok: torch.Tensor,
    streams_flat: torch.Tensor,
    expert_stream_offsets: torch.Tensor,
    expert_code_ids: torch.Tensor,
    s_row: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    topk_weights: torch.Tensor | None,
    num_valid_tokens: int,
    top_k: int,
    a_row_div: int,
    block_size: int,
    code_mask: int,
    code_units: list[float],
    a8_block_size: int,
    sparse_bids: torch.Tensor | None = None,
    dense_bids: torch.Tensor | None = None,
    bucket_counts: torch.Tensor | None = None,
    unique_experts_per_token: bool = False,
) -> None:
    return None


@torch.library.custom_op("vllm_fitq::moe_packed_a16_gemm_into", mutates_args=("out",))
def _op_moe_packed_a16_gemm_into(
    out: torch.Tensor,
    x: torch.Tensor,
    streams: torch.Tensor,
    expert_stream_offsets: torch.Tensor | None,
    expert_code_ids: torch.Tensor | None,
    s_row: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    topk_weights: torch.Tensor | None,
    num_valid_tokens: int,
    top_k: int,
    a_row_div: int,
    block_size: int,
    target_code_id: int,
    unit: float,
) -> None:
    _C.moe_packed_a16_gemm_into(
        out,
        x,
        streams,
        expert_stream_offsets,
        expert_code_ids,
        s_row,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        topk_weights,
        num_valid_tokens,
        top_k,
        a_row_div,
        block_size,
        target_code_id,
        unit,
    )


@_op_moe_packed_a16_gemm_into.register_fake
def _fake_moe_packed_a16_gemm_into(
    out: torch.Tensor,
    x: torch.Tensor,
    streams: torch.Tensor,
    expert_stream_offsets: torch.Tensor | None,
    expert_code_ids: torch.Tensor | None,
    s_row: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    topk_weights: torch.Tensor | None,
    num_valid_tokens: int,
    top_k: int,
    a_row_div: int,
    block_size: int,
    target_code_id: int,
    unit: float,
) -> None:
    return None


@torch.library.custom_op("vllm_fitq::moe_plain8_gemm_into", mutates_args=("out",))
def _op_moe_plain8_gemm_into(
    out: torch.Tensor,
    a_or_x: torch.Tensor,
    scale: torch.Tensor | None,
    q_u8: torch.Tensor,
    expert_q_offsets: torch.Tensor | None,
    expert_code_ids: torch.Tensor | None,
    s_row: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    topk_weights: torch.Tensor | None,
    num_valid_tokens: int,
    top_k: int,
    a_row_div: int,
    block_size: int,
    a8_block_size: int,
) -> None:
    _C.moe_plain8_gemm_into(
        out,
        a_or_x,
        scale,
        q_u8,
        expert_q_offsets,
        expert_code_ids,
        s_row,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        topk_weights,
        num_valid_tokens,
        top_k,
        a_row_div,
        block_size,
        a8_block_size,
    )


@_op_moe_plain8_gemm_into.register_fake
def _fake_moe_plain8_gemm_into(
    out: torch.Tensor,
    a_or_x: torch.Tensor,
    scale: torch.Tensor | None,
    q_u8: torch.Tensor,
    expert_q_offsets: torch.Tensor | None,
    expert_code_ids: torch.Tensor | None,
    s_row: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    topk_weights: torch.Tensor | None,
    num_valid_tokens: int,
    top_k: int,
    a_row_div: int,
    block_size: int,
    a8_block_size: int,
) -> None:
    return None


# ---- Clean Python facade ----

def rot_a8_quant(
    x: torch.Tensor,
    sign_in: torch.Tensor | None,
    rot_in: int,
    a8_block_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _op_rot_a8_quant(x, sign_in, rot_in, a8_block_size)


def moe_rot_a8_quant(
    x: torch.Tensor,
    sign_in: torch.Tensor,
    expert_per_row: torch.Tensor,
    rot_in: int,
    a8_block_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _op_moe_rot_a8_quant(x, sign_in, expert_per_row, rot_in, a8_block_size)


def inv_rot_out(
    y_rot: torch.Tensor,
    out_signs: torch.Tensor | None,
    rot_out: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    return _op_inv_rot_out(y_rot, out_signs, rot_out, dtype_to_code(out_dtype))


def moe_inv_rot_out(
    y_rot: torch.Tensor,
    out_signs: torch.Tensor,
    expert_per_row: torch.Tensor,
    rot_out: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    return _op_moe_inv_rot_out(
        y_rot, out_signs, expert_per_row, rot_out, dtype_to_code(out_dtype)
    )


def moe_inv_rot_out_combine(
    y_rot: torch.Tensor,
    out_signs: torch.Tensor,
    expert_per_row: torch.Tensor,
    topk_weights: torch.Tensor,
    num_tokens: int,
    top_k: int,
    rot_out: int,
    out_dtype: torch.dtype,
    expert_id_offset: int = 0,
) -> torch.Tensor:
    return _op_moe_inv_rot_out_combine(
        y_rot,
        out_signs,
        expert_per_row,
        topk_weights,
        num_tokens,
        top_k,
        rot_out,
        dtype_to_code(out_dtype),
        expert_id_offset,
    )


def moe_inv_rot_silu_rot_a8(
    w13_rot: torch.Tensor,
    w13_out_signs: torch.Tensor,
    w2_sign_in: torch.Tensor,
    expert_per_row: torch.Tensor,
    w2_shared_sign: bool,
    rot_out: int = 128,
    rot_in: int = 128,
    a8_block_size: int = 128,
    clamp_limit: float = 0.0,
    expert_id_offset: int = 0,
    return_block_sum: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _op_moe_inv_rot_silu_rot_a8(
        w13_rot,
        w13_out_signs,
        w2_sign_in,
        expert_per_row,
        w2_shared_sign,
        rot_out,
        rot_in,
        a8_block_size,
        clamp_limit,
        expert_id_offset,
        return_block_sum,
    )


def moe_prep_rot_align_16(
    x: torch.Tensor,
    sign_in: torch.Tensor | None,
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor | None,
    global_num_experts: int,
    num_local_experts: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    return _op_moe_prep_rot_align_16(
        x, sign_in, topk_ids, expert_map, global_num_experts, num_local_experts
    )


def packed_matmul(
    a_i8: torch.Tensor,
    scale: torch.Tensor,
    s_tok: torch.Tensor,
    streams: torch.Tensor,
    s_row: torch.Tensor,
    code_id: int,
    unit: float,
    a8_block_size: int = 128,
    out_dtype: torch.dtype = torch.float32,
    regime: str = "auto",
) -> torch.Tensor:
    r_code = {"auto": 0, "gemv": 1, "mma": 2}[regime]
    return _op_packed_matmul(
        a_i8,
        scale,
        s_tok,
        streams,
        s_row,
        code_id,
        unit,
        a8_block_size,
        dtype_to_code(out_dtype),
        r_code,
    )


def packed_a16_matmul(
    x: torch.Tensor,
    streams: torch.Tensor,
    s_row: torch.Tensor,
    code_id: int,
    unit: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    return _op_packed_a16_matmul(x, streams, s_row, code_id, unit, dtype_to_code(out_dtype))


def plain8_a8_matmul(
    a_i8: torch.Tensor,
    scale: torch.Tensor,
    q_u8: torch.Tensor,
    s_row: torch.Tensor,
    a8_block_size: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    return _op_plain8_a8_matmul(
        a_i8, scale, q_u8, s_row, a8_block_size, dtype_to_code(out_dtype)
    )


def plain8_a16_matmul(
    x: torch.Tensor,
    q_u8: torch.Tensor,
    s_row: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    return _op_plain8_a16_matmul(x, q_u8, s_row, dtype_to_code(out_dtype))


def embedding_int8row(
    indices: torch.Tensor,
    q_u8: torch.Tensor,
    scales: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    return _op_embedding_int8row(indices, q_u8, scales, dtype_to_code(out_dtype))


def embedding_packedrow(
    indices: torch.Tensor,
    streams: torch.Tensor,
    scales: torch.Tensor,
    d: int,
    code_id: int,
    unit: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    return _op_embedding_packedrow(
        indices, streams, scales, d, code_id, unit, dtype_to_code(out_dtype)
    )


def dequant_packedrow(
    streams: torch.Tensor,
    scales: torch.Tensor,
    d: int,
    code_id: int,
    unit: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    return _op_dequant_packedrow(
        streams, scales, d, code_id, unit, dtype_to_code(out_dtype)
    )


def int8row_matmul(
    x: torch.Tensor,
    q_u8: torch.Tensor,
    scales: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    return _op_int8row_matmul(x, q_u8, scales, dtype_to_code(out_dtype))


def packedrow_matmul(
    x: torch.Tensor,
    streams: torch.Tensor,
    scales: torch.Tensor,
    d: int,
    code_id: int,
    unit: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    return _op_packedrow_matmul(
        x, streams, scales, d, code_id, unit, dtype_to_code(out_dtype)
    )


def dequant_packed_weight(
    streams: torch.Tensor,
    s_row: torch.Tensor,
    code_id: int,
    unit: float,
) -> torch.Tensor:
    return _C.dequant_packed_weight(streams, s_row, code_id, unit)


def packed_block_dots(
    a_i8: torch.Tensor,
    streams: torch.Tensor,
    code_id: int,
    a8_block_size: int = 128,
) -> torch.Tensor:
    return _C.packed_block_dots(a_i8, streams, code_id, a8_block_size)


def moe_packed_gemm(
    a_i8: torch.Tensor,
    scale: torch.Tensor,
    s_tok: torch.Tensor,
    streams: torch.Tensor,
    s_row: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    topk_weights: torch.Tensor | None,
    num_valid_tokens: int,
    top_k: int,
    a_row_div: int,
    block_size: int,
    code_id: int,
    unit: float,
    a8_block_size: int = 128,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    return _op_moe_packed_gemm(
        a_i8,
        scale,
        s_tok,
        streams,
        s_row,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        topk_weights,
        num_valid_tokens,
        top_k,
        a_row_div,
        block_size,
        code_id,
        unit,
        a8_block_size,
        dtype_to_code(out_dtype),
    )


def moe_packed_gemm_mixed_into(
    out: torch.Tensor,
    a_i8: torch.Tensor,
    scale: torch.Tensor,
    s_tok: torch.Tensor,
    streams_flat: torch.Tensor,
    expert_stream_offsets: torch.Tensor,
    expert_code_ids: torch.Tensor,
    s_row: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    topk_weights: torch.Tensor | None,
    num_valid_tokens: int,
    top_k: int,
    a_row_div: int,
    block_size: int,
    target_code_id: int,
    unit: float,
    a8_block_size: int = 128,
) -> None:
    _op_moe_packed_gemm_mixed_into(
        out,
        a_i8,
        scale,
        s_tok,
        streams_flat,
        expert_stream_offsets,
        expert_code_ids,
        s_row,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        topk_weights,
        num_valid_tokens,
        top_k,
        a_row_div,
        block_size,
        target_code_id,
        unit,
        a8_block_size,
    )


def moe_packed_gemm_mixed_fused_into(
    out: torch.Tensor,
    a_i8: torch.Tensor,
    scale: torch.Tensor,
    s_tok: torch.Tensor,
    streams_flat: torch.Tensor,
    expert_stream_offsets: torch.Tensor,
    expert_code_ids: torch.Tensor,
    s_row: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    topk_weights: torch.Tensor | None,
    num_valid_tokens: int,
    top_k: int,
    a_row_div: int,
    block_size: int,
    code_mask: int,
    code_units: list[float],
    a8_block_size: int = 128,
    sparse_bids: torch.Tensor | None = None,
    dense_bids: torch.Tensor | None = None,
    bucket_counts: torch.Tensor | None = None,
    unique_experts_per_token: bool = False,
) -> None:
    _op_moe_packed_gemm_mixed_fused_into(
        out,
        a_i8,
        scale,
        s_tok,
        streams_flat,
        expert_stream_offsets,
        expert_code_ids,
        s_row,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        topk_weights,
        num_valid_tokens,
        top_k,
        a_row_div,
        block_size,
        code_mask,
        code_units,
        a8_block_size,
        sparse_bids,
        dense_bids,
        bucket_counts,
        unique_experts_per_token,
    )


def moe_packed_a16_gemm_into(
    out: torch.Tensor,
    x: torch.Tensor,
    streams: torch.Tensor,
    expert_stream_offsets: torch.Tensor | None,
    expert_code_ids: torch.Tensor | None,
    s_row: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    topk_weights: torch.Tensor | None,
    num_valid_tokens: int,
    top_k: int,
    a_row_div: int,
    block_size: int,
    target_code_id: int,
    unit: float,
) -> None:
    _op_moe_packed_a16_gemm_into(
        out,
        x,
        streams,
        expert_stream_offsets,
        expert_code_ids,
        s_row,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        topk_weights,
        num_valid_tokens,
        top_k,
        a_row_div,
        block_size,
        target_code_id,
        unit,
    )


def moe_plain8_gemm_into(
    out: torch.Tensor,
    a_or_x: torch.Tensor,
    scale: torch.Tensor | None,
    q_u8: torch.Tensor,
    expert_q_offsets: torch.Tensor | None,
    expert_code_ids: torch.Tensor | None,
    s_row: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    topk_weights: torch.Tensor | None,
    num_valid_tokens: int,
    top_k: int,
    a_row_div: int,
    block_size: int,
    a8_block_size: int = 128,
) -> None:
    _op_moe_plain8_gemm_into(
        out,
        a_or_x,
        scale,
        q_u8,
        expert_q_offsets,
        expert_code_ids,
        s_row,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        topk_weights,
        num_valid_tokens,
        top_k,
        a_row_div,
        block_size,
        a8_block_size,
    )
