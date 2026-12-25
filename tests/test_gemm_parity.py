# SPDX-License-Identifier: Apache-2.0
"""GEMV vs MMA vs FP32 reference parity, TP slicing, plain8, and MoE kernel tests."""
from __future__ import annotations

import pytest
import torch

from vllm_fitq import ops
from vllm_fitq.codes import ALL_15_CODE_NAMES, CODE_SPECS


def _make_random_packed(N: int, K: int, code: str, device: torch.device, seed: int = 0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    spec = CODE_SPECS[code]
    streams = torch.randint(
        -(1 << 31), (1 << 31) - 1, (K // 16, N // 16, spec.W), generator=g, dtype=torch.int32
    ).to(device)
    s_row = (0.04 + 0.12 * torch.rand((N,), generator=g, dtype=torch.float32)).to(device)
    unit = float(torch.tensor([spec.default_unit_hex], dtype=torch.int32).view(torch.float32).item())
    return streams, s_row, unit, spec


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("code", ["fq0p5", "fq1p75", "fq3", "fq3p5", "fq4", "fq5", "fq5p5", "fq6"])
@pytest.mark.parametrize("M", [1, 3, 8, 9, 31, 64, 129, 512])
def test_gemv_mma_parity_non_square(code: str, M: int):
    device = torch.device("cuda")
    N, K = 304, 512  # N=304 is NOT a multiple of 64 (tests MMA N-tail bounds!)
    streams, s_row, unit, spec = _make_random_packed(
        N, K, code, device, seed=M + CODE_SPECS[code].code_id
    )

    g = torch.Generator(device="cpu").manual_seed(1000 + M)
    x = torch.randn((M, K), generator=g, dtype=torch.bfloat16).to(device)
    sign_in = torch.randint(-(1 << 31), (1 << 31) - 1, (K // 32,), generator=g, dtype=torch.int32).to(device)

    a_i8, scale, s_tok, _ = ops.rot_a8_quant(x, sign_in, rot_in=128, a8_block_size=128)
    y_gemv = ops.packed_matmul(a_i8, scale, s_tok, streams, s_row, spec.code_id, unit, 128, torch.float32, regime="gemv")
    y_mma = ops.packed_matmul(a_i8, scale, s_tok, streams, s_row, spec.code_id, unit, 128, torch.float32, regime="mma")

    # Compare against exact FP32 reference over quantized A8 activations
    w_rot = ops.dequant_packed_weight(streams, s_row, spec.code_id, unit)  # [N, K]
    a_deq = (a_i8.to(torch.float32).view(M, K // 128, 128) * scale.unsqueeze(-1)).view(M, K)
    y_ref = torch.matmul(a_deq, w_rot.t())

    torch.testing.assert_close(y_gemv, y_mma, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(y_mma, y_ref, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_large_m_4096_and_tp2_slices():
    device = torch.device("cuda")
    M, N, K = 4096, 1024, 1024
    streams, s_row, unit, spec = _make_random_packed(N, K, "fq3", device, seed=42)
    g = torch.Generator(device="cpu").manual_seed(99)
    x = torch.randn((M, K), generator=g, dtype=torch.bfloat16).to(device)
    sign_in = torch.randint(-(1 << 31), (1 << 31) - 1, (K // 32,), generator=g, dtype=torch.int32).to(device)

    a_i8, scale, s_tok, _ = ops.rot_a8_quant(x, sign_in, rot_in=128, a8_block_size=128)
    y_full = ops.packed_matmul(a_i8, scale, s_tok, streams, s_row, spec.code_id, unit, 128, torch.float32, regime="mma")

    # Column-parallel TP=2 slice along N (dim=1 of input-major [K/16, N/16, W])
    n_tiles = N // 16
    half_nt = n_tiles // 2
    y_col0 = ops.packed_matmul(
        a_i8, scale, s_tok, streams[:, :half_nt, :].contiguous(), s_row[: N // 2].contiguous(),
        spec.code_id, unit, 128, torch.float32, regime="mma"
    )
    y_col1 = ops.packed_matmul(
        a_i8, scale, s_tok, streams[:, half_nt:, :].contiguous(), s_row[N // 2 :].contiguous(),
        spec.code_id, unit, 128, torch.float32, regime="mma"
    )
    torch.testing.assert_close(torch.cat([y_col0, y_col1], dim=1), y_full, rtol=1e-5, atol=1e-5)

    # Row-parallel TP=2 slice along K (dim=0 of input-major [K/16, N/16, W])
    half_kt = (K // 16) // 2
    a0, sc0, st0, _ = ops.rot_a8_quant(x[:, : K // 2], sign_in[: K // 64], rot_in=128, a8_block_size=128)
    a1, sc1, st1, _ = ops.rot_a8_quant(x[:, K // 2 :], sign_in[K // 64 :], rot_in=128, a8_block_size=128)
    y_row0 = ops.packed_matmul(
        a0, sc0, st0, streams[:half_kt, :, :].contiguous(), s_row,
        spec.code_id, unit, 128, torch.float32, regime="mma"
    )
    y_row1 = ops.packed_matmul(
        a1, sc1, st1, streams[half_kt:, :, :].contiguous(), s_row,
        spec.code_id, unit, 128, torch.float32, regime="mma"
    )
    torch.testing.assert_close(y_row0 + y_row1, y_full, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_plain8_a8_and_a16():
    device = torch.device("cuda")
    M, N, K = 17, 256, 512
    g = torch.Generator(device="cpu").manual_seed(7)
    x = torch.randn((M, K), generator=g, dtype=torch.bfloat16).to(device)
    q_u8 = torch.randint(0, 256, (N, K), generator=g, dtype=torch.uint8).to(device)
    s_row = (0.02 + 0.1 * torch.rand((N,), generator=g, dtype=torch.float32)).to(device)
    sign_in = torch.randint(-(1 << 31), (1 << 31) - 1, (K // 32,), generator=g, dtype=torch.int32).to(device)

    # A16
    y_a16 = ops.plain8_a16_matmul(x, q_u8, s_row, torch.float32)
    w_f32 = (q_u8.to(torch.float32) - 128.0) * s_row[:, None]
    y_a16_ref = torch.matmul(x.to(torch.float32), w_f32.t())
    torch.testing.assert_close(y_a16, y_a16_ref, rtol=1e-4, atol=1e-4)

    # A8
    a_i8, scale, _, _ = ops.rot_a8_quant(x, sign_in, rot_in=128, a8_block_size=128)
    y_a8 = ops.plain8_a8_matmul(a_i8, scale, q_u8, s_row, 128, torch.float32)
    a_deq = (a_i8.to(torch.float32).view(M, K // 128, 128) * scale.unsqueeze(-1)).view(M, K)
    y_a8_ref = torch.matmul(a_deq, w_f32.t())
    torch.testing.assert_close(y_a8, y_a8_ref, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("block_size", [16, 64])
@pytest.mark.parametrize("code", ["fq2", "fq3", "fq5"])
def test_moe_packed_gemm_and_cuda_graph(block_size: int, code: str):
    device = torch.device("cuda")
    E, M, top_k, N, K = 8, 12, 2, 256, 512
    spec = CODE_SPECS[code]
    g = torch.Generator(device="cpu").manual_seed(123 + block_size)

    streams = torch.randint(
        -(1 << 31), (1 << 31) - 1, (E, K // 16, N // 16, spec.W), generator=g, dtype=torch.int32
    ).to(device)
    s_row = (0.04 + 0.1 * torch.rand((E, N), generator=g, dtype=torch.float32)).to(device)
    unit = float(torch.tensor([spec.default_unit_hex], dtype=torch.int32).view(torch.float32).item())

    x = torch.randn((M, K), generator=g, dtype=torch.bfloat16).to(device)
    sign_in = torch.randint(-(1 << 31), (1 << 31) - 1, (K // 32,), generator=g, dtype=torch.int32).to(device)
    a_i8, scale, s_tok, _ = ops.rot_a8_quant(x, sign_in, rot_in=128, a8_block_size=128)

    topk_ids = torch.randint(0, E, (M, top_k), generator=g, dtype=torch.int32)
    topk_weights = torch.softmax(torch.randn((M, top_k), generator=g), dim=-1).to(device)

    # Build aligned blocks (mimicking vLLM moe_align_block_size with sentinel = M * top_k)
    sentinel = M * top_k
    sorted_ids_list: list[int] = []
    expert_ids_list: list[int] = []
    flat_ids = topk_ids.view(-1).tolist()
    for e in range(E):
        slots = [i for i, eid in enumerate(flat_ids) if eid == e]
        if not slots:
            continue
        nblk = (len(slots) + block_size - 1) // block_size
        padded = slots + [sentinel] * (nblk * block_size - len(slots))
        sorted_ids_list.extend(padded)
        expert_ids_list.extend([e] * nblk)
    # Add 2 trailing empty padded blocks (tests CUDA Graph static shape over-allocation!)
    num_tokens_post_padded = torch.tensor([len(sorted_ids_list)], device=device, dtype=torch.int32)
    sorted_ids_list.extend([sentinel] * (2 * block_size))
    expert_ids_list.extend([-1, -1])

    sorted_token_ids = torch.tensor(sorted_ids_list, device=device, dtype=torch.int32)
    expert_ids = torch.tensor(expert_ids_list, device=device, dtype=torch.int32)

    out = ops.moe_packed_gemm(
        a_i8, scale, s_tok, streams, s_row,
        sorted_token_ids, expert_ids, num_tokens_post_padded,
        topk_weights.view(-1), M, top_k, top_k, block_size,
        spec.code_id, unit, 128, torch.float32,
    )

    # Reference: per-expert packed_matmul
    ref = torch.empty_like(out)
    for m in range(M):
        for k_idx in range(top_k):
            slot = m * top_k + k_idx
            e = int(topk_ids[m, k_idx].item())
            y_e = ops.packed_matmul(
                a_i8[m : m + 1], scale[m : m + 1], s_tok[m : m + 1],
                streams[e], s_row[e], spec.code_id, unit, 128, torch.float32, regime="gemv",
            )
            ref[slot] = y_e[0] * topk_weights[m, k_idx]

    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)

    # Verify 100% CUDA Graph capture & replay with zero host sync!
    g_out_buf = torch.empty_like(out)
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        g_res = ops.moe_packed_gemm(
            a_i8, scale, s_tok, streams, s_row,
            sorted_token_ids, expert_ids, num_tokens_post_padded,
            topk_weights.view(-1), M, top_k, top_k, block_size,
            spec.code_id, unit, 128, torch.float32,
        )
        g_out_buf.copy_(g_res)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(g_out_buf, ref, rtol=1e-4, atol=1e-4)
