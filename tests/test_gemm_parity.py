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


def _build_aligned_moe_blocks(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_size: int,
    device: torch.device,
    expert_map: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    M, top_k = topk_ids.shape
    sentinel = M * top_k
    flat_ids = topk_ids.view(-1).tolist()
    sorted_ids_list: list[int] = []
    expert_ids_list: list[int] = []
    for e in range(num_experts):
        if expert_map is not None:
            local_e = int(expert_map[e].item())
            if local_e < 0:
                continue
        else:
            local_e = e
        slots = [i for i, eid in enumerate(flat_ids) if eid == e]
        if not slots:
            continue
        nblk = (len(slots) + block_size - 1) // block_size
        sorted_ids_list.extend(slots + [sentinel] * (nblk * block_size - len(slots)))
        expert_ids_list.extend([local_e] * nblk)
    num_tokens_post_padded = torch.tensor(
        [len(sorted_ids_list)], device=device, dtype=torch.int32
    )
    # Trailing padded blocks (mimicking static CUDA Graph over-allocation)
    sorted_ids_list.extend([sentinel] * (2 * block_size))
    expert_ids_list.extend([-1, -1])
    return (
        torch.tensor(sorted_ids_list, device=device, dtype=torch.int32),
        torch.tensor(expert_ids_list, device=device, dtype=torch.int32),
        num_tokens_post_padded,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("rot_in", [128, 256])
def test_moe_rot_a8_quant_and_inv_rot_out_per_expert_and_ep(rot_in: int):
    device = torch.device("cuda")
    E, M_rows, K = 4, 24, 512
    g = torch.Generator(device="cpu").manual_seed(300 + rot_in)
    x = torch.randn((M_rows, K), generator=g, dtype=torch.bfloat16).to(device)
    signs = torch.randint(
        -(1 << 31), (1 << 31) - 1, (E, K // 32), generator=g, dtype=torch.int32
    ).to(device)
    expert_per_row = torch.tensor(
        [i % E if (i % 5) != 0 else -1 for i in range(M_rows)],
        device=device,
        dtype=torch.int32,
    )
    # Inject NaN into non-local EP slots to prove kernels never read/propagate garbage!
    x_with_nan = x.clone()
    x_with_nan[expert_per_row < 0] = float("nan")

    a_i8, scale, s_tok, block_sum = ops.moe_rot_a8_quant(
        x_with_nan, signs, expert_per_row, rot_in=rot_in, a8_block_size=128
    )
    for m in range(M_rows):
        e = int(expert_per_row[m].item())
        if e < 0:
            assert torch.all(a_i8[m] == 0)
            assert torch.all(scale[m] == 0)
            assert float(s_tok[m].item()) == 0.0
            assert torch.all(block_sum[m] == 0)
        else:
            ref_a, ref_sc, ref_st, ref_bs = ops.rot_a8_quant(
                x[m : m + 1], signs[e], rot_in=rot_in, a8_block_size=128
            )
            assert torch.equal(a_i8[m], ref_a[0])
            assert torch.equal(block_sum[m], ref_bs[0])
            torch.testing.assert_close(scale[m], ref_sc[0], rtol=0.0, atol=0.0)
            torch.testing.assert_close(s_tok[m], ref_st[0], rtol=1e-6, atol=1e-6)

    # Also test moe_inv_rot_out EP NaN safety
    y_rot = torch.randn((M_rows, K), generator=g, dtype=torch.float32).to(device)
    y_rot[expert_per_row < 0] = float("nan")
    y_out = ops.moe_inv_rot_out(
        y_rot, signs, expert_per_row, rot_out=rot_in, out_dtype=torch.bfloat16
    )
    assert not torch.isnan(y_out).any()
    for m in range(M_rows):
        e = int(expert_per_row[m].item())
        if e < 0:
            assert torch.all(y_out[m] == 0)
        else:
            ref_y = ops.inv_rot_out(
                y_rot[m : m + 1], signs[e], rot_out=rot_in, out_dtype=torch.bfloat16
            )
            torch.testing.assert_close(y_out[m], ref_y[0], rtol=0.0, atol=0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_grid_x_over_65535_rows():
    """Verify DeepSeek 8K-prefill scale M > 65535 never hits CUDA grid.y=65535 limit."""
    device = torch.device("cuda")
    M = 65600
    K = 128
    N = 128
    x = torch.randn((M, K), device=device, dtype=torch.bfloat16)
    sign_1d = torch.zeros((K // 32,), device=device, dtype=torch.int32)
    signs_2d = torch.zeros((2, K // 32), device=device, dtype=torch.int32)
    exp_rows = torch.zeros((M,), device=device, dtype=torch.int32)

    a_i8, scale, s_tok, _ = ops.rot_a8_quant(x, sign_1d, rot_in=128, a8_block_size=128)
    assert a_i8.shape == (M, K) and s_tok.shape == (M,)

    a_m, sc_m, st_m, _ = ops.moe_rot_a8_quant(x, signs_2d, exp_rows, rot_in=128, a8_block_size=128)
    assert torch.equal(a_m, a_i8)

    y_f32 = torch.zeros((M, N), device=device, dtype=torch.float32)
    y_inv = ops.inv_rot_out(y_f32, sign_1d, rot_out=128, out_dtype=torch.bfloat16)
    assert y_inv.shape == (M, N)
    y_minv = ops.moe_inv_rot_out(y_f32, signs_2d, exp_rows, rot_out=128, out_dtype=torch.bfloat16)
    assert y_minv.shape == (M, N)

    q_u8 = torch.full((N, K), 129, device=device, dtype=torch.uint8)
    s_row = torch.ones((N,), device=device, dtype=torch.float32)
    y_p8 = ops.plain8_a8_matmul(a_i8, scale, q_u8, s_row, 128, torch.bfloat16)
    assert y_p8.shape == (M, N)
    y_p16 = ops.plain8_a16_matmul(x, q_u8, s_row, torch.bfloat16)
    assert y_p16.shape == (M, N)

    idx = torch.zeros((M,), device=device, dtype=torch.int64)
    scales = torch.ones((N,), device=device, dtype=torch.float16)
    emb = ops.embedding_int8row(idx, q_u8, scales, torch.bfloat16)
    assert emb.shape == (M, K)
    torch.cuda.synchronize()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("M", [1, 4, 8, 19])
@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_int8row_and_packedrow_matmul_parity(M: int, out_dtype: torch.dtype):
    from vllm_fitq.codes import packedrow_word_count

    device = torch.device("cuda")
    R, d = 320, 384  # d=384 tests 1 full 256-piece + 128-value tail ring!
    g = torch.Generator(device="cpu").manual_seed(500 + M)
    x = torch.randn((M, d), generator=g, dtype=out_dtype).to(device)
    q_u8 = torch.randint(0, 256, (R, d), generator=g, dtype=torch.uint8).to(device)
    scales = (0.005 + 0.02 * torch.rand((R,), generator=g, dtype=torch.float32)).to(torch.float16).to(device)

    y_i8 = ops.int8row_matmul(x, q_u8, scales, out_dtype)
    w_i8_ref = (q_u8.to(torch.float32) - 128.0) * scales.to(torch.float32).unsqueeze(1)
    if M <= 8 or out_dtype == torch.float32:
        y_i8_ref = torch.matmul(x.to(torch.float32), w_i8_ref.t()).to(out_dtype)
        tol = 1e-4 if out_dtype == torch.float32 else 2e-2
    else:
        # M > 8 uses chunked out_dtype (bf16/fp16) cuBLAS GEMM; verify exact match to F.linear(x, w.to(out_dtype)).
        y_i8_ref = torch.matmul(x, w_i8_ref.to(out_dtype).t())
        tol = 1e-2
    torch.testing.assert_close(y_i8, y_i8_ref, rtol=tol, atol=tol)

    for code in ("fq0p5", "fq3", "fq5"):
        spec = CODE_SPECS[code]
        rw = packedrow_word_count(d, spec)
        streams = torch.randint(
            -(1 << 31), (1 << 31) - 1, (R, rw), generator=g, dtype=torch.int32
        ).to(device)
        unit = float(torch.tensor([spec.default_unit_hex], dtype=torch.int32).view(torch.float32).item())

        y_pr = ops.packedrow_matmul(x, streams, scales, d, spec.code_id, unit, out_dtype)
        w_pr_ref = ops.dequant_packedrow(streams, scales, d, spec.code_id, unit, torch.float32)
        if M <= 8 or out_dtype == torch.float32:
            y_pr_ref = torch.matmul(x.to(torch.float32), w_pr_ref.t()).to(out_dtype)
        else:
            y_pr_ref = torch.matmul(x, w_pr_ref.to(out_dtype).t())
        torch.testing.assert_close(y_pr, y_pr_ref, rtol=tol, atol=tol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("block_size", [16, 64])
def test_moe_m2_mixed_codes_and_plain8_cuda_graph(block_size: int):
    """Test M2 mixed packed codes (fq2, fq3, fq5) + plain8 in one MoE layer + CUDA Graph."""
    device = torch.device("cuda")
    E, M, top_k, N, K = 8, 12, 2, 256, 512
    expert_kinds = ["fq2", "fq3", "fq5", "plain8", "fq2", "fq3", "fq5", "plain8"]
    g = torch.Generator(device="cpu").manual_seed(700 + block_size)

    s_row = (0.04 + 0.1 * torch.rand((E, N), generator=g, dtype=torch.float32)).to(device)
    x = torch.randn((M, K), generator=g, dtype=torch.bfloat16).to(device)
    sign_in = torch.randint(-(1 << 31), (1 << 31) - 1, (K // 32,), generator=g, dtype=torch.int32).to(device)
    a_i8, scale, s_tok, _ = ops.rot_a8_quant(x, sign_in, rot_in=128, a8_block_size=128)
    topk_ids = torch.randint(0, E, (M, top_k), generator=g, dtype=torch.int32)
    topk_weights = torch.softmax(torch.randn((M, top_k), generator=g), dim=-1).to(device)
    sorted_token_ids, expert_ids, ntp = _build_aligned_moe_blocks(topk_ids, E, block_size, device)

    # Pack tight flat buffers
    per_exp_streams: dict[int, torch.Tensor] = {}
    per_exp_q: dict[int, torch.Tensor] = {}
    stream_parts: list[torch.Tensor] = []
    q_parts: list[torch.Tensor] = []
    stream_offsets: list[int] = []
    q_offsets: list[int] = []
    code_ids: list[int] = []
    s_off = 0
    q_off = 0
    for e, kind in enumerate(expert_kinds):
        if kind == "plain8":
            q = torch.randint(0, 256, (N, K), generator=g, dtype=torch.uint8).to(device)
            per_exp_q[e] = q
            q_parts.append(q.reshape(-1))
            q_offsets.append(q_off)
            q_off += q.numel()
            stream_offsets.append(0)
            code_ids.append(-1)
        else:
            spec = CODE_SPECS[kind]
            st = torch.randint(
                -(1 << 31), (1 << 31) - 1, (K // 16, N // 16, spec.W), generator=g, dtype=torch.int32
            ).to(device)
            per_exp_streams[e] = st
            stream_parts.append(st.reshape(-1))
            stream_offsets.append(s_off)
            s_off += st.numel()
            q_offsets.append(0)
            code_ids.append(spec.code_id)

    streams_flat = torch.cat(stream_parts, dim=0)
    q_flat = torch.cat(q_parts, dim=0)
    t_s_off = torch.tensor(stream_offsets, device=device, dtype=torch.int64)
    t_q_off = torch.tensor(q_offsets, device=device, dtype=torch.int64)
    t_cids = torch.tensor(code_ids, device=device, dtype=torch.int32)

    def run_mixed(out_buf: torch.Tensor):
        for code_name in ("fq2", "fq3", "fq5"):
            spec = CODE_SPECS[code_name]
            unit = float(torch.tensor([spec.default_unit_hex], dtype=torch.int32).view(torch.float32).item())
            ops.moe_packed_gemm_mixed_into(
                out_buf, a_i8, scale, s_tok, streams_flat, t_s_off, t_cids, s_row,
                sorted_token_ids, expert_ids, ntp, topk_weights.view(-1),
                M, top_k, top_k, block_size, spec.code_id, unit, 128,
            )
        ops.moe_plain8_gemm_into(
            out_buf, a_i8, scale, q_flat, t_q_off, t_cids, s_row,
            sorted_token_ids, expert_ids, ntp, topk_weights.view(-1),
            M, top_k, top_k, block_size, 128,
        )

    out = torch.empty((M * top_k, N), device=device, dtype=torch.float32)
    run_mixed(out)

    # Exact reference
    ref = torch.empty_like(out)
    for m in range(M):
        for k_idx in range(top_k):
            slot = m * top_k + k_idx
            e = int(topk_ids[m, k_idx].item())
            kind = expert_kinds[e]
            if kind == "plain8":
                y_e = ops.plain8_a8_matmul(
                    a_i8[m : m + 1], scale[m : m + 1], per_exp_q[e], s_row[e], 128, torch.float32
                )
            else:
                spec = CODE_SPECS[kind]
                unit = float(torch.tensor([spec.default_unit_hex], dtype=torch.int32).view(torch.float32).item())
                y_e = ops.packed_matmul(
                    a_i8[m : m + 1], scale[m : m + 1], s_tok[m : m + 1],
                    per_exp_streams[e], s_row[e], spec.code_id, unit, 128, torch.float32, regime="gemv",
                )
            ref[slot] = y_e[0] * topk_weights[m, k_idx]

    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)

    # CUDA Graph capture & replay
    g_out = torch.empty_like(out)
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        run_mixed(g_out)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(g_out, ref, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("block_size", [16, 64])
def test_moe_unrotated_a16_exact_parity(block_size: int):
    """Verify rot_in == 1 MoE executes strict A16 (no dynamic A8 error on activation outliers)."""
    device = torch.device("cuda")
    E, M, top_k, N, K = 4, 10, 2, 128, 256
    spec = CODE_SPECS["fq3"]
    unit = float(torch.tensor([spec.default_unit_hex], dtype=torch.int32).view(torch.float32).item())
    g = torch.Generator(device="cpu").manual_seed(800 + block_size)

    streams = torch.randint(
        -(1 << 31), (1 << 31) - 1, (E, K // 16, N // 16, spec.W), generator=g, dtype=torch.int32
    ).to(device)
    q_u8 = torch.randint(0, 256, (E, N, K), generator=g, dtype=torch.uint8).to(device)
    s_row = (0.03 + 0.05 * torch.rand((E, N), generator=g, dtype=torch.float32)).to(device)

    # Activation with huge outlier (1000.0) + tiny values (0.01): dynamic A8 would crush tiny values to 0!
    x = (0.01 * torch.randn((M, K), generator=g, dtype=torch.float32)).to(device)
    x[:, 0] = 1000.0
    topk_ids = torch.randint(0, E, (M, top_k), generator=g, dtype=torch.int32)
    topk_weights = torch.softmax(torch.randn((M, top_k), generator=g), dim=-1).to(device)
    sorted_token_ids, expert_ids, ntp = _build_aligned_moe_blocks(topk_ids, E, block_size, device)

    out_pk = torch.empty((M * top_k, N), device=device, dtype=torch.float32)
    ops.moe_packed_a16_gemm_into(
        out_pk, x, streams, None, None, s_row,
        sorted_token_ids, expert_ids, ntp, topk_weights.view(-1),
        M, top_k, top_k, block_size, spec.code_id, unit,
    )
    out_p8 = torch.empty((M * top_k, N), device=device, dtype=torch.float32)
    ops.moe_plain8_gemm_into(
        out_p8, x, None, q_u8, None, None, s_row,
        sorted_token_ids, expert_ids, ntp, topk_weights.view(-1),
        M, top_k, top_k, block_size, 128,
    )

    ref_pk = torch.empty_like(out_pk)
    ref_p8 = torch.empty_like(out_p8)
    for m in range(M):
        for k_idx in range(top_k):
            slot = m * top_k + k_idx
            e = int(topk_ids[m, k_idx].item())
            w_pk = ops.dequant_packed_weight(streams[e], s_row[e], spec.code_id, unit)
            ref_pk[slot] = torch.matmul(x[m : m + 1], w_pk.t())[0] * topk_weights[m, k_idx]
            w_p8 = (q_u8[e].to(torch.float32) - 128.0) * s_row[e].unsqueeze(1)
            ref_p8[slot] = torch.matmul(x[m : m + 1], w_p8.t())[0] * topk_weights[m, k_idx]

    torch.testing.assert_close(out_pk, ref_pk, rtol=1e-4, atol=1e-3)
    torch.testing.assert_close(out_p8, ref_p8, rtol=1e-4, atol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_moe_block64_k_mod_32_eq_16_no_crash():
    """Verify moe_packed_gemm with block_size=64 and K % 32 == 16 / a8_block=16 never hits TORCH_CHECK."""
    device = torch.device("cuda")
    E, M, top_k, N, K = 4, 12, 2, 128, 144  # K % 32 == 16!
    spec = CODE_SPECS["fq4"]
    unit = float(torch.tensor([spec.default_unit_hex], dtype=torch.int32).view(torch.float32).item())
    g = torch.Generator(device="cpu").manual_seed(909)

    streams = torch.randint(
        -(1 << 31), (1 << 31) - 1, (E, K // 16, N // 16, spec.W), generator=g, dtype=torch.int32
    ).to(device)
    s_row = (0.04 + 0.06 * torch.rand((E, N), generator=g, dtype=torch.float32)).to(device)
    x = torch.randn((M, K), generator=g, dtype=torch.bfloat16).to(device)
    sign_in = torch.randint(-(1 << 31), (1 << 31) - 1, ((K + 31) // 32,), generator=g, dtype=torch.int32).to(device)
    a_i8, scale, s_tok, _ = ops.rot_a8_quant(x, sign_in, rot_in=16, a8_block_size=16)

    topk_ids = torch.randint(0, E, (M, top_k), generator=g, dtype=torch.int32)
    sorted_token_ids, expert_ids, ntp = _build_aligned_moe_blocks(topk_ids, E, 64, device)

    out = ops.moe_packed_gemm(
        a_i8, scale, s_tok, streams, s_row,
        sorted_token_ids, expert_ids, ntp, None,
        M, top_k, top_k, 64, spec.code_id, unit, 16, torch.float32,
    )
    ref = torch.empty_like(out)
    for m in range(M):
        for k_idx in range(top_k):
            slot = m * top_k + k_idx
            e = int(topk_ids[m, k_idx].item())
            ref[slot] = ops.packed_matmul(
                a_i8[m : m + 1], scale[m : m + 1], s_tok[m : m + 1],
                streams[e], s_row[e], spec.code_id, unit, 16, torch.float32, regime="gemv",
            )[0]
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("code", ["fq0p75", "fq1p25", "fq1p75"])
def test_p1_odd_nt_w_mod4_eq2_dense_a16_and_moe_m2(code: str):
    """Test odd num_nt (N=304) with W%4==2 codes across GEMV, MMA, A16, and M2 flat offsets."""
    device = torch.device("cuda")
    N, K = 304, 512  # num_nt = 19 (odd!) -> kt_stride % 4 == 2
    streams, s_row, unit, spec = _make_random_packed(N, K, code, device, seed=1100 + CODE_SPECS[code].code_id)
    g = torch.Generator(device="cpu").manual_seed(1200 + spec.code_id)

    for M in (1, 3, 9, 17, 33, 65):
        x = torch.randn((M, K), generator=g, dtype=torch.bfloat16).to(device)
        sign_in = torch.randint(-(1 << 31), (1 << 31) - 1, (K // 32,), generator=g, dtype=torch.int32).to(device)
        a_i8, scale, s_tok, _ = ops.rot_a8_quant(x, sign_in, rot_in=128, a8_block_size=128)
        y_gemv = ops.packed_matmul(a_i8, scale, s_tok, streams, s_row, spec.code_id, unit, 128, torch.float32, regime="gemv")
        y_mma = ops.packed_matmul(a_i8, scale, s_tok, streams, s_row, spec.code_id, unit, 128, torch.float32, regime="mma")
        w_rot = ops.dequant_packed_weight(streams, s_row, spec.code_id, unit)
        a_deq = (a_i8.to(torch.float32).view(M, K // 128, 128) * scale.unsqueeze(-1)).view(M, K)
        y_ref = torch.matmul(a_deq, w_rot.t())
        torch.testing.assert_close(y_gemv, y_ref, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(y_mma, y_ref, rtol=1e-4, atol=1e-4)

    # Outlier-safe packed_a16_matmul for M=1, 3, 19
    w_rot = ops.dequant_packed_weight(streams, s_row, spec.code_id, unit)
    for M in (1, 3, 19):
        x_out = (0.01 * torch.randn((M, K), generator=g, dtype=torch.float32)).to(device)
        x_out[:, 0] = 1000.0
        y_a16 = ops.packed_a16_matmul(x_out, streams, s_row, spec.code_id, unit, torch.float32)
        y_a16_ref = torch.matmul(x_out, w_rot.t())
        torch.testing.assert_close(y_a16, y_a16_ref, rtol=1e-4, atol=1e-3)

    # M2 MoE with K=528 (33 k-tiles) so expert 0 (W%4==2) shifts expert 1's offset % 4 == 2!
    K_odd = 528
    E, M_m, top_k = 4, 6, 2
    kinds = [code, "fq4", code, "fq6"]
    s_row_e = (0.04 + 0.08 * torch.rand((E, N), generator=g, dtype=torch.float32)).to(device)
    x_m = torch.randn((M_m, K_odd), generator=g, dtype=torch.bfloat16).to(device)
    sign_m = torch.randint(-(1 << 31), (1 << 31) - 1, ((K_odd + 31) // 32,), generator=g, dtype=torch.int32).to(device)
    a_m, sc_m, st_m, _ = ops.rot_a8_quant(x_m, sign_m, rot_in=16, a8_block_size=16)
    topk_ids = torch.randint(0, E, (M_m, top_k), generator=g, dtype=torch.int32)
    s_tok_ids, exp_ids, ntp = _build_aligned_moe_blocks(topk_ids, E, 16, device)

    parts, offsets, cids = [], [], []
    per_exp = {}
    off = 0
    for e, kname in enumerate(kinds):
        sp = CODE_SPECS[kname]
        st = torch.randint(-(1 << 31), (1 << 31) - 1, (K_odd // 16, N // 16, sp.W), generator=g, dtype=torch.int32).to(device)
        per_exp[e] = st
        parts.append(st.reshape(-1))
        offsets.append(off)
        off += st.numel()
        cids.append(sp.code_id)
    assert (offsets[1] % 4) == 2, "Test invariant: expert 1 must be 8B-aligned (not 16B)"

    streams_flat = torch.cat(parts, dim=0)
    t_off = torch.tensor(offsets, device=device, dtype=torch.int64)
    t_cid = torch.tensor(cids, device=device, dtype=torch.int32)
    out_m = torch.empty((M_m * top_k, N), device=device, dtype=torch.float32)
    for kname in set(kinds):
        sp = CODE_SPECS[kname]
        u = float(torch.tensor([sp.default_unit_hex], dtype=torch.int32).view(torch.float32).item())
        ops.moe_packed_gemm_mixed_into(
            out_m, a_m, sc_m, st_m, streams_flat, t_off, t_cid, s_row_e,
            s_tok_ids, exp_ids, ntp, None, M_m, top_k, top_k, 16, sp.code_id, u, 16,
        )
    ref_m = torch.empty_like(out_m)
    for m in range(M_m):
        for k_i in range(top_k):
            e = int(topk_ids[m, k_i].item())
            sp = CODE_SPECS[kinds[e]]
            u = float(torch.tensor([sp.default_unit_hex], dtype=torch.int32).view(torch.float32).item())
            ref_m[m * top_k + k_i] = ops.packed_matmul(
                a_m[m : m + 1], sc_m[m : m + 1], st_m[m : m + 1],
                per_exp[e], s_row_e[e], sp.code_id, u, 16, torch.float32, regime="gemv",
            )[0]
    torch.testing.assert_close(out_m, ref_m, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_p1_splitk_num_kb_eq_1_and_skinny_n_determinism():
    """Verify deterministic Split-K when num_kb==1 (a8_block=0) and on skinny N=576, K=7168."""
    device = torch.device("cuda")
    g = torch.Generator(device="cpu").manual_seed(1400)

    # 1. a8_block_size = 0 (num_kb = 1 -> kt-level Split-K in GEMV, MMA, and MoE Path B)
    N, K = 576, 2048
    streams, s_row, unit, spec = _make_random_packed(N, K, "fq5", device, seed=1401)
    w_rot = ops.dequant_packed_weight(streams, s_row, spec.code_id, unit)
    sign_in = torch.randint(-(1 << 31), (1 << 31) - 1, (K // 32,), generator=g, dtype=torch.int32).to(device)
    for M in (1, 4, 16, 65):
        x = torch.randn((M, K), generator=g, dtype=torch.bfloat16).to(device)
        a_i8, scale, s_tok, _ = ops.rot_a8_quant(x, sign_in, rot_in=128, a8_block_size=0)
        assert scale.shape == (M, 1)
        y_auto = ops.packed_matmul(a_i8, scale, s_tok, streams, s_row, spec.code_id, unit, 0, torch.float32, regime="auto")
        y_auto2 = ops.packed_matmul(a_i8, scale, s_tok, streams, s_row, spec.code_id, unit, 0, torch.float32, regime="auto")
        assert torch.equal(y_auto, y_auto2), "Split-K must be bit-deterministic across runs"
        a_deq = a_i8.to(torch.float32) * scale
        y_ref = torch.matmul(a_deq, w_rot.t())
        torch.testing.assert_close(y_auto, y_ref, rtol=1e-4, atol=1e-3)

    # MoE Path B (num_kb == 1)
    E, M_e, top_k = 4, 3, 2
    st_e = streams.unsqueeze(0).expand(E, -1, -1, -1).contiguous()
    sr_e = s_row.unsqueeze(0).expand(E, -1).contiguous()
    x_e = torch.randn((M_e, K), generator=g, dtype=torch.bfloat16).to(device)
    a_e, sc_e, tok_e, _ = ops.rot_a8_quant(x_e, sign_in, rot_in=128, a8_block_size=0)
    topk_ids = torch.randint(0, E, (M_e, top_k), generator=g, dtype=torch.int32)
    s_tok_ids, exp_ids, ntp = _build_aligned_moe_blocks(topk_ids, E, 16, device)
    out_e = ops.moe_packed_gemm(
        a_e, sc_e, tok_e, st_e, sr_e, s_tok_ids, exp_ids, ntp, None,
        M_e, top_k, top_k, 16, spec.code_id, unit, 0, torch.float32,
    )
    a_e_deq = a_e.to(torch.float32) * sc_e
    y_e_ref = torch.matmul(a_e_deq, w_rot.t())
    for m in range(M_e):
        for k_i in range(top_k):
            torch.testing.assert_close(out_e[m * top_k + k_i], y_e_ref[m], rtol=1e-4, atol=1e-3)

    # 2. Skinny MLA N=576, K=7168 across M=1, 16, 32, 64, 129
    N2, K2 = 576, 7168
    st2, sr2, u2, sp2 = _make_random_packed(N2, K2, "fq3", device, seed=1402)
    w_rot2 = ops.dequant_packed_weight(st2, sr2, sp2.code_id, u2)
    sign2 = torch.randint(-(1 << 31), (1 << 31) - 1, (K2 // 32,), generator=g, dtype=torch.int32).to(device)
    for M in (1, 16, 32, 64, 129):
        x2 = torch.randn((M, K2), generator=g, dtype=torch.bfloat16).to(device)
        a2, sc2, tok2, _ = ops.rot_a8_quant(x2, sign2, rot_in=128, a8_block_size=128)
        y2 = ops.packed_matmul(a2, sc2, tok2, st2, sr2, sp2.code_id, u2, 128, torch.float32, regime="auto")
        a2_deq = (a2.to(torch.float32).view(M, K2 // 128, 128) * sc2.unsqueeze(-1)).view(M, K2)
        y2_ref = torch.matmul(a2_deq, w_rot2.t())
        torch.testing.assert_close(y2, y2_ref, rtol=1e-4, atol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("N,K,a8_blk", [(256, 512, 128), (173, 512, 128), (173, 96, 32)])
@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_p1_plain8_mma_and_a16_all_m_and_odd_n(N: int, K: int, a8_blk: int, out_dtype: torch.dtype):
    """Verify plain8 A8 MMA (M>=5, K%64==0), GEMV fallback, and A16 chunked GEMM including odd N."""
    device = torch.device("cuda")
    g = torch.Generator(device="cpu").manual_seed(1500 + N + K)
    q_u8 = torch.randint(0, 256, (N, K), generator=g, dtype=torch.uint8).to(device)
    s_row = (0.02 + 0.08 * torch.rand((N,), generator=g, dtype=torch.float32)).to(device)
    w_f32 = (q_u8.to(torch.float32) - 128.0) * s_row[:, None]
    sign_in = torch.randint(-(1 << 31), (1 << 31) - 1, ((K + 31) // 32,), generator=g, dtype=torch.int32).to(device)
    rot_in = 128 if (K % 128) == 0 else 32
    tol = 1e-4 if out_dtype == torch.float32 else 3e-2

    for M in (1, 4, 5, 8, 17, 65, 130):
        x = torch.randn((M, K), generator=g, dtype=out_dtype).to(device)
        a_i8, scale, _, _ = ops.rot_a8_quant(x, sign_in, rot_in=rot_in, a8_block_size=a8_blk)
        y_a8 = ops.plain8_a8_matmul(a_i8, scale, q_u8, s_row, a8_blk, out_dtype)
        a_deq = (a_i8.to(torch.float32).view(M, K // a8_blk, a8_blk) * scale.unsqueeze(-1)).view(M, K)
        y_a8_ref = torch.matmul(a_deq, w_f32.t()).to(out_dtype)
        torch.testing.assert_close(y_a8, y_a8_ref, rtol=tol, atol=tol)

        y_a16 = ops.plain8_a16_matmul(x, q_u8, s_row, out_dtype)
        if M <= 8 or out_dtype == torch.float32:
            y_a16_ref = torch.matmul(x.to(torch.float32), w_f32.t()).to(out_dtype)
        else:
            y_a16_ref = torch.matmul(x, w_f32.to(out_dtype).t())
        torch.testing.assert_close(y_a16, y_a16_ref, rtol=tol, atol=tol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "K,M",
    [
        (1152, 1),
        (1152, 9),
        (1152, 64),
        (5120, 1),
        (5120, 8),
        (5120, 64),
        (7168, 1),
        (7168, 32),
        (7168, 128),
        (16384, 1),
        (16384, 4),
    ],
)
def test_p1_hadamard_fused_and_wide_k_neumaier_stok(K: int, M: int):
    """Verify both fused S_tok (K<=8192) and multi-warp + compute_s_tok (K=16384) match FP64 S_tok."""
    device = torch.device("cuda")
    g = torch.Generator(device="cpu").manual_seed(1600 + K + M)
    x = torch.randn((M, K), generator=g, dtype=torch.bfloat16).to(device)
    sign_in = torch.randint(-(1 << 31), (1 << 31) - 1, (K // 32,), generator=g, dtype=torch.int32).to(device)
    a_i8, scale, s_tok, block_sum = ops.rot_a8_quant(x, sign_in, rot_in=128, a8_block_size=128)
    s_tok_fp64 = (scale.to(torch.float64) * block_sum.to(torch.float64)).sum(dim=1).to(torch.float32)
    torch.testing.assert_close(s_tok, s_tok_fp64, rtol=1e-6, atol=1e-5)

    y_rot = torch.randn((M, K), generator=g, dtype=torch.float32).to(device)
    y_nosign = ops.inv_rot_out(y_rot, None, rot_out=128, out_dtype=torch.float32)
    y_back = ops.inv_rot_out(y_nosign, None, rot_out=128, out_dtype=torch.float32)
    torch.testing.assert_close(y_back, y_rot, rtol=1e-5, atol=1e-5)
    assert a_i8.shape == (M, K)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "codes",
    [
        ("fq3", "fq3p5", "fq4"),         # BAND_CORE4 (4 CTAs/SM)
        ("fq2p5", "fq3", "fq3p5"),       # BAND_MID8 (3 CTAs/SM)
        ("fq3p5", "fq4", "fq4p5"),       # BAND_MID8 (3 CTAs/SM)
        ("fq0p5", "fq1p5", "fq2p5"),     # BAND_LOW8 (3 CTAs/SM)
        ("fq4", "fq5", "fq6"),           # BAND_HIGH5 (3 CTAs/SM)
        ("fq0p5", "fq3", "fq6"),         # Cross-band fallback
    ],
)
@pytest.mark.parametrize("shape_cfg", [(1, 512, 2048, 16), (3, 2048, 256, 16), (12, 256, 512, 64)])
def test_moe_mixed_fused_bit_exact_and_cuda_graph(codes: tuple[str, ...], shape_cfg: tuple[int, int, int, int]):
    """Verify fused single-launch M2 mixed-code MoE matches per-code mixed_into bit-for-bit across all bands + plain8."""
    device = torch.device("cuda")
    M, N, K, block_size = shape_cfg
    E, top_k = 12, 4
    g = torch.Generator(device="cpu").manual_seed(2100 + M + N + K + len(codes) + CODE_SPECS[codes[0]].code_id)

    # Mix all listed packed codes + 1 plain8 expert (cid = -1) to confirm plain8 experts are untouched.
    expert_kinds = [codes[e % len(codes)] for e in range(E - 1)] + ["plain8"]
    s_row = (0.03 + 0.08 * torch.rand((E, N), generator=g, dtype=torch.float32)).to(device)
    x = torch.randn((M, K), generator=g, dtype=torch.bfloat16).to(device)
    sign_in = torch.randint(-(1 << 31), (1 << 31) - 1, (K // 32,), generator=g, dtype=torch.int32).to(device)
    a_i8, scale, s_tok, _ = ops.rot_a8_quant(x, sign_in, rot_in=128, a8_block_size=128)

    # Guarantee every code + plain8 is hit in topk_ids.
    topk_ids = torch.randint(0, E, (M, top_k), generator=g, dtype=torch.int32)
    topk_ids[0, : min(top_k, len(codes))] = torch.arange(min(top_k, len(codes)), dtype=torch.int32)
    if top_k > len(codes):
        topk_ids[0, len(codes)] = E - 1
    topk_weights = torch.softmax(torch.randn((M, top_k), generator=g), dim=-1).to(device)
    sorted_token_ids, expert_ids, ntp = _build_aligned_moe_blocks(topk_ids, E, block_size, device)

    stream_parts: list[torch.Tensor] = []
    q_parts: list[torch.Tensor] = []
    stream_offsets: list[int] = []
    q_offsets: list[int] = []
    code_ids: list[int] = []
    s_off = 0
    q_off = 0
    for kind in expert_kinds:
        if kind == "plain8":
            q = torch.randint(0, 256, (N, K), generator=g, dtype=torch.uint8).to(device)
            q_parts.append(q.reshape(-1))
            q_offsets.append(q_off)
            q_off += q.numel()
            stream_offsets.append(0)
            code_ids.append(-1)
        else:
            spec = CODE_SPECS[kind]
            st = torch.randint(
                -(1 << 31), (1 << 31) - 1, (K // 16, N // 16, spec.W), generator=g, dtype=torch.int32
            ).to(device)
            stream_parts.append(st.reshape(-1))
            stream_offsets.append(s_off)
            s_off += st.numel()
            q_offsets.append(0)
            code_ids.append(spec.code_id)

    streams_flat = torch.cat(stream_parts, dim=0)
    q_flat = torch.cat(q_parts, dim=0)
    t_s_off = torch.tensor(stream_offsets, device=device, dtype=torch.int64)
    t_q_off = torch.tensor(q_offsets, device=device, dtype=torch.int64)
    t_cids = torch.tensor(code_ids, device=device, dtype=torch.int32)

    code_mask = 0
    code_units = [1.0] * 15
    for cname in codes:
        sp = CODE_SPECS[cname]
        code_mask |= 1 << sp.code_id
        code_units[sp.code_id] = float(
            torch.tensor([sp.default_unit_hex], dtype=torch.int32).view(torch.float32).item()
        )

    out_ref = torch.zeros((M * top_k, N), device=device, dtype=torch.float32)
    for cname in codes:
        sp = CODE_SPECS[cname]
        ops.moe_packed_gemm_mixed_into(
            out_ref, a_i8, scale, s_tok, streams_flat, t_s_off, t_cids, s_row,
            sorted_token_ids, expert_ids, ntp, topk_weights.view(-1),
            M, top_k, top_k, block_size, sp.code_id, code_units[sp.code_id], 128,
        )
    ops.moe_plain8_gemm_into(
        out_ref, a_i8, scale, q_flat, t_q_off, t_cids, s_row,
        sorted_token_ids, expert_ids, ntp, topk_weights.view(-1),
        M, top_k, top_k, block_size, 128,
    )

    out_fused = torch.zeros_like(out_ref)
    ops.moe_packed_gemm_mixed_fused_into(
        out_fused, a_i8, scale, s_tok, streams_flat, t_s_off, t_cids, s_row,
        sorted_token_ids, expert_ids, ntp, topk_weights.view(-1),
        M, top_k, top_k, block_size, code_mask, code_units, 128,
    )
    ops.moe_plain8_gemm_into(
        out_fused, a_i8, scale, q_flat, t_q_off, t_cids, s_row,
        sorted_token_ids, expert_ids, ntp, topk_weights.view(-1),
        M, top_k, top_k, block_size, 128,
    )
    assert torch.equal(out_fused, out_ref), f"Fused M2 output differed from per-code mixed_into for {codes}"

    # Verify CUDA Graph capture & replay on fused single-launch op.
    g_out = torch.zeros_like(out_ref)
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        ops.moe_packed_gemm_mixed_fused_into(
            g_out, a_i8, scale, s_tok, streams_flat, t_s_off, t_cids, s_row,
            sorted_token_ids, expert_ids, ntp, topk_weights.view(-1),
            M, top_k, top_k, block_size, code_mask, code_units, 128,
        )
        ops.moe_plain8_gemm_into(
            g_out, a_i8, scale, q_flat, t_q_off, t_cids, s_row,
            sorted_token_ids, expert_ids, ntp, topk_weights.view(-1),
            M, top_k, top_k, block_size, 128,
        )
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(g_out, out_ref)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("in_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("w_dtype", [torch.float32, torch.bfloat16])
def test_moe_inv_rot_out_combine_parity_and_ep(
    in_dtype: torch.dtype, out_dtype: torch.dtype, w_dtype: torch.dtype
):
    """Verify fused w2 inv_rot_out(128) + topk_weights + combine matches unfused ref for FP32/BF16, EP, top_k=1 & CUDA Graph."""
    device = torch.device("cuda")
    E, M, top_k, D = 10, 17, 6, 5120  # num_blocks = 40 (non-power-of-2)
    g = torch.Generator(device="cpu").manual_seed(3100 + D)

    y_rot = torch.randn((M * top_k, D), generator=g, dtype=torch.float32).to(device=device, dtype=in_dtype)
    out_signs = torch.randint(-(1 << 31), (1 << 31) - 1, (E, D // 32), generator=g, dtype=torch.int32).to(device)
    exp = torch.randint(0, E, (M, top_k), generator=g, dtype=torch.int32)
    # Inject EP non-local & out-of-range slots across all 2-stage prefetch positions + NaN garbage in y_rot.
    exp[0, :] = -1            # all slots non-local
    exp[3, 2] = -1            # middle slot non-local
    exp[7, 0] = -1            # first slot non-local
    exp[9, top_k - 1] = -1    # last slot non-local
    exp[11, 1:] = -1          # single valid slot at k=0
    exp[12, :-1] = -1         # single valid slot at k=top_k-1
    exp[13, 0] = E            # out-of-range e >= E
    exp_flat = exp.reshape(-1).to(device)
    invalid = (exp_flat < 0) | (exp_flat >= E)
    y_rot[invalid] = float("nan")

    topk_w = torch.softmax(torch.randn((M, top_k), generator=g, dtype=torch.float32), dim=-1).to(device=device, dtype=w_dtype)

    out_fused = ops.moe_inv_rot_out_combine(
        y_rot, out_signs, exp_flat, topk_w.reshape(-1), M, top_k, 128, out_dtype
    )

    # Reference in FP32 accumulation
    y_unrot = ops.moe_inv_rot_out(y_rot, out_signs, exp_flat, 128, torch.float32)
    valid = (~invalid).unsqueeze(-1)
    y_clean = torch.where(valid, y_unrot, torch.zeros_like(y_unrot))
    ref = (y_clean.view(M, top_k, D) * topk_w.to(torch.float32).unsqueeze(-1)).sum(dim=1).to(out_dtype)

    tol = 1e-4 if out_dtype == torch.float32 else 2e-2
    torch.testing.assert_close(out_fused, ref, rtol=tol, atol=tol)
    assert torch.all(out_fused[0] == 0), "All-non-local token must be exact zero"
    assert torch.isfinite(out_fused).all(), "NaN in non-local y_rot must never leak"

    # Also verify top_k == 1 edge case (valid, e=-1, and e>=E)
    M1 = 4
    y_rot1 = torch.randn((M1, D), generator=g, dtype=torch.float32).to(device=device, dtype=in_dtype)
    exp1 = torch.tensor([0, -1, 2, E], device=device, dtype=torch.int32)
    invalid1 = (exp1 < 0) | (exp1 >= E)
    y_rot1[invalid1] = float("nan")
    w1 = torch.rand((M1,), generator=g, dtype=torch.float32).to(device=device, dtype=w_dtype)
    out1 = ops.moe_inv_rot_out_combine(y_rot1, out_signs, exp1, w1, M1, 1, 128, out_dtype)
    y_unrot1 = ops.moe_inv_rot_out(y_rot1, out_signs, exp1, 128, torch.float32)
    ref1 = (torch.where((~invalid1).unsqueeze(-1), y_unrot1, torch.zeros_like(y_unrot1)) * w1.to(torch.float32).unsqueeze(-1)).to(out_dtype)
    torch.testing.assert_close(out1, ref1, rtol=tol, atol=tol)
    assert torch.all(out1[1] == 0) and torch.all(out1[3] == 0)
    assert torch.isfinite(out1).all()

    # CUDA Graph replay
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        g_out = ops.moe_inv_rot_out_combine(
            y_rot, out_signs, exp_flat, topk_w.reshape(-1), M, top_k, 128, out_dtype
        )
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(g_out, out_fused)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("in_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("I,M", [(1152, 9), (5120, 2)])
@pytest.mark.parametrize("w2_shared", [False, True])
@pytest.mark.parametrize("clamp_limit", [0.0, 7.0])
def test_moe_inv_rot_silu_rot_a8_parity_and_ep(
    in_dtype: torch.dtype, I: int, M: int, w2_shared: bool, clamp_limit: float
):
    """Verify fused w13 inv_rot(128) + SiLU(+clamp) + w2 rot_a8(128) + S_tok for FP32/BF16, non-pow2 I=1152/5120 & EP."""
    device = torch.device("cuda")
    E, top_k = 8, 6
    R = M * top_k  # 54 (>16) for I=1152 (9 blocks); 12 (<=16) for I=5120 (40 blocks -> 10 warps)
    g = torch.Generator(device="cpu").manual_seed(3200 + I + int(w2_shared) * 10 + int(clamp_limit))

    w13_rot = (2.5 * torch.randn((R, 2 * I), generator=g, dtype=torch.float32)).to(device=device, dtype=in_dtype)
    w13_signs = torch.randint(-(1 << 31), (1 << 31) - 1, (E, (2 * I) // 32), generator=g, dtype=torch.int32).to(device)
    if w2_shared:
        w2_signs = torch.randint(-(1 << 31), (1 << 31) - 1, (I // 32,), generator=g, dtype=torch.int32).to(device)
    else:
        w2_signs = torch.randint(-(1 << 31), (1 << 31) - 1, (E, I // 32), generator=g, dtype=torch.int32).to(device)

    exp = torch.randint(0, E, (R,), generator=g, dtype=torch.int32)
    exp[0] = -1
    exp[1] = E
    exp[2] = 0  # guaranteed valid row for extreme negative/positive gate test (|g| > 88 post-FWHT)
    exp[min(11, R - 1)] = -1
    exp = exp.to(device)
    invalid = (exp < 0) | (exp >= E)
    w13_rot[2, :I] -= 20.0
    w13_rot[invalid] = float("nan")

    a_f, sc_f, st_f, bs_f = ops.moe_inv_rot_silu_rot_a8(
        w13_rot, w13_signs, w2_signs, exp, w2_shared, 128, 128, 128, clamp_limit
    )

    # Exact FP32 unfused reference
    w13_unrot = ops.moe_inv_rot_out(w13_rot, w13_signs, exp, 128, torch.float32)
    gate = w13_unrot[:, :I]
    up = w13_unrot[:, I:]
    if clamp_limit > 0.0:
        gate = torch.clamp(gate, max=clamp_limit)
        up = torch.clamp(up, min=-clamp_limit, max=clamp_limit)
    act = torch.nn.functional.silu(gate) * up
    if w2_shared:
        a_r, sc_r, st_r, bs_r = ops.rot_a8_quant(act, w2_signs, 128, 128)
        a_r[invalid] = 0
        sc_r[invalid] = 0.0
        st_r[invalid] = 0.0
        bs_r[invalid] = 0
    else:
        a_r, sc_r, st_r, bs_r = ops.moe_rot_a8_quant(act, w2_signs, exp, 128, 128)

    assert torch.isfinite(sc_f).all() and torch.isfinite(st_f).all()
    torch.testing.assert_close(sc_f, sc_r, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(st_f, st_r, rtol=1e-4, atol=1e-4)
    # INT8 values match within <=1 LSB on half-way rounding boundaries (<=0.1% elements).
    diff = (a_f.to(torch.int32) - a_r.to(torch.int32)).abs()
    assert int(diff.max().item()) <= 1
    assert float((diff > 0).float().mean().item()) < 1e-3
    assert torch.all(a_f[invalid] == 0) and torch.all(sc_f[invalid] == 0) and torch.all(st_f[invalid] == 0)

    # Verify S_tok matches FP64 exact sum of scale * block_sum
    st_fp64 = (sc_f.to(torch.float64) * bs_f.to(torch.float64)).sum(dim=1).to(torch.float32)
    torch.testing.assert_close(st_f, st_fp64, rtol=1e-6, atol=1e-5)

    # CUDA Graph replay
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        ga, gsc, gst, gbs = ops.moe_inv_rot_silu_rot_a8(
            w13_rot, w13_signs, w2_signs, exp, w2_shared, 128, 128, 128, clamp_limit
        )
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(ga, a_f) and torch.equal(gsc, sc_f) and torch.equal(gst, st_f) and torch.equal(gbs, bs_f)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "codes",
    [
        ("fq2", "fq3", "fq3p5"),         # BAND_CORE4
        ("fq2", "fq2p5", "fq3", "fq3p5"),  # BAND_MID8
        ("fq4", "fq5", "fq5p5", "fq6"),  # BAND_HIGH5 (includes FQ5P5 special occupancy bound)
    ],
)
@pytest.mark.parametrize("N,K,a8_blk", [(304, 512, 128), (1152, 2048, 128), (256, 512, 64)])
def test_moe_mma16x128_uniform_and_mixed_parity(codes: tuple[str, ...], N: int, K: int, a8_blk: int):
    """Verify block_size=16 (mma16x128) matches block_size=4 GEMV reference for uniform, mixed, and CUDA Graph."""
    device = torch.device("cuda")
    E, M, top_k = 10, 24, 4
    g = torch.Generator(device="cpu").manual_seed(3300 + N + K + len(codes) + CODE_SPECS[codes[0]].code_id)

    expert_kinds = [codes[e % len(codes)] for e in range(E)]
    s_row = (0.03 + 0.07 * torch.rand((E, N), generator=g, dtype=torch.float32)).to(device)
    x = torch.randn((M, K), generator=g, dtype=torch.bfloat16).to(device)
    sign_in = torch.randint(-(1 << 31), (1 << 31) - 1, (K // 32,), generator=g, dtype=torch.int32).to(device)
    a_i8, scale, s_tok, _ = ops.rot_a8_quant(x, sign_in, rot_in=128, a8_block_size=a8_blk)

    topk_ids = torch.randint(0, E, (M, top_k), generator=g, dtype=torch.int32)
    topk_weights = torch.softmax(torch.randn((M, top_k), generator=g), dim=-1).to(device)
    sids_16, eids_16, ntp_16 = _build_aligned_moe_blocks(topk_ids, E, 16, device)
    sids_4, eids_4, ntp_4 = _build_aligned_moe_blocks(topk_ids, E, 4, device)

    stream_parts, stream_offsets, code_ids = [], [], []
    off = 0
    for kind in expert_kinds:
        sp = CODE_SPECS[kind]
        st = torch.randint(
            -(1 << 31), (1 << 31) - 1, (K // 16, N // 16, sp.W), generator=g, dtype=torch.int32
        ).to(device)
        stream_parts.append(st.reshape(-1))
        stream_offsets.append(off)
        off += st.numel()
        code_ids.append(sp.code_id)

    streams_flat = torch.cat(stream_parts, dim=0)
    t_off = torch.tensor(stream_offsets, device=device, dtype=torch.int64)
    t_cid = torch.tensor(code_ids, device=device, dtype=torch.int32)

    code_mask = 0
    code_units = [1.0] * 15
    for cname in codes:
        sp = CODE_SPECS[cname]
        code_mask |= 1 << sp.code_id
        code_units[sp.code_id] = float(
            torch.tensor([sp.default_unit_hex], dtype=torch.int32).view(torch.float32).item()
        )

    out_ref = torch.empty((M * top_k, N), device=device, dtype=torch.float32)
    ops.moe_packed_gemm_mixed_fused_into(
        out_ref, a_i8, scale, s_tok, streams_flat, t_off, t_cid, s_row,
        sids_4, eids_4, ntp_4, topk_weights.view(-1),
        M, top_k, top_k, 4, code_mask, code_units, a8_blk,
    )

    out_mma16 = torch.empty_like(out_ref)
    ops.moe_packed_gemm_mixed_fused_into(
        out_mma16, a_i8, scale, s_tok, streams_flat, t_off, t_cid, s_row,
        sids_16, eids_16, ntp_16, topk_weights.view(-1),
        M, top_k, top_k, 16, code_mask, code_units, a8_blk,
    )
    torch.testing.assert_close(out_mma16, out_ref, rtol=1e-4, atol=1e-4)

    # Also test uniform moe_packed_gemm with block_size=16 and a_row_div=1 (w2 pattern)
    sp0 = CODE_SPECS[codes[0]]
    st_u = torch.randint(
        -(1 << 31), (1 << 31) - 1, (E, K // 16, N // 16, sp0.W), generator=g, dtype=torch.int32
    ).to(device)
    x_slot = torch.randn((M * top_k, K), generator=g, dtype=torch.bfloat16).to(device)
    a_s, sc_s, st_s, _ = ops.rot_a8_quant(x_slot, sign_in, rot_in=128, a8_block_size=a8_blk)
    u0 = code_units[sp0.code_id]
    out_u4 = ops.moe_packed_gemm(
        a_s, sc_s, st_s, st_u, s_row, sids_4, eids_4, ntp_4, None,
        M, top_k, 1, 4, sp0.code_id, u0, a8_blk, torch.float32,
    )
    out_u16 = ops.moe_packed_gemm(
        a_s, sc_s, st_s, st_u, s_row, sids_16, eids_16, ntp_16, None,
        M, top_k, 1, 16, sp0.code_id, u0, a8_blk, torch.float32,
    )
    torch.testing.assert_close(out_u16, out_u4, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "codes",
    [
        ("fq2p5", "fq3"),           # BAND_MID2
        ("fq2p5", "fq3", "fq3p5"),  # BAND_MID3
    ],
)
@pytest.mark.parametrize("block_size", [4, 16, 64])
@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("N", [192, 320])
def test_moe_mixed_fused_mid2_mid3_bf16_nonpow2_and_cuda_graph(
    codes: tuple[str, ...], block_size: int, out_dtype: torch.dtype, N: int
):
    """Verify BAND_MID2/BAND_MID3 fused M2 MoE across block_size={4,16,64}, BF16/FP32, N%128!=0, K=1152 (num_kb=9) & CUDA Graph."""
    device = torch.device("cuda")
    E, top_k, K = 8, 4, 1152  # num_kb = 9 (non-multiple of 2048, non-pow2)
    M = {4: 3, 16: 10, 64: 20}[block_size]
    g = torch.Generator(device="cpu").manual_seed(
        3400 + N + block_size * 17 + len(codes) * 101 + (1 if out_dtype == torch.bfloat16 else 0)
    )

    expert_kinds = [codes[e % len(codes)] for e in range(E - 1)] + ["plain8"]
    s_row = (0.03 + 0.07 * torch.rand((E, N), generator=g, dtype=torch.float32)).to(device)
    x = torch.randn((M, K), generator=g, dtype=torch.bfloat16).to(device)
    sign_in = torch.randint(-(1 << 31), (1 << 31) - 1, (K // 32,), generator=g, dtype=torch.int32).to(device)
    a_i8, scale, s_tok, _ = ops.rot_a8_quant(x, sign_in, rot_in=128, a8_block_size=128)

    topk_ids = torch.randint(0, E, (M, top_k), generator=g, dtype=torch.int32)
    # Guarantee every packed code in the band + plain8 expert is exercised.
    for i in range(min(top_k, len(codes))):
        topk_ids[0, i] = i
    topk_ids[0, top_k - 1] = E - 1
    topk_weights = torch.softmax(torch.randn((M, top_k), generator=g), dim=-1).to(device)
    sorted_token_ids, expert_ids, ntp = _build_aligned_moe_blocks(topk_ids, E, block_size, device)

    per_exp_streams: dict[int, torch.Tensor] = {}
    per_exp_q: dict[int, torch.Tensor] = {}
    stream_parts: list[torch.Tensor] = []
    q_parts: list[torch.Tensor] = []
    stream_offsets: list[int] = []
    q_offsets: list[int] = []
    code_ids: list[int] = []
    s_off = 0
    q_off = 0
    for e, kind in enumerate(expert_kinds):
        if kind == "plain8":
            q = torch.randint(0, 256, (N, K), generator=g, dtype=torch.uint8).to(device)
            per_exp_q[e] = q
            q_parts.append(q.reshape(-1))
            q_offsets.append(q_off)
            q_off += q.numel()
            stream_offsets.append(0)
            code_ids.append(-1)
        else:
            sp = CODE_SPECS[kind]
            st = torch.randint(
                -(1 << 31), (1 << 31) - 1, (K // 16, N // 16, sp.W), generator=g, dtype=torch.int32
            ).to(device)
            per_exp_streams[e] = st
            stream_parts.append(st.reshape(-1))
            stream_offsets.append(s_off)
            s_off += st.numel()
            q_offsets.append(0)
            code_ids.append(sp.code_id)

    streams_flat = torch.cat(stream_parts, dim=0)
    q_flat = torch.cat(q_parts, dim=0)
    t_s_off = torch.tensor(stream_offsets, device=device, dtype=torch.int64)
    t_q_off = torch.tensor(q_offsets, device=device, dtype=torch.int64)
    t_cids = torch.tensor(code_ids, device=device, dtype=torch.int32)

    code_mask = 0
    code_units = [1.0] * 15
    for cname in codes:
        sp = CODE_SPECS[cname]
        code_mask |= 1 << sp.code_id
        code_units[sp.code_id] = float(
            torch.tensor([sp.default_unit_hex], dtype=torch.int32).view(torch.float32).item()
        )

    # Independent dense FP32 ground-truth reference per expert (weighted and unweighted).
    out_nw_ref_f32 = torch.empty((M * top_k, N), device=device, dtype=torch.float32)
    out_ref_f32 = torch.empty((M * top_k, N), device=device, dtype=torch.float32)
    flat_ids = topk_ids.reshape(-1)
    flat_w = topk_weights.reshape(-1)
    for e, kind in enumerate(expert_kinds):
        slots = (flat_ids == e).nonzero(as_tuple=False).reshape(-1)
        if slots.numel() == 0:
            continue
        tok_idx = (slots // top_k).to(device)
        if kind == "plain8":
            y_e = ops.plain8_a8_matmul(
                a_i8[tok_idx], scale[tok_idx], per_exp_q[e], s_row[e], 128, torch.float32
            )
        else:
            sp = CODE_SPECS[kind]
            y_e = ops.packed_matmul(
                a_i8[tok_idx], scale[tok_idx], s_tok[tok_idx],
                per_exp_streams[e], s_row[e], sp.code_id, code_units[sp.code_id],
                128, torch.float32, regime="gemv",
            )
        slots_dev = slots.to(device)
        out_nw_ref_f32[slots_dev] = y_e
        out_ref_f32[slots_dev] = y_e * flat_w[slots_dev].unsqueeze(-1)

    tol = 1e-4 if out_dtype == torch.float32 else 2e-2

    # 1. Weighted path (topk_weights != None, a_row_div = top_k)
    out_fused = torch.zeros((M * top_k, N), device=device, dtype=out_dtype)
    ops.moe_packed_gemm_mixed_fused_into(
        out_fused, a_i8, scale, s_tok, streams_flat, t_s_off, t_cids, s_row,
        sorted_token_ids, expert_ids, ntp, topk_weights.view(-1),
        M, top_k, top_k, block_size, code_mask, code_units, 128,
    )
    ops.moe_plain8_gemm_into(
        out_fused, a_i8, scale, q_flat, t_q_off, t_cids, s_row,
        sorted_token_ids, expert_ids, ntp, topk_weights.view(-1),
        M, top_k, top_k, block_size, 128,
    )
    torch.testing.assert_close(out_fused, out_ref_f32.to(out_dtype), rtol=tol, atol=tol)

    # 2. Unweighted path (topk_weights = None, w13/w2 BF16 rot_out=128 intermediate pattern)
    out_nw_fused = torch.zeros((M * top_k, N), device=device, dtype=out_dtype)
    ops.moe_packed_gemm_mixed_fused_into(
        out_nw_fused, a_i8, scale, s_tok, streams_flat, t_s_off, t_cids, s_row,
        sorted_token_ids, expert_ids, ntp, None,
        M, top_k, top_k, block_size, code_mask, code_units, 128,
    )
    ops.moe_plain8_gemm_into(
        out_nw_fused, a_i8, scale, q_flat, t_q_off, t_cids, s_row,
        sorted_token_ids, expert_ids, ntp, None,
        M, top_k, top_k, block_size, 128,
    )
    torch.testing.assert_close(out_nw_fused, out_nw_ref_f32.to(out_dtype), rtol=tol, atol=tol)

    # 3. CUDA Graph capture & replay on fused op + plain8
    g_out = torch.zeros_like(out_fused)
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        ops.moe_packed_gemm_mixed_fused_into(
            g_out, a_i8, scale, s_tok, streams_flat, t_s_off, t_cids, s_row,
            sorted_token_ids, expert_ids, ntp, topk_weights.view(-1),
            M, top_k, top_k, block_size, code_mask, code_units, 128,
        )
        ops.moe_plain8_gemm_into(
            g_out, a_i8, scale, q_flat, t_q_off, t_cids, s_row,
            sorted_token_ids, expert_ids, ntp, topk_weights.view(-1),
            M, top_k, top_k, block_size, 128,
        )
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(g_out, out_fused)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("K,N", [(2048, 304), (1152, 320)])
def test_moe_hybrid16_dag_multilayer_cuda_graph_parity(K: int, N: int):
    """Verify concurrent sparse16 (valid_cnt<=2) || mma16 (valid_cnt>=3) DAG across W13 (split4) and W2 (mma16x128) + 40-layer CUDAGraph."""
    device = torch.device("cuda")
    E, top_k = 12, 6
    # Deterministic Zipf-like routing covering valid_cnt = 1, 2, 3, 4, and 6 in the same batch!
    counts_plan = [6, 4, 3, 2, 2, 1, 1, 1, 1, 1, 1, 1]  # sum = 24 slots -> M = 4
    M = sum(counts_plan) // top_k
    flat_ids_list: list[int] = []
    for e_idx, cnt in enumerate(counts_plan):
        flat_ids_list.extend([e_idx] * cnt)
    topk_ids = torch.tensor(flat_ids_list, dtype=torch.int32).view(M, top_k)

    g = torch.Generator(device="cpu").manual_seed(3500 + K + N)
    codes = ("fq2p5", "fq3")
    expert_kinds = [codes[e % 2] for e in range(E)]
    s_row = (0.03 + 0.07 * torch.rand((E, N), generator=g, dtype=torch.float32)).to(device)
    x = torch.randn((M, K), generator=g, dtype=torch.bfloat16).to(device)
    sign_in = torch.randint(-(1 << 31), (1 << 31) - 1, (K // 32,), generator=g, dtype=torch.int32).to(device)
    a_i8, scale, s_tok, _ = ops.rot_a8_quant(x, sign_in, rot_in=128, a8_block_size=128)
    topk_weights = torch.softmax(torch.randn((M, top_k), generator=g), dim=-1).to(device)
    sids_16, eids_16, ntp_16 = _build_aligned_moe_blocks(topk_ids, E, 16, device)
    sids_4, eids_4, ntp_4 = _build_aligned_moe_blocks(topk_ids, E, 4, device)

    parts, offs, cids = [], [], []
    off = 0
    for kind in expert_kinds:
        sp = CODE_SPECS[kind]
        st = torch.randint(-(1 << 31), (1 << 31) - 1, (K // 16, N // 16, sp.W), generator=g, dtype=torch.int32).to(device)
        parts.append(st.reshape(-1))
        offs.append(off)
        off += st.numel()
        cids.append(sp.code_id)
    streams_flat = torch.cat(parts, dim=0)
    t_off = torch.tensor(offs, device=device, dtype=torch.int64)
    t_cid = torch.tensor(cids, device=device, dtype=torch.int32)
    mask = (1 << CODE_SPECS["fq2p5"].code_id) | (1 << CODE_SPECS["fq3"].code_id)
    units = [1.0] * 15
    for cname in codes:
        sp = CODE_SPECS[cname]
        units[sp.code_id] = float(torch.tensor([sp.default_unit_hex], dtype=torch.int32).view(torch.float32).item())

    out_ref = torch.zeros((M * top_k, N), device=device, dtype=torch.float32)
    ops.moe_packed_gemm_mixed_fused_into(
        out_ref, a_i8, scale, s_tok, streams_flat, t_off, t_cid, s_row,
        sids_4, eids_4, ntp_4, topk_weights.view(-1), M, top_k, top_k, 4, mask, units, 128,
    )
    out_h16 = torch.zeros_like(out_ref)
    ops.moe_packed_gemm_mixed_fused_into(
        out_h16, a_i8, scale, s_tok, streams_flat, t_off, t_cid, s_row,
        sids_16, eids_16, ntp_16, topk_weights.view(-1), M, top_k, top_k, 16, mask, units, 128,
    )
    torch.testing.assert_close(out_h16, out_ref, rtol=1e-4, atol=1e-4)

    # Multi-layer (40 consecutive calls) CUDA Graph capture & replay with shared aux stream/events.
    g_out = torch.zeros_like(out_ref)
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        for _ in range(40):
            ops.moe_packed_gemm_mixed_fused_into(
                g_out, a_i8, scale, s_tok, streams_flat, t_off, t_cid, s_row,
                sids_16, eids_16, ntp_16, topk_weights.view(-1), M, top_k, top_k, 16, mask, units, 128,
            )
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(g_out, out_h16)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("use_emap", [False, True])
@pytest.mark.parametrize("M", [1, 2, 6, 12, 24])
def test_moe_prep_rot_align_16_and_pigeonhole_parity(M: int, use_emap: bool):
    """Verify single-launch moe_prep_rot_align_16 + Pigeonhole floor(slots/3) compacted W13/W2 + 40L CG."""
    device = torch.device("cuda")
    n_hot = 4 if use_emap else 0
    E_loc = 12
    global_e = n_hot + E_loc
    top_k = 6
    D, I_loc = 2048, 256  # D=2048 -> K>=2048 (split4), I_loc=256 -> K<2048 (mma16x128)
    g = torch.Generator(device="cpu").manual_seed(4100 + M * 17 + (100 if use_emap else 0))

    # Realistic distinct-per-token Zipf routing
    ranks = torch.arange(1, global_e + 1, dtype=torch.float64)
    probs = ranks.pow(-0.85)
    probs = probs / probs.sum()
    topk_ids_cpu = torch.multinomial(probs.expand(M, global_e), num_samples=top_k, replacement=False, generator=g).to(torch.int32)
    topk_ids = topk_ids_cpu.to(device)
    topk_weights = torch.softmax(torch.randn((M, top_k), generator=g), dim=-1).to(device)
    emap = (
        torch.cat([torch.full((n_hot,), -1, dtype=torch.int32), torch.arange(E_loc, dtype=torch.int32)]).to(device)
        if use_emap
        else None
    )

    x = torch.randn((M, D), generator=g, dtype=torch.bfloat16).to(device)
    w13_sign = torch.randint(-(1 << 31), (1 << 31) - 1, (D // 32,), generator=g, dtype=torch.int32).to(device)
    w13_out_signs = torch.randint(-(1 << 31), (1 << 31) - 1, (E_loc, (2 * I_loc) // 32), generator=g, dtype=torch.int32).to(device)
    w2_sign = torch.randint(-(1 << 31), (1 << 31) - 1, (E_loc, I_loc // 32), generator=g, dtype=torch.int32).to(device)
    w2_out_signs = torch.randint(-(1 << 31), (1 << 31) - 1, (E_loc, D // 32), generator=g, dtype=torch.int32).to(device)

    codes = ("fq2p5", "fq3")
    mask = (1 << CODE_SPECS["fq2p5"].code_id) | (1 << CODE_SPECS["fq3"].code_id)
    units = [1.0] * 15
    for cname in codes:
        sp = CODE_SPECS[cname]
        units[sp.code_id] = float(torch.tensor([sp.default_unit_hex], dtype=torch.int32).view(torch.float32).item())

    def make_weights(K: int, N: int):
        parts, offs, cids = [], [], []
        off = 0
        for e in range(E_loc):
            sp = CODE_SPECS[codes[e % 2]]
            st = torch.randint(-(1 << 31), (1 << 31) - 1, (K // 16, N // 16, sp.W), generator=g, dtype=torch.int32).to(device)
            parts.append(st.reshape(-1))
            offs.append(off)
            off += st.numel()
            cids.append(sp.code_id)
        s_row = (0.03 + 0.05 * torch.rand((E_loc, N), generator=g, dtype=torch.float32)).to(device)
        return (
            torch.cat(parts, dim=0),
            torch.tensor(offs, device=device, dtype=torch.int64),
            torch.tensor(cids, device=device, dtype=torch.int32),
            s_row,
        )

    w13_st, w13_off, w13_cid, w13_sr = make_weights(D, 2 * I_loc)
    w2_st, w2_off, w2_cid, w2_sr = make_weights(I_loc, D)

    # Reference path: rot_a8_quant + Python _build_aligned_moe_blocks + uncompacted bs=16
    a13_ref, sc13_ref, st13_ref, _ = ops.rot_a8_quant(x, w13_sign, 128, 128)
    mapped_ids_cpu = topk_ids_cpu - n_hot if use_emap else topk_ids_cpu
    sids_ref, eids_ref, ntp_ref = _build_aligned_moe_blocks(mapped_ids_cpu, E_loc, 16, device)
    flat_e_ref = mapped_ids_cpu.reshape(-1).to(device)
    R = M * top_k
    w13_ref = torch.zeros((R, 2 * I_loc), device=device, dtype=torch.bfloat16)
    ops.moe_packed_gemm_mixed_fused_into(
        w13_ref, a13_ref, sc13_ref, st13_ref, w13_st, w13_off, w13_cid, w13_sr,
        sids_ref, eids_ref, ntp_ref, None, M, top_k, top_k, 16, mask, units, 128,
    )
    a2_ref, sc2_ref, st2_ref, _ = ops.moe_inv_rot_silu_rot_a8(
        w13_ref, w13_out_signs, w2_sign, flat_e_ref, False, 128, 128, 128, 10.0,
    )
    w2_ref = torch.zeros((R, D), device=device, dtype=torch.bfloat16)
    ops.moe_packed_gemm_mixed_fused_into(
        w2_ref, a2_ref, sc2_ref, st2_ref, w2_st, w2_off, w2_cid, w2_sr,
        sids_ref, eids_ref, ntp_ref, None, M, top_k, 1, 16, mask, units, 128,
    )
    out_ref = ops.moe_inv_rot_out_combine(
        w2_ref, w2_out_signs, flat_e_ref, topk_weights.reshape(-1), M, top_k, 128, torch.bfloat16,
    )

    # Pass 4 fast path: single-launch moe_prep_rot_align_16 + Pigeonhole compacted buckets + expert_id_offset
    def run_pass4():
        a13, sc13, st13, sids, eids, ntp, sp_bids, dn_bids, bcnt = ops.moe_prep_rot_align_16(
            x, w13_sign, topk_ids, emap, global_e, E_loc
        )
        w13_o = torch.empty((R, 2 * I_loc), device=device, dtype=torch.bfloat16)
        ops.moe_packed_gemm_mixed_fused_into(
            w13_o, a13, sc13, st13, w13_st, w13_off, w13_cid, w13_sr,
            sids, eids, ntp, None, M, top_k, top_k, 16, mask, units, 128,
            sp_bids, dn_bids, bcnt, True,
        )
        a2, sc2, st2, _ = ops.moe_inv_rot_silu_rot_a8(
            w13_o, w13_out_signs, w2_sign, topk_ids.reshape(-1), False, 128, 128, 128, 10.0,
            expert_id_offset=n_hot, return_block_sum=False,
        )
        w2_o = torch.empty((R, D), device=device, dtype=torch.bfloat16)
        ops.moe_packed_gemm_mixed_fused_into(
            w2_o, a2, sc2, st2, w2_st, w2_off, w2_cid, w2_sr,
            sids, eids, ntp, None, M, top_k, 1, 16, mask, units, 128,
            sp_bids, dn_bids, bcnt, True,
        )
        return ops.moe_inv_rot_out_combine(
            w2_o, w2_out_signs, topk_ids.reshape(-1), topk_weights.reshape(-1), M, top_k, 128,
            torch.bfloat16, expert_id_offset=n_hot,
        )

    out_p4 = run_pass4()
    torch.testing.assert_close(out_p4, out_ref, rtol=1e-2, atol=1e-2)
    assert torch.equal(out_p4, run_pass4())  # deterministic eager

    # CUDA Graph replay bit-exact check (including 0-local-block all-Hot edge case if use_emap)
    if M == 6:
        for _ in range(2):
            run_pass4()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_out = run_pass4()
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(g_out, out_p4)

        if use_emap:
            # All tokens routed to Hot experts [0..n_hot-1] -> n_blocks=0, bucket_counts=(0,0)
            hot_ids = torch.arange(n_hot, device=device, dtype=torch.int32).repeat(M, 2)[:, :top_k].contiguous()
            a13, sc13, st13, sids, eids, ntp, sp_bids, dn_bids, bcnt = ops.moe_prep_rot_align_16(
                x, w13_sign, hot_ids, emap, global_e, E_loc
            )
            assert int(ntp.item()) == 0
            assert bcnt.tolist() == [0, 0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("band_codes", [("fq2p5", "fq3"), ("fq2", "fq3", "fq3p5", "fq4"), ("fq3p5", "fq4", "fq4p5")])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
def test_moe_mma64_v4_mi_mask_and_bands_parity(band_codes: tuple[str, ...], out_dtype: torch.dtype):
    """Verify 4-warp BK=128 mma64x128 V4 mixed-band kernels, coalesced BF16 epilogue, and all 16 mi_mask patterns."""
    device = torch.device("cuda")
    E, top_k = 16, 4
    K, N = 512, 256
    M = 160  # R = 640 slots
    g = torch.Generator(device="cpu").manual_seed(4200 + len(band_codes) * 31 + (1 if out_dtype == torch.float32 else 0))

    x = torch.randn((M, K), generator=g, dtype=torch.bfloat16).to(device)
    sign_in = torch.randint(-(1 << 31), (1 << 31) - 1, (K // 32,), generator=g, dtype=torch.int32).to(device)
    a_i8, scale, s_tok, _ = ops.rot_a8_quant(x, sign_in, rot_in=128, a8_block_size=128)
    topk_weights = torch.softmax(torch.randn((M, top_k), generator=g), dim=-1).to(device)

    # Craft 16 blocks covering ALL 16 4-bit mi_mask patterns (0b0000 .. 0b1111), including non-contiguous gaps!
    R = M * top_k
    sids_list: list[int] = []
    eids_list: list[int] = []
    next_slot = 0
    for mask_pat in range(16):
        eids_list.append(mask_pat)
        blk = [R] * 64
        for mi in range(4):
            if mask_pat & (1 << mi):
                # Populate 1..5 rows inside this 16-row slice with non-contiguous offsets
                n_rows = 1 + ((mask_pat + mi) % 5)
                for r_off in range(n_rows):
                    if next_slot < R:
                        blk[mi * 16 + ((r_off * 3) % 16)] = next_slot
                        next_slot += 1
        sids_list.extend(blk)

    sids_64 = torch.tensor(sids_list, device=device, dtype=torch.int32)
    eids_64 = torch.tensor(eids_list, device=device, dtype=torch.int32)
    ntp_64 = torch.tensor([len(sids_list)], device=device, dtype=torch.int32)

    parts, offs, cids = [], [], []
    off = 0
    code_mask = 0
    units = [1.0] * 15
    for e in range(E):
        cname = band_codes[e % len(band_codes)]
        sp = CODE_SPECS[cname]
        code_mask |= 1 << sp.code_id
        units[sp.code_id] = float(torch.tensor([sp.default_unit_hex], dtype=torch.int32).view(torch.float32).item())
        st = torch.randint(-(1 << 31), (1 << 31) - 1, (K // 16, N // 16, sp.W), generator=g, dtype=torch.int32).to(device)
        parts.append(st.reshape(-1))
        offs.append(off)
        off += st.numel()
        cids.append(sp.code_id)
    streams_flat = torch.cat(parts, dim=0)
    t_off = torch.tensor(offs, device=device, dtype=torch.int64)
    t_cid = torch.tensor(cids, device=device, dtype=torch.int32)
    s_row = (0.03 + 0.05 * torch.rand((E, N), generator=g, dtype=torch.float32)).to(device)

    # Reference: per-code dense dequant + exact FP32 matmul on populated slots
    out_ref = torch.zeros((R, N), device=device, dtype=torch.float32)
    out_v4 = torch.zeros((R, N), device=device, dtype=out_dtype)
    ops.moe_packed_gemm_mixed_fused_into(
        out_v4, a_i8, scale, s_tok, streams_flat, t_off, t_cid, s_row,
        sids_64, eids_64, ntp_64, topk_weights.reshape(-1),
        M, top_k, top_k, 64, code_mask, units, 128,
    )

    # Build reference using single-code block_size=16 equivalent per active slot
    for b_idx, e in enumerate(eids_list):
        slots_b = [s for s in sids_list[b_idx * 64 : (b_idx + 1) * 64] if s < R]
        if not slots_b:
            continue
        sp = CODE_SPECS[band_codes[e % len(band_codes)]]
        st_e = streams_flat[offs[e] : offs[e] + (K // 16) * (N // 16) * sp.W].view(K // 16, N // 16, sp.W)
        w_f32 = ops.dequant_packed_weight(st_e, s_row[e], sp.code_id, units[sp.code_id])  # [N, K]
        a_rows = torch.tensor([s // top_k for s in slots_b], device=device, dtype=torch.long)
        # Dequantize A8 rows identically to Stage 2+3 reference
        a_deq = (a_i8[a_rows].float().view(-1, K // 128, 128) * scale[a_rows].unsqueeze(-1)).view(-1, K)
        y_b = a_deq @ w_f32.T
        tw_b = topk_weights.reshape(-1)[torch.tensor(slots_b, device=device, dtype=torch.long)].unsqueeze(-1)
        out_ref[torch.tensor(slots_b, device=device, dtype=torch.long)] = y_b * tw_b

    tol = 2e-2 if out_dtype == torch.bfloat16 else 2e-3
    torch.testing.assert_close(out_v4, out_ref.to(out_dtype), rtol=tol, atol=tol)


def _fp32_dequant_a8(a_i8: torch.Tensor, scale: torch.Tensor, a8_blk: int) -> torch.Tensor:
    M_rows, K = a_i8.shape
    eff = K if a8_blk <= 0 else a8_blk
    return (a_i8.to(torch.float32).view(M_rows, K // eff, eff) * scale.unsqueeze(-1)).view(M_rows, K)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "codes,M,block_size,N,K,out_dtype,weighted",
    [
        # Full BAND_AUDIO3 {fq3, fq4, fq6}: M=1,4,16,48,260, bs={4,16,64}, bf16/fp32, weighted/unweighted
        (("fq3", "fq4", "fq6"), 1, 16, 512, 2048, torch.bfloat16, True),
        (("fq3", "fq4", "fq6"), 1, 16, 512, 2048, torch.bfloat16, False),
        (("fq3", "fq4", "fq6"), 1, 16, 512, 2048, torch.float32, True),
        (("fq3", "fq4", "fq6"), 4, 16, 1024, 2048, torch.bfloat16, True),
        (("fq3", "fq4", "fq6"), 4, 16, 1024, 2048, torch.float32, False),
        (("fq3", "fq4", "fq6"), 16, 16, 304, 512, torch.bfloat16, False),
        (("fq3", "fq4", "fq6"), 16, 16, 304, 512, torch.float32, True),
        (("fq3", "fq4", "fq6"), 48, 64, 512, 512, torch.bfloat16, True),
        (("fq3", "fq4", "fq6"), 48, 64, 512, 512, torch.bfloat16, False),
        (("fq3", "fq4", "fq6"), 48, 64, 512, 512, torch.float32, True),
        (("fq3", "fq4", "fq6"), 260, 16, 256, 512, torch.bfloat16, True),
        (("fq3", "fq4", "fq6"), 260, 16, 256, 512, torch.float32, False),
        (("fq3", "fq4", "fq6"), 4, 4, 256, 512, torch.float32, True),
        (("fq3", "fq4", "fq6"), 4, 4, 256, 512, torch.bfloat16, False),
        # 2-code subsets hitting BAND_AUDIO3
        (("fq3", "fq6"), 4, 16, 1024, 2048, torch.float32, True),
        (("fq3", "fq6"), 48, 64, 512, 512, torch.bfloat16, True),
        (("fq4", "fq6"), 4, 16, 1024, 2048, torch.float32, True),
        (("fq4", "fq6"), 48, 64, 512, 512, torch.bfloat16, True),
    ],
)
def test_moe_band_audio3_parity_and_cuda_graph(
    codes: tuple[str, ...],
    M: int,
    block_size: int,
    N: int,
    K: int,
    out_dtype: torch.dtype,
    weighted: bool,
):
    """Verify BAND_AUDIO3 ({fq3, fq4, fq6} and subsets) vs exact FP32 reference across M, block_size, dtypes, weights & CG."""

    device = torch.device("cuda")
    E, top_k = 12, 4
    R = M * top_k
    g = torch.Generator(device="cpu").manual_seed(
        5100 + M * 13 + block_size * 7 + N + len(codes) * 101 + (1 if out_dtype == torch.bfloat16 else 0) + (2 if weighted else 0)
    )

    # Mix all requested codes + 1 plain8 sentinel expert (cid = -1) to confirm plain8 slots remain untouched.
    expert_kinds = [codes[e % len(codes)] for e in range(E - 1)] + ["plain8"]
    s_row = (0.03 + 0.06 * torch.rand((E, N), generator=g, dtype=torch.float32)).to(device)
    x = torch.randn((M, K), generator=g, dtype=torch.bfloat16).to(device)
    sign_in = torch.randint(-(1 << 31), (1 << 31) - 1, (K // 32,), generator=g, dtype=torch.int32).to(device)
    a_i8, scale, s_tok, _ = ops.rot_a8_quant(x, sign_in, rot_in=128, a8_block_size=128)

    topk_ids = torch.randint(0, E, (M, top_k), generator=g, dtype=torch.int32)
    # Guarantee every packed code in the band + plain8 sentinel expert appears in routing.
    for i in range(min(top_k - 1, len(codes))):
        topk_ids[0, i] = i
    topk_ids[0, top_k - 1] = E - 1
    if M >= 4:
        # Force at least one dense (>=3 hits) expert per code so MMA16 + sparse16 both execute!
        for ci in range(len(codes)):
            topk_ids[:3, ci % (top_k - 1)] = ci

    topk_weights = torch.softmax(torch.randn((M, top_k), generator=g), dim=-1).to(device)
    tw_arg = topk_weights.reshape(-1) if weighted else None

    use_prep = (block_size == 16) and (R <= 512) and (M in (1, 4, 16))
    sparse_bids = dense_bids = bucket_counts = None
    if use_prep:
        a_i8, scale, s_tok, sids, eids, ntp, sparse_bids, dense_bids, bucket_counts = (
            ops.moe_prep_rot_align_16(x, sign_in, topk_ids.to(device), None, E, E)
        )
    else:
        sids, eids, ntp = _build_aligned_moe_blocks(topk_ids, E, block_size, device)

    parts, offs, cids = [], [], []
    per_exp_streams: dict[int, torch.Tensor] = {}
    off = 0
    for e, kind in enumerate(expert_kinds):
        if kind == "plain8":
            offs.append(0)
            cids.append(-1)
        else:
            sp = CODE_SPECS[kind]
            st = torch.randint(
                -(1 << 31), (1 << 31) - 1, (K // 16, N // 16, sp.W), generator=g, dtype=torch.int32
            ).to(device)
            per_exp_streams[e] = st
            parts.append(st.reshape(-1))
            offs.append(off)
            off += st.numel()
            cids.append(sp.code_id)

    streams_flat = torch.cat(parts, dim=0)
    t_off = torch.tensor(offs, device=device, dtype=torch.int64)
    t_cid = torch.tensor(cids, device=device, dtype=torch.int32)
    code_mask = 0
    units = [1.0] * 15
    for cname in codes:
        sp = CODE_SPECS[cname]
        code_mask |= 1 << sp.code_id
        units[sp.code_id] = float(
            torch.tensor([sp.default_unit_hex], dtype=torch.int32).view(torch.float32).item()
        )

    sentinel_val = -321.5
    out = torch.full((R, N), sentinel_val, device=device, dtype=out_dtype)
    ops.moe_packed_gemm_mixed_fused_into(
        out, a_i8, scale, s_tok, streams_flat, t_off, t_cid, s_row,
        sids, eids, ntp, tw_arg,
        M, top_k, top_k, block_size, code_mask, units, 128,
        sparse_bids=sparse_bids, dense_bids=dense_bids, bucket_counts=bucket_counts,
        unique_experts_per_token=False,
    )

    # Exact FP32 reference from dequant_packed_weight on dequantized A8 activations.
    a_deq = _fp32_dequant_a8(a_i8, scale, 128)
    flat_ids = topk_ids.reshape(-1)
    flat_w = topk_weights.reshape(-1)
    ref_f32 = torch.full((R, N), sentinel_val, device=device, dtype=torch.float32)
    plain8_slots = (flat_ids == (E - 1)).nonzero(as_tuple=False).reshape(-1).to(device)
    for e, kind in enumerate(expert_kinds):
        if kind == "plain8":
            continue
        slots = (flat_ids == e).nonzero(as_tuple=False).reshape(-1)
        if slots.numel() == 0:
            continue
        sp = CODE_SPECS[kind]
        w_f32 = ops.dequant_packed_weight(per_exp_streams[e], s_row[e], sp.code_id, units[sp.code_id])
        tok_idx = (slots // top_k).to(device)
        y_e = a_deq[tok_idx] @ w_f32.T
        slots_dev = slots.to(device)
        if weighted:
            y_e = y_e * flat_w[slots_dev].unsqueeze(-1)
        ref_f32[slots_dev] = y_e

    tol = 2e-2 if out_dtype == torch.bfloat16 else 2e-3
    torch.testing.assert_close(out, ref_f32.to(out_dtype), rtol=tol, atol=tol)
    if plain8_slots.numel() > 0:
        expected_sentinel = torch.full_like(out[plain8_slots], sentinel_val)
        assert torch.equal(out[plain8_slots], expected_sentinel), "BAND_AUDIO3 must never overwrite plain8 slots"

    # Multi-layer CUDA Graph capture & replay on representative shapes.
    if codes == ("fq3", "fq4", "fq6") and M in (1, 4, 48, 260) and out_dtype == torch.bfloat16 and weighted:
        g_out = torch.full((R, N), sentinel_val, device=device, dtype=out_dtype)
        for _ in range(2):
            ops.moe_packed_gemm_mixed_fused_into(
                g_out, a_i8, scale, s_tok, streams_flat, t_off, t_cid, s_row,
                sids, eids, ntp, tw_arg,
                M, top_k, top_k, block_size, code_mask, units, 128,
                sparse_bids=sparse_bids, dense_bids=dense_bids, bucket_counts=bucket_counts,
                unique_experts_per_token=False,
            )
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(4):
                ops.moe_packed_gemm_mixed_fused_into(
                    g_out, a_i8, scale, s_tok, streams_flat, t_off, t_cid, s_row,
                    sids, eids, ntp, tw_arg,
                    M, top_k, top_k, block_size, code_mask, units, 128,
                    sparse_bids=sparse_bids, dense_bids=dense_bids, bucket_counts=bucket_counts,
                    unique_experts_per_token=False,
                )
        for _ in range(2):
            graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(g_out, out)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize(
    "M,block_size,N,K,a8_blk,a_row_div_mode,out_dtype,weighted",
    [
        # Decode M=1 (W13 & W2, fp32/bf16/fp16, weighted/unweighted)
        (1, 16, 1024, 2048, 128, "topk", torch.float32, True),
        (1, 16, 1024, 2048, 128, "topk", torch.bfloat16, True),
        (1, 16, 1024, 2048, 128, "topk", torch.float16, False),
        (1, 16, 2048, 256, 128, "one", torch.bfloat16, False),
        (1, 16, 2048, 256, 128, "one", torch.float32, True),
        # Decode M=2 & M=4 (valid_cnt 1..4, W13 Split-K & W2 a_row_div=1)
        (2, 16, 512, 2048, 128, "topk", torch.bfloat16, True),
        (4, 16, 1024, 2048, 128, "topk", torch.bfloat16, True),
        (4, 16, 1024, 2048, 128, "topk", torch.float32, False),
        (4, 16, 2048, 512, 128, "one", torch.bfloat16, True),
        # Medium-M=16 hybrid sparse16 || MMA16 (split4 & mma16x128, all 3 dtypes, weighted & unweighted)
        (16, 16, 512, 2048, 128, "topk", torch.float32, True),
        (16, 16, 512, 2048, 128, "topk", torch.bfloat16, True),
        (16, 16, 512, 2048, 128, "topk", torch.float16, False),
        (16, 16, 512, 512, 128, "one", torch.bfloat16, True),
        (16, 16, 512, 512, 128, "one", torch.float32, False),
        # Large-M=64 block_size=64 MMA64x128 (all 3 dtypes, coalesced BF16 & weighted/unweighted)
        (64, 64, 512, 512, 128, "topk", torch.float32, True),
        (64, 64, 512, 512, 128, "topk", torch.bfloat16, True),
        (64, 64, 512, 512, 128, "topk", torch.bfloat16, False),
        (64, 64, 512, 512, 128, "topk", torch.float16, True),
        # Prefill M=260 block_size=16
        (260, 16, 256, 512, 128, "topk", torch.bfloat16, True),
        (260, 16, 256, 512, 128, "topk", torch.float32, False),
        # Non-128 a8_block_size = 64 and 0 (K) across block_size=16 & 64
        (16, 16, 256, 512, 64, "topk", torch.float32, True),
        (32, 64, 256, 512, 64, "topk", torch.bfloat16, True),
        (16, 16, 256, 512, 0, "topk", torch.float32, True),
        (32, 64, 256, 512, 0, "topk", torch.bfloat16, True),
        # block_size=4 kBlock4 GEMV
        (4, 4, 256, 512, 128, "topk", torch.float32, True),
    ],
)
def test_moe_plain8_a8_parity_and_sentinel(
    mixed: bool,
    M: int,
    block_size: int,
    N: int,
    K: int,
    a8_blk: int,
    a_row_div_mode: str,
    out_dtype: torch.dtype,
    weighted: bool,
):
    """Verify optimized moe_plain8_gemm_into A8 (GEMV + MMA16/Split4 + MMA64) vs exact FP32 ref + sentinel preservation."""

    device = torch.device("cuda")
    E, top_k = 12, 4
    R = M * top_k
    a_row_div = top_k if a_row_div_mode == "topk" else 1
    a_rows_total = M if a_row_div > 1 else R
    g = torch.Generator(device="cpu").manual_seed(
        6100 + M * 19 + block_size * 11 + N + K + a8_blk * 3 + (100 if mixed else 0)
        + (1 if out_dtype == torch.bfloat16 else (2 if out_dtype == torch.float16 else 0))
        + (4 if weighted else 0)
    )

    x = torch.randn((a_rows_total, K), generator=g, dtype=torch.bfloat16).to(device)
    sign_in = torch.randint(-(1 << 31), (1 << 31) - 1, (K // 32,), generator=g, dtype=torch.int32).to(device)
    rot_in = 128 if (K % 128) == 0 else 64
    a_i8, scale, _, _ = ops.rot_a8_quant(x, sign_in, rot_in=rot_in, a8_block_size=a8_blk)

    s_row = (0.02 + 0.05 * torch.rand((E, N), generator=g, dtype=torch.float32)).to(device)
    topk_ids = torch.randint(0, E, (M, top_k), generator=g, dtype=torch.int32)
    # Ensure both plain8 and (when mixed) packed experts are routed, including sparse (1..2) & dense (>=3) hits.
    topk_ids[0, 0] = 0
    topk_ids[0, 1] = 1
    if M >= 4:
        topk_ids[:3, 0] = 0  # dense plain8 expert
        topk_ids[:3, 1] = 1  # dense packed (when mixed) or plain8 expert
    topk_weights = torch.softmax(torch.randn((M, top_k), generator=g), dim=-1).to(device)
    tw_arg = topk_weights.reshape(-1) if weighted else None

    use_prep = (
        block_size == 16
        and a8_blk == 128
        and a_row_div > 1
        and R <= 512
        and M in (4, 16)
    )
    sparse_bids = dense_bids = bucket_counts = None
    if use_prep:
        a_i8, scale, _, sids, eids, ntp, sparse_bids, dense_bids, bucket_counts = (
            ops.moe_prep_rot_align_16(x, sign_in, topk_ids.to(device), None, E, E)
        )
    else:
        sids, eids, ntp = _build_aligned_moe_blocks(topk_ids, E, block_size, device)

    per_exp_q: dict[int, torch.Tensor] = {}
    if mixed:
        # Even experts are plain8 (-1); odd experts are packed (fq3=8 / fq4=10 / fq6=14) and MUST stay untouched!
        cids = [-1 if (e % 2 == 0) else [8, 10, 14][(e // 2) % 3] for e in range(E)]
        q_parts: list[torch.Tensor] = []
        q_offs: list[int] = []
        off = 0
        for e, cid in enumerate(cids):
            if cid == -1:
                q = torch.randint(0, 256, (N, K), generator=g, dtype=torch.uint8).to(device)
                per_exp_q[e] = q
                q_parts.append(q.reshape(-1))
                q_offs.append(off)
                off += q.numel()
            else:
                q_offs.append(0)
        q_arg = torch.cat(q_parts, dim=0)
        q_off_arg = torch.tensor(q_offs, device=device, dtype=torch.int64)
        cid_arg = torch.tensor(cids, device=device, dtype=torch.int32)
    else:
        q_3d = torch.randint(0, 256, (E, N, K), generator=g, dtype=torch.uint8).to(device)
        for e in range(E):
            per_exp_q[e] = q_3d[e]
        q_arg = q_3d
        q_off_arg = None
        cid_arg = None
        cids = [-1] * E

    sentinel_val = -777.5
    out = torch.full((R, N), sentinel_val, device=device, dtype=out_dtype)
    ops.moe_plain8_gemm_into(
        out, a_i8, scale, q_arg, q_off_arg, cid_arg, s_row,
        sids, eids, ntp, tw_arg,
        M, top_k, a_row_div, block_size, a8_blk,
        sparse_bids=sparse_bids, dense_bids=dense_bids, bucket_counts=bucket_counts,
        unique_experts_per_token=False,
    )

    # Exact FP32 reference on plain8 experts; packed expert slots MUST remain bit-exact sentinel_val!
    a_deq = _fp32_dequant_a8(a_i8, scale, a8_blk)
    flat_ids = topk_ids.reshape(-1)
    flat_w = topk_weights.reshape(-1)
    ref_f32 = torch.full((R, N), sentinel_val, device=device, dtype=torch.float32)
    packed_slots_list: list[torch.Tensor] = []
    for e in range(E):
        slots = (flat_ids == e).nonzero(as_tuple=False).reshape(-1)
        if slots.numel() == 0:
            continue
        slots_dev = slots.to(device)
        if cids[e] != -1:
            packed_slots_list.append(slots_dev)
            continue
        w_f32 = (per_exp_q[e].to(torch.float32) - 128.0) * s_row[e].unsqueeze(1)
        arows = (slots // top_k).to(device) if a_row_div > 1 else slots_dev
        y_e = a_deq[arows] @ w_f32.T
        if weighted:
            y_e = y_e * flat_w[slots_dev].unsqueeze(-1)
        ref_f32[slots_dev] = y_e

    tol = 2e-3 if out_dtype == torch.float32 else (3e-2 if out_dtype == torch.bfloat16 else 2e-2)
    torch.testing.assert_close(out, ref_f32.to(out_dtype), rtol=tol, atol=tol)
    if packed_slots_list:
        packed_slots = torch.cat(packed_slots_list, dim=0)
        assert torch.equal(
            out[packed_slots], torch.full_like(out[packed_slots], sentinel_val)
        ), "moe_plain8_gemm_into must NEVER overwrite out rows belonging to packed experts"

    # CUDA Graph capture & replay on key GEMV, MMA16, and MMA64 shapes.
    if (M, block_size, a8_blk) in {(1, 16, 128), (16, 16, 128), (64, 64, 128), (260, 16, 128)} and out_dtype == torch.bfloat16 and weighted:
        g_out = torch.full((R, N), sentinel_val, device=device, dtype=out_dtype)
        for _ in range(2):
            ops.moe_plain8_gemm_into(
                g_out, a_i8, scale, q_arg, q_off_arg, cid_arg, s_row,
                sids, eids, ntp, tw_arg,
                M, top_k, a_row_div, block_size, a8_blk,
                sparse_bids=sparse_bids, dense_bids=dense_bids, bucket_counts=bucket_counts,
                unique_experts_per_token=False,
            )
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            ops.moe_plain8_gemm_into(
                g_out, a_i8, scale, q_arg, q_off_arg, cid_arg, s_row,
                sids, eids, ntp, tw_arg,
                M, top_k, a_row_div, block_size, a8_blk,
                sparse_bids=sparse_bids, dense_bids=dense_bids, bucket_counts=bucket_counts,
                unique_experts_per_token=False,
            )
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(g_out, out)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "N,K,a8_blk,block_size,M",
    [
        (173, 512, 128, 16, 1),    # odd N, b128 GEMV
        (173, 512, 128, 16, 20),   # odd N, MMA16x128
        (173, 2048, 128, 16, 16),  # odd N, MMA16x32_split4
        (173, 512, 128, 64, 48),   # odd N, MMA64x128
        (304, 192, 64, 16, 16),    # N%128!=0, K=192 (non-mult-128), a8_blk=64
        (173, 68, 0, 16, 8),       # odd N, K=68 (non-mult-16), general fallback
        (257, 128, 128, 16, 1),    # odd N, K=128 (num_kb=1), b128 GEMV
        (257, 128, 128, 64, 32),   # odd N, K=128 (num_kb=1), MMA64 general loop
    ],
)
@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_moe_plain8_a8_unaligned_edges_and_odd_offsets(
    N: int, K: int, a8_blk: int, block_size: int, M: int, out_dtype: torch.dtype
):
    """Verify moe_plain8_gemm_into A8 handles odd N, non-mult-16 K, num_kb=1, and non-16B-aligned flat q offsets."""
    device = torch.device("cuda")
    E, top_k = 6, 3
    R = M * top_k
    g = torch.Generator(device="cpu").manual_seed(6900 + N + K + block_size + M)

    a_i8 = torch.randint(-127, 128, (M, K), generator=g, dtype=torch.int8).to(device)
    eff_a8 = K if a8_blk <= 0 else a8_blk
    num_kb = K // eff_a8
    scale = (0.01 + 0.04 * torch.rand((M, num_kb), generator=g, dtype=torch.float32)).to(device)
    s_row = (0.02 + 0.05 * torch.rand((E, N), generator=g, dtype=torch.float32)).to(device)

    topk_ids = torch.randint(0, E, (M, top_k), generator=g, dtype=torch.int32)
    topk_ids[0, 0] = 0
    topk_ids[0, 1] = 1
    if M >= 4:
        topk_ids[:3, 0] = 0  # dense plain8 expert with deliberately unaligned offset
    topk_weights = torch.softmax(torch.randn((M, top_k), generator=g), dim=-1).to(device)
    sids, eids, ntp = _build_aligned_moe_blocks(topk_ids, E, block_size, device)

    # Deliberately prepend 3 pad bytes so flat q_offsets are NOT 16B-aligned (exercises unaligned-B fallback!).
    cids = [-1, 8, -1, 10, -1, 14]
    q_parts = [torch.zeros((3,), dtype=torch.uint8, device=device)]
    q_offs: list[int] = []
    per_exp_q: dict[int, torch.Tensor] = {}
    off = 3
    for e, cid in enumerate(cids):
        if cid == -1:
            q = torch.randint(0, 256, (N, K), generator=g, dtype=torch.uint8).to(device)
            per_exp_q[e] = q
            q_parts.append(q.reshape(-1))
            q_offs.append(off)
            off += q.numel()
        else:
            q_offs.append(0)
    q_flat = torch.cat(q_parts, dim=0)
    t_qoff = torch.tensor(q_offs, device=device, dtype=torch.int64)
    t_cid = torch.tensor(cids, device=device, dtype=torch.int32)

    sentinel_val = -555.25
    out = torch.full((R, N), sentinel_val, device=device, dtype=out_dtype)
    ops.moe_plain8_gemm_into(
        out, a_i8, scale, q_flat, t_qoff, t_cid, s_row,
        sids, eids, ntp, topk_weights.reshape(-1),
        M, top_k, top_k, block_size, a8_blk,
    )

    a_deq = _fp32_dequant_a8(a_i8, scale, a8_blk)
    flat_ids = topk_ids.reshape(-1)
    flat_w = topk_weights.reshape(-1)
    ref_f32 = torch.full((R, N), sentinel_val, device=device, dtype=torch.float32)
    packed_slots_list: list[torch.Tensor] = []
    for e in range(E):
        slots = (flat_ids == e).nonzero(as_tuple=False).reshape(-1)
        if slots.numel() == 0:
            continue
        slots_dev = slots.to(device)
        if cids[e] != -1:
            packed_slots_list.append(slots_dev)
            continue
        w_f32 = (per_exp_q[e].to(torch.float32) - 128.0) * s_row[e].unsqueeze(1)
        y_e = (a_deq[(slots // top_k).to(device)] @ w_f32.T) * flat_w[slots_dev].unsqueeze(-1)
        ref_f32[slots_dev] = y_e

    tol = 2e-3 if out_dtype == torch.float32 else (4e-2 if out_dtype == torch.bfloat16 else 2e-2)
    torch.testing.assert_close(out, ref_f32.to(out_dtype), rtol=tol, atol=tol)
    if packed_slots_list:
        packed_slots = torch.cat(packed_slots_list, dim=0)
        assert torch.equal(out[packed_slots], torch.full_like(out[packed_slots], sentinel_val))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("block_size", [4, 16, 64])
def test_moe_band_audio3_adversarial_edges(block_size: int):
    """Adversarial regression for BAND_AUDIO3: fp16, a_row_div=1 K=256, 4B-aligned streams_flat, out-of-band fq5 + EP=-1 sentinel, 0-len buckets."""
    device = torch.device("cuda")
    E, M, top_k = 8, 6, 4
    R = M * top_k
    N, K = 256, 256  # K=256 (TP=2 W2), a_row_div=1
    g = torch.Generator(device="cpu").manual_seed(7100 + block_size)

    # Experts 0..5 in BAND_AUDIO3 {fq3, fq4, fq6}; expert 6 is out-of-band fq5 (cid=12); expert 7 is plain8 (-1).
    expert_kinds = ["fq3", "fq4", "fq6", "fq3", "fq4", "fq6", "fq5", "plain8"]
    s_row = (0.03 + 0.05 * torch.rand((E, N), generator=g, dtype=torch.float32)).to(device)
    x = torch.randn((R, K), generator=g, dtype=torch.bfloat16).to(device)  # a_row_div=1 -> R rows
    sign_in = torch.randint(-(1 << 31), (1 << 31) - 1, (K // 32,), generator=g, dtype=torch.int32).to(device)
    a_i8, scale, s_tok, _ = ops.rot_a8_quant(x, sign_in, rot_in=128, a8_block_size=128)

    # Route tokens across in-band codes, out-of-band fq5 (e=6), plain8 (e=7), plus EP non-local (-1 via expert_map).
    topk_ids = torch.randint(0, E, (M, top_k), generator=g, dtype=torch.int32)
    topk_ids[0] = torch.tensor([0, 1, 2, 6], dtype=torch.int32)
    topk_ids[1] = torch.tensor([2, 2, 7, 3], dtype=torch.int32)
    topk_ids[:3, 0] = 2  # dense fq6 block
    # Map global expert 5 -> -1 (EP non-local), others identity.
    emap = torch.tensor([0, 1, 2, 3, 4, -1, 6, 7], dtype=torch.int32)
    topk_ids[2, 3] = 5  # guaranteed EP non-local slot
    topk_weights = torch.softmax(torch.randn((M, top_k), generator=g), dim=-1).to(device)
    sids, eids, ntp = _build_aligned_moe_blocks(topk_ids, E, block_size, device, expert_map=emap)
    # Prepend an explicit active-range EP=-1 block to verify kernel skips expert_id < 0 without touching out.
    sids_ep = torch.cat([torch.full((block_size,), 0, device=device, dtype=torch.int32), sids])
    eids_ep = torch.cat([torch.tensor([-1], device=device, dtype=torch.int32), eids])
    ntp_ep = ntp + block_size

    parts = [torch.zeros((1,), device=device, dtype=torch.int32)]  # +4B offset -> 4B-aligned (NOT 8B)!
    offs, cids = [], []
    per_exp: dict[int, torch.Tensor] = {}
    off = 0
    for e, kind in enumerate(expert_kinds):
        if kind == "plain8":
            offs.append(0)
            cids.append(-1)
        else:
            sp = CODE_SPECS[kind]
            st = torch.randint(-(1 << 31), (1 << 31) - 1, (K // 16, N // 16, sp.W), generator=g, dtype=torch.int32).to(device)
            per_exp[e] = st
            parts.append(st.reshape(-1))
            offs.append(off)
            off += st.numel()
            cids.append(sp.code_id)
    streams_buf = torch.cat(parts, dim=0)
    streams_4b = streams_buf[1:]  # deliberately 4B-aligned, non-8B-aligned!
    assert (streams_4b.data_ptr() & 7) == 4
    t_off = torch.tensor(offs, device=device, dtype=torch.int64)
    t_cid = torch.tensor(cids, device=device, dtype=torch.int32)

    code_mask = (1 << CODE_SPECS["fq3"].code_id) | (1 << CODE_SPECS["fq4"].code_id) | (1 << CODE_SPECS["fq6"].code_id)
    units = [1.0] * 15
    for cname in ("fq3", "fq4", "fq6"):
        sp = CODE_SPECS[cname]
        units[sp.code_id] = float(torch.tensor([sp.default_unit_hex], dtype=torch.int32).view(torch.float32).item())

    sentinel = -222.5
    out = torch.full((R, N), sentinel, device=device, dtype=torch.float16)
    ops.moe_packed_gemm_mixed_fused_into(
        out, a_i8, scale, s_tok, streams_4b, t_off, t_cid, s_row,
        sids_ep, eids_ep, ntp_ep, topk_weights.reshape(-1),
        M, top_k, 1, block_size, code_mask, units, 128,
    )

    a_deq = _fp32_dequant_a8(a_i8, scale, 128)
    flat_ids = topk_ids.reshape(-1)
    flat_w = topk_weights.reshape(-1)
    ref_f32 = torch.full((R, N), sentinel, device=device, dtype=torch.float32)
    untouched: list[torch.Tensor] = []
    for e, kind in enumerate(expert_kinds):
        slots = (flat_ids == e).nonzero(as_tuple=False).reshape(-1)
        if slots.numel() == 0:
            continue
        slots_dev = slots.to(device)
        if int(emap[e].item()) < 0 or kind not in ("fq3", "fq4", "fq6"):
            untouched.append(slots_dev)
            continue
        sp = CODE_SPECS[kind]
        w_f32 = ops.dequant_packed_weight(per_exp[e], s_row[e], sp.code_id, units[sp.code_id])
        y_e = (a_deq[slots_dev] @ w_f32.T) * flat_w[slots_dev].unsqueeze(-1)
        ref_f32[slots_dev] = y_e

    torch.testing.assert_close(out, ref_f32.to(torch.float16), rtol=2e-2, atol=2e-2)
    assert untouched, "Test must cover out-of-band fq5, plain8, and EP=-1 slots"
    u_slots = torch.cat(untouched, dim=0)
    assert torch.equal(out[u_slots], torch.full_like(out[u_slots], sentinel))

    # Regression for MEDIUM-2: 0-length dense_bids and 0-length sparse_bids on block_size=16!
    if block_size == 16:
        n_active_blks = int(ntp.item()) // 16
        all_bids = torch.arange(n_active_blks, device=device, dtype=torch.int32)
        empty_bids = torch.empty((0,), device=device, dtype=torch.int32)

        # 0-len dense_bids (sparse only)
        out_sp = torch.full((R, N), sentinel, device=device, dtype=torch.float16)
        ops.moe_packed_gemm_mixed_fused_into(
            out_sp, a_i8, scale, s_tok, streams_4b, t_off, t_cid, s_row,
            sids, eids, ntp, topk_weights.reshape(-1),
            M, top_k, 1, 16, code_mask, units, 128,
            sparse_bids=all_bids, dense_bids=empty_bids,
            bucket_counts=torch.tensor([n_active_blks, 0], device=device, dtype=torch.int32),
        )
        # 0-len sparse_bids (dense only)
        out_dn = torch.full((R, N), sentinel, device=device, dtype=torch.float16)
        ops.moe_packed_gemm_mixed_fused_into(
            out_dn, a_i8, scale, s_tok, streams_4b, t_off, t_cid, s_row,
            sids, eids, ntp, topk_weights.reshape(-1),
            M, top_k, 1, 16, code_mask, units, 128,
            sparse_bids=empty_bids, dense_bids=all_bids,
            bucket_counts=torch.tensor([0, n_active_blks], device=device, dtype=torch.int32),
        )
        # Combined sparse + dense passes must equal full output!
        combined = torch.where(out_dn != sentinel, out_dn, out_sp)
        torch.testing.assert_close(combined, out, rtol=1e-3, atol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_moe_plain8_a8_adversarial_edges():
    """Adversarial regression for moe_plain8_a8: a8_blk=32, valid_cnt>4 with kSplits>1, unique_experts_per_token, 0-len buckets, EP=-1, scale check."""
    device = torch.device("cuda")
    g = torch.Generator(device="cpu").manual_seed(7200)

    # 1. a8_block_size = 32 (general fallback path) + EP expert_id=-1 sentinel preservation
    E, M, top_k, N, K = 4, 5, 2, 160, 128
    R = M * top_k
    a_i8 = torch.randint(-127, 128, (M, K), generator=g, dtype=torch.int8).to(device)
    scale = (0.01 + 0.04 * torch.rand((M, K // 32), generator=g, dtype=torch.float32)).to(device)
    q_u8 = torch.randint(0, 256, (E, N, K), generator=g, dtype=torch.uint8).to(device)
    s_row = (0.02 + 0.05 * torch.rand((E, N), generator=g, dtype=torch.float32)).to(device)
    topk_ids = torch.tensor([[0, 1], [1, 2], [2, 3], [0, 3], [1, 0]], dtype=torch.int32)
    emap = torch.tensor([0, 1, -1, 3], dtype=torch.int32)  # expert 2 is non-local EP=-1
    sids, eids, ntp = _build_aligned_moe_blocks(topk_ids, E, 16, device, expert_map=emap)
    sentinel = -444.25
    out_32 = torch.full((R, N), sentinel, device=device, dtype=torch.float32)
    ops.moe_plain8_gemm_into(
        out_32, a_i8, scale, q_u8, None, None, s_row, sids, eids, ntp, None,
        M, top_k, top_k, 16, 32,
    )
    a_deq = _fp32_dequant_a8(a_i8, scale, 32)
    ref_32 = torch.full((R, N), sentinel, device=device, dtype=torch.float32)
    ep_slots = []
    for slot, e in enumerate(topk_ids.reshape(-1).tolist()):
        if int(emap[e].item()) < 0:
            ep_slots.append(slot)
            continue
        w_f32 = (q_u8[e].to(torch.float32) - 128.0) * s_row[e].unsqueeze(1)
        ref_32[slot] = (a_deq[slot // top_k : slot // top_k + 1] @ w_f32.T)[0]
    torch.testing.assert_close(out_32, ref_32, rtol=1e-3, atol=1e-3)
    assert torch.equal(out_32[ep_slots], torch.full((len(ep_slots), N), sentinel, device=device))

    # Defensive scale shape check (LOW-2)
    with pytest.raises(RuntimeError, match="scale shape mismatch"):
        ops.moe_plain8_gemm_into(
            out_32, a_i8, scale[:, :1].contiguous(), q_u8, None, None, s_row, sids, eids, ntp, None,
            M, top_k, top_k, 16, 32,
        )

    # 2. valid_cnt > 4 (10 slots in one block!) with kSplits > 1 (K=2048, N=256, num_valid_slots <= 32 -> b128 GEMV multi-chunk v0=0,4,8!)
    E2, M2, top_k2, N2, K2 = 4, 2, 8, 256, 2048
    R2 = M2 * top_k2  # 16 <= 32 -> b128 GEMV with kSplits=4
    a2 = torch.randint(-127, 128, (M2, K2), generator=g, dtype=torch.int8).to(device)
    sc2 = (0.01 + 0.03 * torch.rand((M2, K2 // 128), generator=g, dtype=torch.float32)).to(device)
    q2 = torch.randint(0, 256, (E2, N2, K2), generator=g, dtype=torch.uint8).to(device)
    sr2 = (0.02 + 0.04 * torch.rand((E2, N2), generator=g, dtype=torch.float32)).to(device)
    # Route 10 slots to expert 0 (valid_cnt=10 > 4 -> 3 chunks v0=0,4,8!) and 6 slots to expert 1
    tk2 = torch.tensor([[0, 0, 0, 0, 0, 1, 1, 1], [0, 0, 0, 0, 0, 1, 1, 1]], dtype=torch.int32)
    sids2, eids2, ntp2 = _build_aligned_moe_blocks(tk2, E2, 16, device)
    out2 = torch.empty((R2, N2), device=device, dtype=torch.float32)
    ops.moe_plain8_gemm_into(
        out2, a2, sc2, q2, None, None, sr2, sids2, eids2, ntp2, None,
        M2, top_k2, top_k2, 16, 128,
    )
    a2_deq = _fp32_dequant_a8(a2, sc2, 128)
    ref2 = torch.empty_like(out2)
    for slot, e in enumerate(tk2.reshape(-1).tolist()):
        w_f32 = (q2[e].to(torch.float32) - 128.0) * sr2[e].unsqueeze(1)
        ref2[slot] = (a2_deq[slot // top_k2 : slot // top_k2 + 1] @ w_f32.T)[0]
    torch.testing.assert_close(out2, ref2, rtol=2e-3, atol=2e-3)

    # 3. unique_experts_per_token=True + 0-length dense_bids & 0-length sparse_bids regressions (MEDIUM-2)
    E3, N3, K3 = 8, 512, 512
    q3 = torch.randint(0, 256, (E3, N3, K3), generator=g, dtype=torch.uint8).to(device)
    sr3 = (0.02 + 0.04 * torch.rand((E3, N3), generator=g, dtype=torch.float32)).to(device)
    for M3 in (1, 2, 10):
        top_k3 = 4
        R3 = M3 * top_k3
        x3 = torch.randn((M3, K3), generator=g, dtype=torch.bfloat16).to(device)
        sign3 = torch.randint(-(1 << 31), (1 << 31) - 1, (K3 // 32,), generator=g, dtype=torch.int32).to(device)
        # Distinct experts per token so unique_experts_per_token=True is valid!
        tk3 = torch.stack([torch.randperm(E3, generator=g)[:top_k3] for _ in range(M3)]).to(torch.int32)
        if M3 >= 10:
            tk3[:4, 0] = 0  # guaranteed dense block (valid_cnt >= 4)
        a3, sc3, _, sids3, eids3, ntp3, sp3, dn3, bc3 = ops.moe_prep_rot_align_16(
            x3, sign3, tk3.to(device), None, E3, E3
        )
        out3 = torch.empty((R3, N3), device=device, dtype=torch.bfloat16)
        ops.moe_plain8_gemm_into(
            out3, a3, sc3, q3, None, None, sr3, sids3, eids3, ntp3, None,
            M3, top_k3, top_k3, 16, 128,
            sparse_bids=sp3, dense_bids=dn3, bucket_counts=bc3,
            unique_experts_per_token=True,
        )
        a3_deq = _fp32_dequant_a8(a3, sc3, 128)
        ref3 = torch.empty((R3, N3), device=device, dtype=torch.float32)
        for slot, e in enumerate(tk3.reshape(-1).tolist()):
            w_f32 = (q3[e].to(torch.float32) - 128.0) * sr3[e].unsqueeze(1)
            ref3[slot] = (a3_deq[slot // top_k3 : slot // top_k3 + 1] @ w_f32.T)[0]
        torch.testing.assert_close(out3, ref3.to(torch.bfloat16), rtol=3e-2, atol=3e-2)

        # Explicitly pass 0-length dense_bids (when M3 == 2, all blocks are sparse!) and 0-length sparse_bids (when M3 == 10)
        n_blks = int(ntp3.item()) // 16
        all_b = torch.arange(n_blks, device=device, dtype=torch.int32)
        empty_b = torch.empty((0,), device=device, dtype=torch.int32)
        if M3 == 2:
            out_z = torch.empty((R3, N3), device=device, dtype=torch.bfloat16)
            ops.moe_plain8_gemm_into(
                out_z, a3, sc3, q3, None, None, sr3, sids3, eids3, ntp3, None,
                M3, top_k3, top_k3, 16, 128,
                sparse_bids=all_b, dense_bids=empty_b,
                bucket_counts=torch.tensor([n_blks, 0], device=device, dtype=torch.int32),
                unique_experts_per_token=False,
            )
            torch.testing.assert_close(out_z, out3, rtol=1e-3, atol=1e-3)
        elif M3 == 10:
            # Separate 0-len dense_bids (sparse only) + 0-len sparse_bids (dense only)
            out_s = torch.full((R3, N3), sentinel, device=device, dtype=torch.bfloat16)
            ops.moe_plain8_gemm_into(
                out_s, a3, sc3, q3, None, None, sr3, sids3, eids3, ntp3, None,
                M3, top_k3, top_k3, 16, 128,
                sparse_bids=all_b, dense_bids=empty_b,
                bucket_counts=torch.tensor([n_blks, 0], device=device, dtype=torch.int32),
            )
            out_d = torch.full((R3, N3), sentinel, device=device, dtype=torch.bfloat16)
            ops.moe_plain8_gemm_into(
                out_d, a3, sc3, q3, None, None, sr3, sids3, eids3, ntp3, None,
                M3, top_k3, top_k3, 16, 128,
                sparse_bids=empty_b, dense_bids=all_b,
                bucket_counts=torch.tensor([0, n_blks], device=device, dtype=torch.int32),
            )
            comb = torch.where(out_d != sentinel, out_d, out_s)
            torch.testing.assert_close(comb, out3, rtol=1e-3, atol=1e-3)
