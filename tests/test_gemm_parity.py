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
