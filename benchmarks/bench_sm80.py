# SPDX-License-Identifier: Apache-2.0
"""Comprehensive sm_80+ microbenchmark suite for vllm-fitq P1 optimization.

Covers:
  - Practical HBM copy ceiling
  - Decode GEMV (M=1..8, cold-L2 >96 MB, 8192x8192, Stage 1-4 e2e)
  - DeepSeek MLA skinny-N / TP shapes (M=1, 16, 32, 512)
  - Prefill & batch-decode sweep (M=1..4096, 4096x4096 & 8192x8192, Stage 1-4 e2e)
  - Grouped MoE decode & prefill (DeepSeek TP=2/EP=2 realistic shapes)
  - Stage 1 Hadamard + A8 + S_tok and Stage 4 inverse Hadamard
  - LM head (int8row / packedrow)
  - Fallbacks (plain8 A8/A16, packed A16)

Usage:
  python benchmarks/bench_sm80.py --suite all
  python benchmarks/bench_sm80.py --suite decode,prefill,mla
"""
from __future__ import annotations

import argparse
import ctypes

import torch

from vllm_fitq import ops
from vllm_fitq.codes import CODE_SPECS, packedrow_word_count


def bench_cuda_graph(fn, warmup: int = 8, iters: int = 40) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(iters):
            fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    g.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters  # ms per call


def bench_eager(fn, warmup: int = 5, iters: int = 20) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def print_hw_header(device: torch.device) -> None:
    props = torch.cuda.get_device_properties(device)
    bw_theo = 0.0
    try:
        cudart = ctypes.CDLL("libcudart.so")

        def _attr(a: int) -> int:
            v = ctypes.c_int()
            cudart.cudaDeviceGetAttribute(ctypes.byref(v), a, device.index or 0)
            return v.value

        mclk, busw = _attr(36), _attr(37)
        bw_theo = 2.0 * mclk * 1e3 * (busw / 8.0) / 1e9
    except Exception:
        pass

    # Practical HBM copy ceiling (128 MB read + 128 MB write = 256 MB > 40 MB L2).
    a = torch.empty((32 * 1024 * 1024,), dtype=torch.float32, device=device)
    b = torch.empty_like(a)
    ms_cp = bench_cuda_graph(lambda: b.copy_(a), warmup=5, iters=30)
    bw_copy = (2.0 * a.numel() * 4 / (ms_cp * 1e-3)) / 1e9
    del a, b
    torch.cuda.empty_cache()

    print(
        f"Device: {props.name} (cc {props.major}.{props.minor}, SMs={props.multi_processor_count}, "
        f"theo_BW={bw_theo:.1f} GB/s, copy_BW={bw_copy:.1f} GB/s)"
    )


def _make_bank(device: torch.device, N: int, K: int, W: int, min_mb: float = 96.0):
    w_bytes = (K // 16) * (N // 16) * W * 4 + N * 4
    n_bank = max(2, int((min_mb * 1e6) // max(1, w_bytes)) + 1)
    # Cap bank size so huge weights don't OOM, while skinny N stays well above L2.
    n_bank = min(n_bank, 64)
    bank = [
        torch.randint(-(1 << 31), (1 << 31) - 1, (K // 16, N // 16, W), dtype=torch.int32, device=device)
        for _ in range(n_bank)
    ]
    return bank, w_bytes, n_bank


def run_decode(device: torch.device) -> None:
    N, K = 8192, 8192
    print(f"\n=== Decode Cold-L2 HBM Bandwidth (N={N}, K={K}, M=1, CUDA Graph) ===")
    print(f"{'code':<8} {'bpw':>5} {'w_MB':>7} {'bank':>4} {'gemv_ms':>9} {'BW_GB/s':>10} {'e2e_r1_ms':>10} {'e2e_r128_ms':>12}")
    s_row = torch.ones(N, dtype=torch.float32, device=device)
    sign_in = torch.zeros(K // 32, dtype=torch.int32, device=device)
    out_signs = torch.zeros(N // 32, dtype=torch.int32, device=device)
    x = torch.randn(1, K, dtype=torch.bfloat16, device=device)
    a_i8, scale, s_tok, _ = ops.rot_a8_quant(x, sign_in, 128, 128)

    for code in ("fq0p5", "fq1p5", "fq1p75", "fq2", "fq3", "fq4", "fq5", "fq6"):
        spec = CODE_SPECS[code]
        bank, w_bytes, n_bank = _make_bank(device, N, K, spec.W)

        def run_k():
            for st in bank:
                ops.packed_matmul(a_i8, scale, s_tok, st, s_row, spec.code_id, 0.1, 128, torch.bfloat16, regime="gemv")

        def run_e2e_r1():
            for st in bank:
                a, sc, stk, _ = ops.rot_a8_quant(x, sign_in, 128, 128)
                ops.packed_matmul(a, sc, stk, st, s_row, spec.code_id, 0.1, 128, torch.bfloat16, regime="gemv")

        def run_e2e_r128():
            for st in bank:
                a, sc, stk, _ = ops.rot_a8_quant(x, sign_in, 128, 128)
                y = ops.packed_matmul(a, sc, stk, st, s_row, spec.code_id, 0.1, 128, torch.float32, regime="gemv")
                ops.inv_rot_out(y, out_signs, 128, torch.bfloat16)

        ms_k = bench_cuda_graph(run_k, warmup=3, iters=10) / n_bank
        ms_r1 = bench_cuda_graph(run_e2e_r1, warmup=3, iters=8) / n_bank
        ms_r128 = bench_cuda_graph(run_e2e_r128, warmup=3, iters=8) / n_bank
        gbps = (w_bytes / (ms_k * 1e-3)) / 1e9
        print(f"{code:<8} {spec.bits:>5.2f} {w_bytes/1e6:>7.2f} {n_bank:>4} {ms_k:>9.4f} {gbps:>10.1f} {ms_r1:>10.4f} {ms_r128:>12.4f}")
        del bank
        torch.cuda.empty_cache()

    print(f"\n=== Decode Small-Batch M=1,2,4,8 (N={N}, K={K}, fq3 & fq4, Cold-L2) ===")
    print(f"{'code':<8} {'M':>4} {'gemv_ms':>9} {'BW_GB/s':>10}")
    for code in ("fq3", "fq4"):
        spec = CODE_SPECS[code]
        bank, w_bytes, n_bank = _make_bank(device, N, K, spec.W)
        for M in (1, 2, 4, 8):
            xm = torch.randn(M, K, dtype=torch.bfloat16, device=device)
            am, scm, stkm, _ = ops.rot_a8_quant(xm, sign_in, 128, 128)

            def run_km():
                for st in bank:
                    ops.packed_matmul(am, scm, stkm, st, s_row, spec.code_id, 0.1, 128, torch.bfloat16, regime="gemv")

            ms_k = bench_cuda_graph(run_km, warmup=3, iters=10) / n_bank
            gbps = (w_bytes / (ms_k * 1e-3)) / 1e9
            print(f"{code:<8} {M:>4} {ms_k:>9.4f} {gbps:>10.1f}")
        del bank
        torch.cuda.empty_cache()


def run_mla(device: torch.device) -> None:
    shapes = [
        ("mla_kv_a", 576, 7168),
        ("mla_q_a", 1536, 7168),
        ("mla_qkv_a", 2112, 7168),
        ("mla_q_b_tp2", 12288, 1536),
        ("o_proj_tp2", 7168, 8192),
    ]
    print("\n=== DeepSeek MLA / TP=2 Shapes (fq3 & fq4, auto regime, Cold-L2 for small M) ===")
    print(f"{'shape':<14} {'N':>6} {'K':>6} {'code':<5} {'M':>4} {'ms':>9} {'BW_GB/s':>10} {'TOPS':>8}")
    for name, N, K in shapes:
        s_row = torch.ones(N, dtype=torch.float32, device=device)
        sign_in = torch.zeros(K // 32, dtype=torch.int32, device=device)
        for code in ("fq3", "fq4"):
            spec = CODE_SPECS[code]
            bank, w_bytes, n_bank = _make_bank(device, N, K, spec.W, min_mb=96.0)
            for M in (1, 16, 32, 512):
                x = torch.randn(M, K, dtype=torch.bfloat16, device=device)
                a_i8, scale, s_tok, _ = ops.rot_a8_quant(x, sign_in, 128, 128)
                if M <= 32:
                    def run_fn():
                        for st in bank:
                            ops.packed_matmul(a_i8, scale, s_tok, st, s_row, spec.code_id, 0.1, 128, torch.bfloat16, regime="auto")
                    ms = bench_cuda_graph(run_fn, warmup=3, iters=10) / n_bank
                else:
                    st0 = bank[0]
                    ms = bench_cuda_graph(
                        lambda: ops.packed_matmul(a_i8, scale, s_tok, st0, s_row, spec.code_id, 0.1, 128, torch.bfloat16, regime="auto"),
                        warmup=4, iters=16,
                    )
                gbps = (w_bytes / (ms * 1e-3)) / 1e9
                tops = (2.0 * M * N * K / (ms * 1e-3)) / 1e12
                print(f"{name:<14} {N:>6} {K:>6} {code:<5} {M:>4} {ms:>9.4f} {gbps:>10.1f} {tops:>8.1f}")
            del bank
            torch.cuda.empty_cache()


def run_prefill(device: torch.device) -> None:
    for N, K, m_list, codes in (
        (4096, 4096, (1, 8, 9, 16, 24, 32, 64, 128, 512, 1024, 2048, 4096), ("fq2", "fq3", "fq4", "fq6")),
        (8192, 8192, (16, 32, 128, 512, 2048, 4096), ("fq3", "fq4")),
    ):
        print(f"\n=== Prefill / Batch Sweep (N={N}, K={K}, auto regime, CUDA Graph) ===")
        print(f"{'code':<6} {'M':>5} {'ms':>9} {'BW_GB/s':>10} {'TOPS':>9} {'e2e_r1_ms':>10} {'e2e_r128_ms':>12}")
        s_row = torch.ones(N, dtype=torch.float32, device=device)
        sign_in = torch.zeros(K // 32, dtype=torch.int32, device=device)
        out_signs = torch.zeros(N // 32, dtype=torch.int32, device=device)
        for code in codes:
            spec = CODE_SPECS[code]
            w_bytes = (K // 16) * (N // 16) * spec.W * 4 + N * 4
            streams = torch.randint(-(1 << 31), (1 << 31) - 1, (K // 16, N // 16, spec.W), dtype=torch.int32, device=device)
            for M in m_list:
                x = torch.randn(M, K, dtype=torch.bfloat16, device=device)
                a_i8, scale, s_tok, _ = ops.rot_a8_quant(x, sign_in, 128, 128)
                ms = bench_cuda_graph(
                    lambda: ops.packed_matmul(a_i8, scale, s_tok, streams, s_row, spec.code_id, 0.1, 128, torch.bfloat16, regime="auto"),
                    warmup=4, iters=16,
                )
                ms_r1 = bench_cuda_graph(
                    lambda: ops.packed_matmul(*ops.rot_a8_quant(x, sign_in, 128, 128)[:3], streams, s_row, spec.code_id, 0.1, 128, torch.bfloat16, regime="auto"),
                    warmup=4, iters=12,
                )
                ms_r128 = bench_cuda_graph(
                    lambda: ops.inv_rot_out(
                        ops.packed_matmul(*ops.rot_a8_quant(x, sign_in, 128, 128)[:3], streams, s_row, spec.code_id, 0.1, 128, torch.float32, regime="auto"),
                        out_signs, 128, torch.bfloat16,
                    ),
                    warmup=4, iters=12,
                )
                gbps = (w_bytes / (ms * 1e-3)) / 1e9
                tops = (2.0 * M * N * K / (ms * 1e-3)) / 1e12
                print(f"{code:<6} {M:>5} {ms:>9.4f} {gbps:>10.1f} {tops:>9.1f} {ms_r1:>10.4f} {ms_r128:>12.4f}")
            del streams
            torch.cuda.empty_cache()


def _build_aligned_blocks(topk_ids: torch.Tensor, E: int, block_size: int, device: torch.device):
    M, top_k = topk_ids.shape
    sentinel = M * top_k
    flat_ids = topk_ids.view(-1).tolist()
    sorted_ids: list[int] = []
    expert_ids: list[int] = []
    active_experts = 0
    for e in range(E):
        slots = [i for i, eid in enumerate(flat_ids) if eid == e]
        if not slots:
            continue
        active_experts += 1
        nblk = (len(slots) + block_size - 1) // block_size
        sorted_ids.extend(slots + [sentinel] * (nblk * block_size - len(slots)))
        expert_ids.extend([e] * nblk)
    ntp = torch.tensor([len(sorted_ids)], device=device, dtype=torch.int32)
    # Static trailing padding like vLLM CUDA Graph capture.
    extra = max(0, min(E, 32))
    sorted_ids.extend([sentinel] * (extra * block_size))
    expert_ids.extend([-1] * extra)
    return (
        torch.tensor(sorted_ids, device=device, dtype=torch.int32),
        torch.tensor(expert_ids, device=device, dtype=torch.int32),
        ntp,
        active_experts,
    )


def run_moe(device: torch.device) -> None:
    E, top_k = 128, 8
    hidden, inter_part = 7168, 1024  # DeepSeek-V4.1 TP=2/EP=2 slice
    print(f"\n=== Grouped MoE (E={E}, top_k={top_k}, hidden={hidden}, inter_part={inter_part}, fq3) ===")
    print(f"{'proj':<6} {'M':>5} {'blk':>4} {'act_E':>5} {'ms':>9} {'act_BW_GB/s':>12} {'eff_TOPS':>10}")
    spec = CODE_SPECS["fq3"]

    for proj, N, K, a_row_div in (("w13", 2 * inter_part, hidden, top_k), ("w2", hidden, inter_part, 1)):
        streams = torch.randint(-(1 << 31), (1 << 31) - 1, (E, K // 16, N // 16, spec.W), dtype=torch.int32, device=device)
        s_row = torch.ones((E, N), dtype=torch.float32, device=device)
        sign_in = torch.zeros(K // 32, dtype=torch.int32, device=device)
        w_one_expert = (K // 16) * (N // 16) * spec.W * 4 + N * 4

        for M, blk in ((1, 16), (4, 16), (8, 16), (32, 16), (32, 64), (256, 64), (1024, 64)):
            g = torch.Generator(device="cpu").manual_seed(42 + M)
            # Uniformly spread tokens across experts (distinct experts for M=1..8).
            if M * top_k <= E:
                perm = torch.randperm(E, generator=g)[: M * top_k].view(M, top_k).to(torch.int32)
                topk_ids = perm
            else:
                topk_ids = torch.randint(0, E, (M, top_k), generator=g, dtype=torch.int32)
            topk_w = torch.full((M * top_k,), 1.0 / top_k, dtype=torch.float32, device=device) if proj == "w2" else None
            s_tok_ids, exp_ids, ntp, act_e = _build_aligned_blocks(topk_ids, E, blk, device)

            a_rows = M if a_row_div == top_k else M * top_k
            x = torch.randn(a_rows, K, dtype=torch.bfloat16, device=device)
            a_i8, scale, s_tok, _ = ops.rot_a8_quant(x, sign_in, 128, 128)

            ms = bench_cuda_graph(
                lambda: ops.moe_packed_gemm(
                    a_i8, scale, s_tok, streams, s_row,
                    s_tok_ids, exp_ids, ntp, topk_w,
                    M, top_k, a_row_div, blk, spec.code_id, 0.1, 128, torch.bfloat16,
                ),
                warmup=4, iters=16,
            )
            act_bw = (act_e * w_one_expert / (ms * 1e-3)) / 1e9
            tops = (2.0 * M * top_k * N * K / (ms * 1e-3)) / 1e12
            print(f"{proj:<6} {M:>5} {blk:>4} {act_e:>5} {ms:>9.4f} {act_bw:>12.1f} {tops:>10.2f}")

        del streams
        torch.cuda.empty_cache()


def run_hadamard(device: torch.device) -> None:
    K = 7168
    print(f"\n=== Stage 1 (rot_a8_quant) & Stage 4 (inv_rot_out), K={K}, rot=128, BF16 ===")
    print(f"{'op':<18} {'M':>5} {'us':>9} {'eff_BW_GB/s':>12}")
    sign_in = torch.zeros(K // 32, dtype=torch.int32, device=device)
    signs_2d = torch.zeros((16, K // 32), dtype=torch.int32, device=device)
    for M in (1, 8, 32, 256, 2048, 4096):
        x = torch.randn(M, K, dtype=torch.bfloat16, device=device)
        exp_rows = torch.arange(M, device=device, dtype=torch.int32) % 16
        y_f32 = torch.randn(M, K, dtype=torch.float32, device=device)

        ms1 = bench_cuda_graph(lambda: ops.rot_a8_quant(x, sign_in, 128, 128), warmup=5, iters=30)
        # Bytes: read BF16 (2B) + write i8 (1B) + scale/bsum/stok
        b1 = M * K * 3 + M * (K // 128) * 8 + M * 4
        print(f"{'rot_a8_quant':<18} {M:>5} {ms1*1e3:>9.2f} {(b1/(ms1*1e-3))/1e9:>12.1f}")

        ms1m = bench_cuda_graph(lambda: ops.moe_rot_a8_quant(x, signs_2d, exp_rows, 128, 128), warmup=5, iters=30)
        print(f"{'moe_rot_a8_quant':<18} {M:>5} {ms1m*1e3:>9.2f} {(b1/(ms1m*1e-3))/1e9:>12.1f}")

        ms4 = bench_cuda_graph(lambda: ops.inv_rot_out(y_f32, sign_in, 128, torch.bfloat16), warmup=5, iters=30)
        b4 = M * K * 6  # read FP32 (4B) + write BF16 (2B)
        print(f"{'inv_rot_out':<18} {M:>5} {ms4*1e3:>9.2f} {(b4/(ms4*1e-3))/1e9:>12.1f}")


def run_lm_head(device: torch.device) -> None:
    R, d = 65536, 7168  # TP=2 of 131K vocab (470 MB int8row, ~235 MB fq4 packedrow)
    print(f"\n=== LM Head (R={R}, d={d}, BF16) ===")
    print(f"{'kind':<16} {'M':>4} {'ms':>9} {'BW_GB/s':>10}")
    scales = torch.ones(R, dtype=torch.float16, device=device)

    q_u8 = torch.randint(0, 256, (R, d), dtype=torch.uint8, device=device)
    w_bytes_i8 = R * d + R * 2
    for M in (1, 4, 8, 32):
        x = torch.randn(M, d, dtype=torch.bfloat16, device=device)
        ms = bench_cuda_graph(lambda: ops.int8row_matmul(x, q_u8, scales, torch.bfloat16), warmup=3, iters=10)
        print(f"{'int8row':<16} {M:>4} {ms:>9.4f} {(w_bytes_i8/(ms*1e-3))/1e9:>10.1f}")
    del q_u8
    torch.cuda.empty_cache()

    spec = CODE_SPECS["fq4"]
    rw = packedrow_word_count(d, spec)
    streams = torch.randint(-(1 << 31), (1 << 31) - 1, (R, rw), dtype=torch.int32, device=device)
    w_bytes_pr = R * rw * 4 + R * 2
    for M in (1, 4, 8, 32):
        x = torch.randn(M, d, dtype=torch.bfloat16, device=device)
        ms = bench_cuda_graph(
            lambda: ops.packedrow_matmul(x, streams, scales, d, spec.code_id, 0.1, torch.bfloat16),
            warmup=3, iters=10,
        )
        print(f"{'packedrow_fq4':<16} {M:>4} {ms:>9.4f} {(w_bytes_pr/(ms*1e-3))/1e9:>10.1f}")
    del streams
    torch.cuda.empty_cache()


def run_plain8_a16(device: torch.device) -> None:
    N, K = 4096, 4096
    print(f"\n=== Fallbacks: plain8 (A8/A16) & packed_a16 (fq4), N={N}, K={K}, BF16 ===")
    print(f"{'op':<18} {'M':>5} {'ms':>9} {'BW_GB/s':>10} {'TOPS':>8}")
    s_row = torch.ones(N, dtype=torch.float32, device=device)
    sign_in = torch.zeros(K // 32, dtype=torch.int32, device=device)

    # Cold-L2 banks for M=1
    q_bank = [torch.randint(0, 256, (N, K), dtype=torch.uint8, device=device) for _ in range(7)]
    w_bytes_p8 = N * K + N * 4
    for M in (1, 8, 32, 512, 2048):
        x = torch.randn(M, K, dtype=torch.bfloat16, device=device)
        a_i8, scale, _, _ = ops.rot_a8_quant(x, sign_in, 128, 128)
        if M <= 8:
            ms_a8 = bench_cuda_graph(
                lambda: [ops.plain8_a8_matmul(a_i8, scale, q, s_row, 128, torch.bfloat16) for q in q_bank],
                warmup=3, iters=8,
            ) / len(q_bank)
            ms_a16 = bench_cuda_graph(
                lambda: [ops.plain8_a16_matmul(x, q, s_row, torch.bfloat16) for q in q_bank],
                warmup=3, iters=8,
            ) / len(q_bank)
        else:
            q0 = q_bank[0]
            ms_a8 = bench_cuda_graph(
                lambda: ops.plain8_a8_matmul(a_i8, scale, q0, s_row, 128, torch.bfloat16),
                warmup=3, iters=12,
            )
            ms_a16 = bench_cuda_graph(
                lambda: ops.plain8_a16_matmul(x, q0, s_row, torch.bfloat16),
                warmup=3, iters=12,
            )
        print(f"{'plain8_a8':<18} {M:>5} {ms_a8:>9.4f} {(w_bytes_p8/(ms_a8*1e-3))/1e9:>10.1f} {(2.0*M*N*K/(ms_a8*1e-3))/1e12:>8.2f}")
        print(f"{'plain8_a16':<18} {M:>5} {ms_a16:>9.4f} {(w_bytes_p8/(ms_a16*1e-3))/1e9:>10.1f} {(2.0*M*N*K/(ms_a16*1e-3))/1e12:>8.2f}")
    del q_bank
    torch.cuda.empty_cache()

    spec = CODE_SPECS["fq4"]
    st_bank, w_bytes_pk, n_bank = _make_bank(device, N, K, spec.W, min_mb=96.0)
    for M in (1, 8, 32, 512):
        x = torch.randn(M, K, dtype=torch.bfloat16, device=device)
        if M <= 8:
            ms_pk = bench_cuda_graph(
                lambda: [ops.packed_a16_matmul(x, st, s_row, spec.code_id, 0.1, torch.bfloat16) for st in st_bank],
                warmup=3, iters=6,
            ) / n_bank
        else:
            st0 = st_bank[0]
            ms_pk = bench_cuda_graph(
                lambda: ops.packed_a16_matmul(x, st0, s_row, spec.code_id, 0.1, torch.bfloat16),
                warmup=3, iters=10,
            )
        print(f"{'packed_a16_fq4':<18} {M:>5} {ms_pk:>9.4f} {(w_bytes_pk/(ms_pk*1e-3))/1e9:>10.1f} {(2.0*M*N*K/(ms_pk*1e-3))/1e12:>8.2f}")
    del st_bank
    torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--suite",
        default="all",
        help="Comma-separated suites: all,decode,mla,prefill,moe,hadamard,lm_head,plain8",
    )
    args = parser.parse_args()
    suites = {s.strip() for s in args.suite.split(",") if s.strip()}
    if "all" in suites:
        suites = {"decode", "mla", "prefill", "moe", "hadamard", "lm_head", "plain8"}

    device = torch.device("cuda")
    print_hw_header(device)

    if "decode" in suites:
        run_decode(device)
    if "mla" in suites:
        run_mla(device)
    if "prefill" in suites:
        run_prefill(device)
    if "moe" in suites:
        run_moe(device)
    if "hadamard" in suites:
        run_hadamard(device)
    if "lm_head" in suites:
        run_lm_head(device)
    if "plain8" in suites:
        run_plain8_a16(device)


if __name__ == "__main__":
    main()
