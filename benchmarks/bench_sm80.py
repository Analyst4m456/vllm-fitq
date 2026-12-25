# SPDX-License-Identifier: Apache-2.0
"""sm_80 microbenchmark: M=1 effective HBM bandwidth (GB/s) and M=512..4096 INT8 TOPS."""
from __future__ import annotations

import torch

from vllm_fitq import ops
from vllm_fitq.codes import CODE_SPECS


def bench_cuda_graph(fn, warmup: int = 10, iters: int = 50) -> float:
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


def main() -> None:
    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(device)
    print(f"Device: {props.name} (cc {props.major}.{props.minor}, SMs={props.multi_processor_count})")

    # Rotate across enough distinct weights (> 80 MB > 40 MB L2 cache) to measure true HBM2e bandwidth!
    N, K = 8192, 8192
    print(f"\n=== Decode M=1 Cold-L2 HBM Bandwidth (N={N}, K={K}, Regime A dp4a GEMV, CUDA Graph) ===")
    print(f"{'code':<8} {'bpw':>5} {'w_MB':>7} {'bank':>4} {'ms':>8} {'eff_BW_GB/s':>12}")
    for code in ("fq1p5", "fq2", "fq3", "fq4", "fq5", "fq6"):
        spec = CODE_SPECS[code]
        w_bytes = (K // 16) * (N // 16) * spec.W * 4 + N * 4
        n_bank = max(2, int((96 * 1e6) // w_bytes) + 1)
        bank_streams = [
            torch.randint(-(1 << 31), (1 << 31) - 1, (K // 16, N // 16, spec.W), dtype=torch.int32, device=device)
            for _ in range(n_bank)
        ]
        s_row = torch.ones(N, dtype=torch.float32, device=device)
        sign_in = torch.zeros(K // 32, dtype=torch.int32, device=device)
        x = torch.randn(1, K, dtype=torch.bfloat16, device=device)
        a_i8, scale, s_tok, _ = ops.rot_a8_quant(x, sign_in, 128, 128)

        def run_bank():
            for st in bank_streams:
                ops.packed_matmul(a_i8, scale, s_tok, st, s_row, spec.code_id, 0.1, 128, torch.bfloat16, regime="gemv")

        ms_total = bench_cuda_graph(run_bank, warmup=3, iters=10)
        ms_one = ms_total / n_bank
        gbps = (w_bytes / (ms_one * 1e-3)) / 1e9
        print(f"{code:<8} {spec.bits:>5.2f} {w_bytes/1e6:>7.2f} {n_bank:>4} {ms_one:>8.4f} {gbps:>12.1f}")
        del bank_streams
        torch.cuda.empty_cache()

    N, K = 4096, 4096
    print(f"\n=== Prefill / Batch Throughput (N={N}, K={K}, Regime B sm_80 INT8 MMA, CUDA Graph) ===")
    print(f"{'code':<8} {'M':>5} {'ms':>8} {'eff_TOPS':>10} {'e2e_ms':>8}")
    for code in ("fq2", "fq3", "fq4", "fq6"):
        spec = CODE_SPECS[code]
        streams = torch.randint(-(1 << 31), (1 << 31) - 1, (K // 16, N // 16, spec.W), dtype=torch.int32, device=device)
        s_row = torch.ones(N, dtype=torch.float32, device=device)
        sign_in = torch.zeros(K // 32, dtype=torch.int32, device=device)
        for M in (512, 1024, 2048, 4096):
            x = torch.randn(M, K, dtype=torch.bfloat16, device=device)
            a_i8, scale, s_tok, _ = ops.rot_a8_quant(x, sign_in, 128, 128)
            ms_mma = bench_cuda_graph(
                lambda: ops.packed_matmul(a_i8, scale, s_tok, streams, s_row, spec.code_id, 0.1, 128, torch.bfloat16, regime="mma"),
                warmup=5,
                iters=20,
            )
            ms_e2e = bench_cuda_graph(
                lambda: ops.packed_matmul(*ops.rot_a8_quant(x, sign_in, 128, 128)[:3], streams, s_row, spec.code_id, 0.1, 128, torch.bfloat16, regime="mma"),
                warmup=5,
                iters=20,
            )
            tops = (2.0 * M * N * K / (ms_mma * 1e-3)) / 1e12
            print(f"{code:<8} {M:>5} {ms_mma:>8.3f} {tops:>10.1f} {ms_e2e:>8.3f}")


if __name__ == "__main__":
    main()
