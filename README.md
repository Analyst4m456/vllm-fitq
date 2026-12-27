# vllm-fitq

Independent, Apache-2.0, zero-core-patch **vLLM** quantization plugin and `sm_80+` CUDA kernels implementing the **FITQ 2.0** specification ([`FORMAT.md`](https://github.com/Morrowmake/fitq/blob/main/FORMAT.md)).

## Features

- **Zero vLLM core patches:** Registers via the standard `vllm.general_plugins` entry point (`fitq = "vllm_fitq:register"`) on stock vLLM `0.36.0+` using native `AutoWeightsLoader` and standard sharded `safetensors`.
- **Full FITQ 2.0 format coverage (`version = 2`, `tile_order = "input_major"`):**
  - All 15 frozen trellis codes (`fq0p5`–`fq6`) with lookup-table-free 32-bit integer decoding and unconditional FP32 `s_row` row scales.
  - All storage kinds: `packed`, `plain8`, `int8row`, `packedrow`, `exact`, and `signs`.
  - Block-128 dynamic `INT8` (`A8`) activations with Kronecker FWHT-128 Hadamard input/output rotations, plus strict unrotated `A16` fallback (`rot_in == 1`).
  - Normative `fitq_manifest.json` verification (`meta.signature`, layout-invariant `weights_sha256`, `meta.source_files` SHA-256, refusal of `partial`/`trim`/unknown `required_features`/legacy v1 codes/retired kinds).
- **Dense, MLA, MoE (M1 + M2), and MTP/Speculative Decoding:**
  - Zero-SMEM direct-LDG decode GEMV, `cp.async` + XOR-swizzled `INT8` Tensor Core MMA (`mma.sync.aligned.m16n8k32`), zero-spill grouped MoE kernels, and L2-chunked dequant + cuBLAS fallback.
  - Both uniform-code (M1) and mixed-code (M2, up to 3 routed-expert codes per layer + `plain8` experts) MoE layers via single-launch CTA-uniform fused multi-code decode kernels (`BAND_CORE4` / `BAND_MID8` at 4 CTAs/SM, `BAND_LOW8` / `BAND_HIGH5` at 3 CTAs/SM, plus cross-band fallback), native Tensor Parallelism / Expert Parallelism, CUDA Graph capture/replay, and multi-token prediction (MTP) sibling draft sharing.
  - Fast startup: per-shard `signs` preloading (1 `safe_open` per shard) and vectorized MoE unit folding (`40×256` experts post-load in `0.30s`).
- **Multi-architecture CUDA build:** Verified zero-warning compilation and `0 STACK`/`LOCAL` spills across `sm_80`, `sm_86`, `sm_89`, `sm_90`, and `sm_120` (IEEE-754 exact FP32, no `--use_fast_math`), with real-silicon runtime, `pytest` (`178 passed`), `compute-sanitizer` (0 errors / 0 hazards), and live `vllm 0.36.0` serving verified on both **Ampere (`sm_80`)** and **Blackwell (`sm_120`)**.

## Build & Install

Requires Python 3.10+, PyTorch with CUDA 12/13, `ninja`, and vLLM `0.36.0+`.

```bash
# Single-architecture development build (e.g. Ampere sm_80)
VLLM_FITQ_CUDA_ARCH=80 pip install --no-build-isolation --no-deps -e .

# Multi-architecture release build
VLLM_FITQ_CUDA_ARCH="80;86;89;90;120" pip install --no-build-isolation --no-deps .
```

## Quick Start

Once installed in the vLLM environment, vLLM discovers `vllm-fitq` automatically whenever a checkpoint's `config.json` specifies `"quant_method": "fitq"` (`"version": "2.0"`):

```bash
vllm serve /path/to/model-FITQ-3.5bpw --tensor-parallel-size 2
```

## Verification & Conformance Tests

```bash
# Run full test suite (set FITQ_VECTORS_V2_DIR to Morrowmake/fitq/vectors_v2 for bit-exact E2E vector checks)
FITQ_VECTORS_V2_DIR=/path/to/fitq/vectors_v2 pytest tests/ -q
```

- All 15 codes verified bit-exact (`0`-diff) against `Morrowmake/fitq` `vectors_v2/e2e_256x512`.
- Full test suite: `178 passed` on both **Ampere (`sm_80`, CMP 170HX)** and **Blackwell (`sm_120`, RTX 5060)** (`tests/test_vectors_v2.py`, `tests/test_gemm_parity.py`, `tests/test_vllm_smoke.py`, `tests/test_real_checkpoint_compat.py`, and `tests/test_manifest_normative.py` 36-case `FORMAT.md` refusal/hash suite).
- `cuobjdump --dump-resource-usage`: 968 kernels per arch (4,840 across `sm_80;86;89;90;120`), 0 `STACK`/`LOCAL` spills; 0 FP64 SASS instructions in Hadamard kernels.
- `compute-sanitizer` (`memcheck`, `initcheck`, `racecheck`, `synccheck`): 0 errors, 0 hazards on both `sm_80` and `sm_120`.

## Benchmarks (`sm_80`, 2× CMP 170HX 80 GiB, 220 W TDP)

### Kernel Microbenchmarks (`benchmarks/bench_sm80.py`, CUDA Graph, cold-L2 >96 MB)

Hardware reference on 220 W CMP 170HX (`sm_80`, GPU 0 126 SMs): cuBLAS BF16 `177.5 TFLOPS` (`4096×8192²`) / `246.2 TFLOPS` (`4096³`), read-only HBM ceiling `1,659 GB/s`.

| Workload | Shape / Code | Throughput / Latency |
|---|---|---|
| Decode GEMV (`M=1`) | `8192×8192`, `fq4` | `0.0248 ms` (**1,353.5 GB/s**) |
| Decode GEMV (`M=1`) | `8192×8192`, `fq3` | `0.0253 ms` (**997.3 GB/s**) |
| Decode GEMV (`M=1`) | `8192×8192`, `fq2` | `0.0194 ms` (**865.5 GB/s**) |
| Prefill INT8 MMA (`M=4096`) | `8192×8192`, `fq3` / `fq4` | **188.2 TOPS** / **180.3 TOPS** |
| MoE Grouped GEMV / MMA | `w13` `fq3` (`M=1` / `M=1024`) | `0.0679 ms` / **130.16 TOPS** |
| MoE Grouped GEMV | `w2` `fq3` (`M=1`) | `0.0237 ms` (**937.1 GB/s**) |
| MoE M2 Fused Mixed GEMV | `Qwen4-35B` TP=2 `{fq3,fq3p5,fq4}` `w13`/`w2` (`M=1`) | `9.53 us` / `6.66 us` (**2.70× / 2.67×** vs 3-serial) |
| Kronecker FWHT-128 Hadamard | `inv_rot_out` (`M=4096`) | `93.25 us` (**1,889.1 GB/s**, 97.5% copy BW) |
| Fallback `plain8_a8` | `M=2048` | **186.46 TOPS** |

### End-to-End Serving on Stock `vllm 0.36.0` (TP=2, CUDA Graphs Enabled)

#### Dense `Qwen/Qwen3-4B` (`3.5 bpw`, `2.28 GB` vs `7.6 GB` BF16)

| Metric | FITQ 2.0 (`vllm-fitq`) | BF16 Baseline | Delta |
|---|---:|---:|---:|
| Decode `B=1` | `225.09 tok/s` | `198.54 tok/s` | **+13.4%** |
| Decode `B=8` | `1,433.78 tok/s` | `1,338.45 tok/s` | **+7.1%** |
| Decode `B=32` | `3,764.05 tok/s` | `3,976.82 tok/s` | 94.6% |
| Prefill (`B1_L2048` / `B1_L4000`) | `15,090` / `14,952 tok/s` | `17,152` / `17,385 tok/s` | 88.0% / 86.0% |
| Quality (`fitq eval`, 93,447 tok) | KL `0.0545`, Top-1 `93.54%`, Top-5 `99.80%` | PPL `5.601` → `5.753` | +2.70% PPL |

#### Dense `Qwen/Qwen3-4B` on Consumer Blackwell (`sm_120`, 1× RTX 5060 LP 8 GiB, 123 W TDP, TP=1)

Same `Qwen3-4B` `3.5 bpw` checkpoint (`2.14 GiB` weights loaded in `1.49s`, `0.07 GiB` CUDA Graph, `23,552` KV tokens at 8K context on stock `vllm 0.36.0`):

| Metric | FITQ 2.0 (`vllm-fitq`, `sm_120`) |
|---|---:|
| Decode `B=1` (128 tok) | **`149.29 tok/s`** (`6.70 ms/step`) |
| Decode `B=8` (1,024 tok) | **`1,072.49 tok/s`** (`7.46 ms/step`) |
| Prefill (`1,776 tok`) | **`7,034.0 tok/s`** (`0.2525s`) |

#### MoE `Qwen4-35B-A3B` (`40×256` experts, TP=2, Engram disk-offloaded)

Comparing **M1 Uniform** (`--role-widths core=4,experts=3.5`, fast 128-row, no heal) and **M2 Mixed-Code + Heal** (`--bpw 3.5 --max-expert-codes 3 --fast-conversion --heal`, `40/40` mixed MoE layers across `fq2p5`/`fq3`/`fq3p5`/`fq4`/`fq4p5`, `+0 B` `s_row` healing) against the W8A16 INT8-g32 Attn-BF16 baseline:

| Metric | FITQ 2.0 M1 Uniform | FITQ 2.0 M2 Mixed + Heal | W8A16 Baseline |
|---|---:|---:|---:|
| Weights / GPU (`mtp0` / `mtp2`) | `8.93` / `9.38 GiB` | **`8.87` / `9.33 GiB` (-54.7% / -54.5%)** | `19.56` / `20.50 GiB` |
| Model Load (`mtp0` / `mtp2`) | — (pre-preload opt) | **`11.48s` / `9.36s`** (Ready `42s` warm) | — (Ready `35s`) |
| Decode `mtp0` (chat / code) | **`146.2` / `146.2 tok/s`** | `138.3` / `137.7 tok/s` | `142.2` / `141.8 tok/s` |
| Decode `mtp2` (chat / code) | **`185.8` / `245.5 tok/s`** | `167.6` / `233.6 tok/s` | `179.3` / `240.6 tok/s` |
| MTP2 Mean Acceptance Length | `1.93` | **`1.97`** (avg `48.5%`) | `1.95` |
| Prefill `mtp2` (`p4k` / `p16k`) | `9,835` / `9,243 tok/s` | **`10,090` / `9,860 tok/s`** | `11,585` / `10,788 tok/s` |
| 6,093-tok BF16 KLD (Mean / P50 / P99) | `0.0706` / `0.0107` / `0.7739` | **`0.0510` / `0.0084` / `0.6237`** (-27.7% Mean) | `0.0202` / — / — |
| 6,093-tok Top-1 Match (`bf16_ppl=1.4567`) | `91.47%` (`PPL 1.5314`) | **`92.39%` (`PPL 1.5153`)** | `95.27%` (`PPL 1.4596`) |

*Trade-off note:* M2 mixed-code (`--max-expert-codes 3` + `+0 B` `fitq heal`) with single-launch fused multi-code MoE decode cuts Mean KLD by **-27.7%** and raises Top-1 by **+0.92pp** (beating W4A16-g32 Mixed's `91.19%` Top-1 with **24.5% less VRAM**) while reaching **95–97% of M1/W8A16 decode speed** (`+13.2%`/`+20.5%` `mtp0` and `+8.1%`/`+13.0%` `mtp2` over 3-serial per-code dispatch) and outperforming M1 prefill (`10,090` / `9,860 tok/s`). Remaining ~5% decode delta vs M1 (`core=4`) reflects M2's higher-precision auto-allocated core/head layers (`fq5`–`fq6`/`plain8`).

## License & Attribution

Licensed under the Apache License, Version 2.0. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).

Includes or derived from FITQ by Morrowmake (`https://github.com/Morrowmake/fitq`), Apache-2.0 / CC-BY-4.0.
