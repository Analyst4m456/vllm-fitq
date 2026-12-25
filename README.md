# vllm-fitq

Clean-room, Apache-2.0, zero-core-patch vLLM quantization plugin and `sm_80+` CUDA kernels for **FITQ 2.0** (`version = 2`, sharded `safetensors`, 15-code trellis ladder `fq0p5`–`fq6`, `plain8`, `int8row`, `packedrow`, and Block-128 dynamic `A8` activations).

## Build & Install

```bash
# Fast single-arch development build (sm_80)
VLLM_FITQ_CUDA_ARCH=80 pip install --no-build-isolation --no-deps -e .

# Multi-architecture build
VLLM_FITQ_CUDA_ARCH="80;86;89;90;120" pip install --no-build-isolation --no-deps .
```

## License & Attribution

Licensed under Apache-2.0. See `LICENSE` and `NOTICE`.
Includes or derived from FITQ by Morrowmake (`https://github.com/Morrowmake/fitq`), Apache-2.0 / CC-BY-4.0.
