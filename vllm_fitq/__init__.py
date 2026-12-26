# SPDX-License-Identifier: Apache-2.0
"""vllm-fitq: Independent FITQ 2.0 vLLM plugin and sm_80+ CUDA kernels."""
from __future__ import annotations

__version__ = "0.1.0"

_REGISTERED = False


def register() -> None:
    """vLLM general_plugins entry point registering `fitq` quantization."""
    global _REGISTERED
    if _REGISTERED:
        return
    from vllm_fitq.config import register_fitq_config

    register_fitq_config()
    _REGISTERED = True
