# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

from setuptools import find_packages, setup

ROOT = Path(__file__).resolve().parent

DEFAULT_CUDA_ARCHES: tuple[str, ...] = ("80", "86", "89", "90", "120")


def _parse_cuda_arch_flags(arch_env: str) -> list[str]:
    """Parse `VLLM_FITQ_CUDA_ARCH` into nvcc `-gencode` flags.

    Defaults to portable multi-arch `80;86;89;90;120`. Set `VLLM_FITQ_CUDA_ARCH=80`
    for fast single-architecture builds.
    """
    cleaned = arch_env.strip()
    if cleaned:
        arches = [a.strip() for a in cleaned.replace(",", ";").split(";") if a.strip()]
    else:
        arches = list(DEFAULT_CUDA_ARCHES)

    gencode_flags: list[str] = []
    for arch in arches:
        num = arch.replace("sm_", "").replace("compute_", "").replace(".", "")
        if num.endswith("+PTX"):
            base = num[:-4]
            gencode_flags.append(f"-gencode=arch=compute_{base},code=compute_{base}")
        else:
            gencode_flags.append(f"-gencode=arch=compute_{num},code=sm_{num}")
    return gencode_flags


def _resolve_cuda_home() -> str | None:
    env_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if env_home and (Path(env_home) / "bin" / "nvcc").is_file():
        return env_home

    # Prefer matching pip-installed nvidia-cuda-nvcc inside the active venv if present.
    for sp in sys.path:
        p = Path(sp)
        for cand in (
            p / "nvidia" / "cu13",
            p / "nvidia" / "cuda_nvcc",
        ):
            if (cand / "bin" / "nvcc").is_file():
                return str(cand)

    nvcc_bin = shutil.which("nvcc")
    if nvcc_bin:
        return str(Path(nvcc_bin).resolve().parent.parent)

    for cand in (Path("/usr/local/cuda"), Path("/usr/local/cuda-13.0"), Path("/usr/local/cuda-12.8")):
        if (cand / "bin" / "nvcc").is_file():
            return str(cand)
    return None


def _get_extensions():
    if os.environ.get("VLLM_FITQ_SKIP_CUDA_BUILD", "0") == "1":
        return []

    cuda_home = _resolve_cuda_home()
    if cuda_home:
        os.environ.setdefault("CUDA_HOME", cuda_home)

    import torch
    from torch.utils.cpp_extension import CUDAExtension

    gencode_flags = _parse_cuda_arch_flags(os.environ.get("VLLM_FITQ_CUDA_ARCH", ""))

    nvcc_flags = [
        "-O3",
        "-std=c++20",
        "-U__CUDA_NO_HALF_OPERATORS__",
        "-U__CUDA_NO_HALF_CONVERSIONS__",
        "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
        "-U__CUDA_NO_HALF2_OPERATORS__",
        "--expt-relaxed-constexpr",
        "--expt-extended-lambda",
        "-lineinfo",
        *gencode_flags,
    ]

    # Add pip nvidia cuda headers if present (for venvs using nvidia-cuda-runtime/cccl wheels).
    extra_include_dirs = [str(ROOT / "vllm_fitq" / "csrc")]
    extra_library_dirs: list[str] = []
    for sp in sys.path:
        nv = Path(sp) / "nvidia"
        if nv.is_dir():
            for inc in nv.glob("*/include"):
                if inc.is_dir():
                    extra_include_dirs.append(str(inc))
            for lib in nv.glob("*/lib"):
                if lib.is_dir():
                    extra_library_dirs.append(str(lib))
    for sys_lib in (Path("/usr/local/cuda/lib64"), Path("/usr/local/cuda-13.0/lib64")):
        if sys_lib.is_dir():
            extra_library_dirs.append(str(sys_lib))

    sources = [
        "vllm_fitq/csrc/bindings.cpp",
        "vllm_fitq/csrc/fitq2_hadamard.cu",
        "vllm_fitq/csrc/fitq2_gemv.cu",
        "vllm_fitq/csrc/fitq2_gemm_mma.cu",
        "vllm_fitq/csrc/fitq2_moe.cu",
    ]

    return [
        CUDAExtension(
            name="vllm_fitq._C",
            sources=sources,
            include_dirs=extra_include_dirs,
            library_dirs=extra_library_dirs,
            extra_compile_args={
                "cxx": ["-O3", "-std=c++20"],
                "nvcc": nvcc_flags,
            },
        )
    ]


class _FitqBuildExt:
    @staticmethod
    def get_cmdclass():
        if os.environ.get("VLLM_FITQ_SKIP_CUDA_BUILD", "0") == "1":
            return {}
        from torch.utils.cpp_extension import BuildExtension

        return {"build_ext": BuildExtension.with_options(use_ninja=True)}


if __name__ == "__main__":
    setup(
        packages=find_packages(include=["vllm_fitq*"]),
        package_data={"vllm_fitq": ["csrc/*.cuh", "csrc/*.h"]},
        ext_modules=_get_extensions(),
        cmdclass=_FitqBuildExt.get_cmdclass(),
    )
