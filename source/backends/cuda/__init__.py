"""
The kernels written in CUDA C++.

The extension is compiled with torch.utils.cpp_extension the first time a kernel is called, and the
build is cached. After editing a file in csrc/, the next call rebuilds it.

The build needs nvcc from a CUDA toolkit with the same major version as torch, which is 12. On ada,
`module load u22/cuda/12.6` provides it. Each GPU architecture has its own build directory, so a
build for the 2080 Ti (sm_75) is never loaded on the 1080 Ti (sm_61).
"""

import functools
import os
from pathlib import Path

import torch

from source.backends.base import KernelBackend
from source.paths import SCRATCH_DIR

SOURCE_DIR = Path(__file__).parent / "csrc"
SOURCES = ("bindings.cpp", "sparse_decode.cu", "sparse_dot.cu", "scatter_add.cu")


@functools.cache
def extension():
    from torch.utils.cpp_extension import load

    major, minor = torch.cuda.get_device_capability()
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", f"{major}.{minor}")
    directory = SCRATCH_DIR / "cuda_build" / f"sm_{major}{minor}"
    directory.mkdir(parents=True, exist_ok=True)
    return load(
        name="fused_sae_cuda",
        sources=[str(SOURCE_DIR / name) for name in SOURCES],
        # The -lineinfo flag lets ncu and compute-sanitizer show source lines.
        extra_cuda_cflags=["-O3", "-lineinfo"],
        build_directory=str(directory),
        verbose=False,
    )


def sparse_decode(indices: torch.Tensor, values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return extension().sparse_decode(indices, values, weights)


def sparse_dot(inputs: torch.Tensor, weights: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    return extension().sparse_dot(inputs, weights, indices)


def scatter_add(indices: torch.Tensor, values: torch.Tensor, inputs: torch.Tensor, rows: int) -> torch.Tensor:
    return extension().scatter_add(indices, values, inputs, rows)


BACKEND = KernelBackend("cuda", sparse_decode, sparse_dot, scatter_add)
