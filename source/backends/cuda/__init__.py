"""
The kernels written in CUDA C++.

The extension is compiled with torch.utils.cpp_extension the first time a kernel is called, and the
build is cached. After editing a file in csrc/, the next call rebuilds it.

The build needs nvcc from a CUDA toolkit with the same major version as torch, which is 12. On ada,
`module load u22/cuda/12.6` provides it. Each GPU architecture has its own build directory, so a
build for the 2080 Ti (sm_75) is never loaded on the 1080 Ti (sm_61).
"""

import torch

from source.backends.base import KernelBackend
from source.backends.cuda.extension import extension


def sparse_decode(indices: torch.Tensor, values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return extension().sparse_decode(indices, values, weights)


def sparse_dot(inputs: torch.Tensor, weights: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Compute selected dot products; indices must be valid row numbers in weights.

    Inputs and weights are contiguous float32 matrices; indices are contiguous int32 or int64.
    Bias, activation functions and autograd belong to the surrounding SAE operations.
    """
    return extension().sparse_dot(inputs, weights, indices)


BACKEND = KernelBackend("cuda", sparse_decode=sparse_decode, sparse_dot=sparse_dot)
