"""
The Triton kernels of Gao et al. (2024) as a kernel backend, which is baseline B2.

OpenAI released these kernels with "Scaling and evaluating sparse autoencoders". Their training
script computes the encoder product densely, selects the top k with torch.topk, and runs the
decoder and both weight gradients with the kernels. The sparse step of this repository has the same
structure, so plugging the kernels into it compares the kernels alone.

vendor/openai/kernels.py is kernels.py from github.com/openai/sparse_autoencoder at commit
4965b941e9eb590b00b253a2c406db1e1b193942, unchanged. The kernels index with int64 and compute in
float32. Each program loads all d_in values of a row at once, padded to the next power of two.
"""

import torch

from baseline.vendor.openai.kernels import (
    triton_dense_dense_sparseout_matmul,
    triton_sparse_dense_matmul,
    triton_sparse_transpose_dense_matmul,
)
from source.backends.base import KernelBackend


def sparse_decode(indices: torch.Tensor, values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return triton_sparse_dense_matmul(indices, values, weights)


def sparse_dot(inputs: torch.Tensor, weights: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    # The kernel computes (inputs @ weights.T) at the selected columns. weights is (d_sae, d_in) and
    # contiguous, so its transpose (d_in, d_sae) is contiguous along d_in, as the kernel requires.
    return triton_dense_dense_sparseout_matmul(inputs, weights.T, indices)


def scatter_add(indices: torch.Tensor, values: torch.Tensor, inputs: torch.Tensor, rows: int) -> torch.Tensor:
    # The kernel sorts the (tokens * k) selections by latent. Each program then takes 128 sorted
    # selections and adds each run of equal latents into the output with one atomic row addition.
    return triton_sparse_transpose_dense_matmul(indices, values, inputs, N=rows)


BACKEND = KernelBackend("openai", sparse_decode, sparse_dot, scatter_add)
