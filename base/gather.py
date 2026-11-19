"""
The three kernels written with plain PyTorch operations, as the "torch" kernel backend.

These versions gather the selected weight rows into a (tokens, k, d_in) tensor first. That tensor
grows with tokens times k times d_in, so this backend is the gather baseline of the benchmarks and
is not meant for training.
"""

import torch

from fsae.kernels.base import KernelBackend


def sparse_decode(indices: torch.Tensor, values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return torch.bmm(values.unsqueeze(1), weights[indices]).squeeze(1)


def sparse_dot(inputs: torch.Tensor, weights: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    return torch.bmm(weights[indices], inputs.unsqueeze(-1)).squeeze(-1)


def scatter_add(indices: torch.Tensor, values: torch.Tensor, inputs: torch.Tensor, rows: int) -> torch.Tensor:
    updates = (values.unsqueeze(-1) * inputs.unsqueeze(1)).flatten(0, 1)
    output = torch.zeros(rows, inputs.shape[1], device=inputs.device)
    return output.index_add_(0, indices.flatten(), updates)


BACKEND = KernelBackend("torch", sparse_decode, sparse_dot, scatter_add)
