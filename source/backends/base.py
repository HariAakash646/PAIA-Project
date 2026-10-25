"""
The three kernels that every backend provides.

The kernels work on a batch of tokens. For each token, top-k selection has chosen a few latents, and
`indices` holds their row numbers. `weights` is a matrix with one row per latent and d_in columns.
All inputs are contiguous float32 tensors, except `indices`, which is int64. The CUDA kernels also
accept int32 indices. Every kernel returns a new float32 tensor.

A backend that does not have a kernel yet leaves that field as None.
"""

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class KernelBackend:
    name: str

    # sparse_decode(indices, values, weights) returns a (tokens, d_in) tensor. Row t is the sum of the
    # selected weight rows of token t, each multiplied by its value.
    # output[t] = sum over j of values[t, j] * weights[indices[t, j]]
    sparse_decode: Callable | None = None

    # sparse_dot(inputs, weights, indices) returns a (tokens, k) tensor. Entry (t, j) is the dot
    # product of input row t with the j-th selected weight row of token t.
    # output[t, j] = inputs[t] . weights[indices[t, j]]
    sparse_dot: Callable | None = None

    # scatter_add(indices, values, inputs, rows) returns a (rows, d_in) tensor. It adds each input row,
    # multiplied by its value, into every weight row that the token selected.
    # output[indices[t, j]] += values[t, j] * inputs[t]
    scatter_add: Callable | None = None
