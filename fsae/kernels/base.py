"""
The kernels that a backend provides.

The kernels work on a batch of tokens. For each token, top-k selection has chosen a few latents, and
`indices` holds their row numbers. `weights` is a matrix with one row per latent and d_in columns.
All inputs are contiguous float32 tensors, except `indices`, which is int64. The CUDA kernels also
accept int32 indices. Every kernel returns new tensors.

A backend without a kernel leaves that field as None.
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

    # encode_candidates(inputs, weights, bias, scales, threshold, capacity) returns (values, indices,
    # counts). `weights` is sae_lens's W_enc, with one column per latent, and `scales` holds the
    # decoder row norms when sae_lens rescales by them, or ones. For every token it keeps the
    # pre-activations (inputs[t] . weights[:, i] + bias[i]) * scales[i] above the threshold, at most
    # `capacity` of them, in (tokens, capacity) tensors of float32 values and int32 latents. Unused
    # slots hold -inf. counts[t] is the number of pre-activations of token t above the threshold,
    # which can exceed the capacity. fsae/sae/selection.py turns these into the top-k latents.
    encode_candidates: Callable | None = None

    # sort_by_latent(indices, rows) returns (positions, starts), an order of the selections by latent.
    # positions holds the flat positions t * k + j sorted by latent, and the selections of latent r are
    # positions[starts[r]:starts[r + 1]]. A training step computes it once and passes it to both
    # backward kernels below as `order`.
    sort_by_latent: Callable | None = None

    # decode_backward(indices, values, gradient, weights, order, strategy) returns the gradients of
    # sparse_decode for values and weights, (sparse_dot(gradient, weights, indices),
    # scatter_add(indices, values, gradient, rows)), from one launch.
    decode_backward: Callable | None = None

    # encode_backward(indices, gradient, inputs, rows, order, strategy) returns the gradients of the
    # encoder weights and bias, (scatter_add(indices, gradient, inputs, rows), the sum of the gradient
    # entries of each latent), from one launch.
    encode_backward: Callable | None = None

    # How decode_backward and encode_backward add into the rows of the weight gradients. "sort" walks
    # the selections in the order of sort_by_latent with one block per latent and writes each row once.
    # "chunk" walks the same order with an equal number of selections per block in decode_backward,
    # and is the same as "sort" in encode_backward. "atomic" walks them by token and adds into the
    # rows with atomic additions. "range" groups them by ranges of neighbouring latents and sums each
    # range's rows in shared memory. Only "sort" and "chunk" take an order.
    strategy: str = "sort"

    # Whether encode_candidates also takes (dead, auxiliary_threshold, auxiliary_capacity), a bool
    # mask of the dead latents, a second threshold and a second capacity. It then also returns
    # (auxiliary_values, auxiliary_indices, auxiliary_counts), the candidates of the AuxK loss, which
    # are the pre-activations of dead latents above the second threshold, kept as for the first.
    auxiliary_candidates: bool = False

    # encode_tiles(inputs, weights, bias, scales, keep, dead=None, auxiliary_keep=0) returns (values,
    # indices), or (values, indices, auxiliary_values, auxiliary_indices) if `dead` is a bool mask of
    # the dead latents. It computes the same pre-activations as encode_candidates and keeps, for every
    # token and every tile of 128 latents, the `keep` largest of them, largest first, in (tokens,
    # tiles * keep) tensors of float32 values and int32 latents. The auxiliary outputs hold the
    # `auxiliary_keep` largest pre-activations of dead latents of each tile in the same way. A tile
    # with fewer valid latents than `keep` fills its remaining slots with -inf.
    encode_tiles: Callable | None = None
