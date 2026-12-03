"""
Fake implementations of the operators, which torch.compile uses to trace them.
"""

import torch

# kTileColumns in encoder.cu
TILE_LATENTS = 128


def fake_decode(indices, values, weights):
    return weights.new_empty(indices.shape[0], weights.shape[1])


def fake_sparse_dot(inputs, weights, indices):
    return inputs.new_empty(indices.shape[0], indices.shape[1])


def fake_scatter_add(indices, values, inputs, rows):
    return inputs.new_empty(rows, inputs.shape[1])


def fake_encode_candidates(
    inputs, weights, bias, scales, threshold, capacity, dead, auxiliary_threshold, auxiliary_capacity
):
    tokens = inputs.shape[0]
    slots = auxiliary_capacity if dead.numel() > 0 else 0
    return [
        inputs.new_empty(tokens, capacity),
        inputs.new_empty(tokens, capacity, dtype=torch.int32),
        inputs.new_empty(tokens, dtype=torch.int32),
        inputs.new_empty(tokens, slots),
        inputs.new_empty(tokens, slots, dtype=torch.int32),
        inputs.new_empty(tokens if dead.numel() > 0 else 0, dtype=torch.int32),
    ]


def fake_encode_tiles(inputs, weights, bias, scales, keep, dead, auxiliary_keep):
    tokens = inputs.shape[0]
    tiles = (weights.shape[1] + TILE_LATENTS - 1) // TILE_LATENTS
    slots = auxiliary_keep if dead.numel() > 0 else 0
    return [
        inputs.new_empty(tokens, tiles * keep),
        inputs.new_empty(tokens, tiles * keep, dtype=torch.int32),
        inputs.new_empty(tokens, tiles * slots),
        inputs.new_empty(tokens, tiles * slots, dtype=torch.int32),
    ]


def fake_sort_by_latent(indices, rows):
    return [
        indices.new_empty(indices.numel(), dtype=torch.int32),
        indices.new_empty(rows + 1, dtype=torch.int32),
    ]


def fake_decode_backward(indices, values, gradient, weights, positions, starts, strategy):
    return [torch.empty_like(values), torch.empty_like(weights)]


def fake_encode_backward(indices, gradient, inputs, rows, positions, starts, strategy):
    return [inputs.new_empty(rows, inputs.shape[1]), inputs.new_empty(rows)]


FAKES = {
    "sparse_decode": fake_decode,
    "decode_tiles": fake_decode,
    "sparse_dot": fake_sparse_dot,
    "scatter_add": fake_scatter_add,
    "encode_candidates": fake_encode_candidates,
    "encode_tiles": fake_encode_tiles,
    "sort_by_latent": fake_sort_by_latent,
    "decode_backward": fake_decode_backward,
    "encode_backward": fake_encode_backward,
}


def register_fakes(qualified_name) -> None:
    """`qualified_name` maps "sparse_decode" to a full name such as "fused_sae::sparse_decode"."""
    for name, fake in FAKES.items():
        torch.library.register_fake(qualified_name(name))(fake)
