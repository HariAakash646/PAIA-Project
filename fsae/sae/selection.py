"""
Top-k selection from the candidates of the fused encoder, encode_tiles or encode_candidates.

Neither kernel writes the tokens x d_sae pre-activation matrix to memory. encode_tiles keeps the
`keep` largest pre-activations of each token in each tile of 128 latents. The k largest candidates
of a token are its k largest pre-activations unless one tile held more than `keep` of them. In that
case the tile's last kept value is at least the token's k-th largest candidate, so from_tiles finds
every such token and recomputes it densely, which is the fallback. `keep` is chosen so that about
TILE_MISS of the tokens fall back if a token's top k fall into the tiles independently.

encode_candidates keeps the pre-activations above a threshold from the previous training step, since
the weights change little between steps. A token whose number of candidates lies between k and the
buffer capacity gets the same k latents as a dense top-k, and every other token falls back.

The AuxK candidates among the dead latents come from the same encoder product with a second keep
count or threshold and a second buffer. A backend without AuxK candidates computes them with a dense
product over the dead latents' columns.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from fsae.kernels import KernelBackend

# The candidate buffer holds CAPACITY_FACTOR * k values per token.
CAPACITY_FACTOR = 4

# The next threshold is this quantile of the k-th largest pre-activations of the current batch. About
# this fraction of the next batch's tokens then has fewer than k candidates, if the distribution of
# the k-th largest value stays the same.
THRESHOLD_QUANTILE = 0.02

# encode_tiles works on tiles of this many latents.
TILE_LATENTS = 128

# The share of tokens whose top k may have more than `keep` latents in one tile, under a Poisson model
# of the number of a token's top k that fall into one tile.
TILE_MISS = 1e-4

# The profiler range around the fused encoder, which the stage breakdown counts as the encoder.
FUSED_ENCODER = "fused encoder"


@dataclass
class Selection:
    """
    The k largest pre-activations of each token, and how they were found.

    `values` holds the pre-activations with the bias and `indices` their latents, both (tokens, k).
    `fallback` is the number of tokens that were recomputed densely. `threshold` is the threshold for
    the next step, or None after a per-tile selection, which needs none.
    """

    values: torch.Tensor
    indices: torch.Tensor
    fallback: int
    threshold: float | None
    # The AuxK selection among the dead latents, if select was given a mask of them.
    auxiliary: "Selection | None" = None


def dense_topk(inputs, weights, bias, k, scales=None):
    """
    Returns the values and latents of the k largest entries of each row of inputs @ weights + bias,
    multiplied by `scales` if it is given.
    """
    preactivations = inputs @ weights + bias
    if scales is not None:
        preactivations = preactivations * scales
    return torch.topk(preactivations, k, dim=-1, sorted=False)


def dense_auxiliary(inputs, weights, bias, k, scales, dead):
    """
    Returns the values and latents of the k largest pre-activations of each token among the dead
    latents, from a product over the dead latents' encoder columns only.
    """
    latents = dead.nonzero().squeeze(-1)
    preactivations = inputs @ weights[:, latents] + bias[latents]
    if scales is not None:
        preactivations = preactivations * scales[latents]
    values, positions = preactivations.topk(k, dim=-1, sorted=False)
    return values, latents[positions]


def from_candidates(candidates, latents, counts, k, capacity, dense) -> Selection:
    """
    Returns the top k of each token's candidates. `dense(rows)` recomputes the tokens in `rows`, the
    ones with fewer than k candidates or more than the capacity.
    """
    values, positions = candidates.topk(k, dim=-1, sorted=False)
    indices = latents.gather(-1, positions).long()
    fallback = ((counts < k) | (counts > capacity)).nonzero().squeeze(-1)
    if fallback.numel() > 0:
        values[fallback], indices[fallback] = dense(fallback)
    return Selection(values, indices, fallback.numel(), next_threshold(values))


def tile_keep(rate: float, tiles: int) -> int:
    """
    Returns the smallest number of values per tile for which `tiles` tiles, each holding a Poisson
    number of selections with mean `rate`, have one with at least that many selections with a
    probability below TILE_MISS.
    """
    keep = 1
    # tail is the probability that a Poisson variable with mean `rate` is at least `keep`.
    term = math.exp(-rate)
    tail = 1.0 - term
    while tiles * tail >= TILE_MISS and keep < TILE_LATENTS:
        term *= rate / keep
        tail -= term
        keep += 1
    return keep


def from_tiles(values, latents, k, keep, exact, dense) -> Selection:
    """
    Returns the top k of each token's per-tile candidates. `dense(rows)` recomputes the tokens in
    `rows`, the ones for which some tile's last kept value is at least the token's k-th largest
    candidate. If `exact` is true, no tile dropped a value, and no token is recomputed.
    """
    top, positions = values.topk(k, dim=-1, sorted=False)
    indices = latents.gather(-1, positions).long()
    if exact:
        return Selection(top, indices, 0, None)
    smallest = top.min(dim=-1, keepdim=True).values
    last = values.view(values.shape[0], -1, keep)[:, :, -1]
    fallback = (last >= smallest).any(dim=-1).nonzero().squeeze(-1)
    if fallback.numel() > 0:
        top[fallback], indices[fallback] = dense(fallback)
    return Selection(top, indices, fallback.numel(), None)


def select_tiles(backend, inputs, weights, bias, k, scales, dead, auxiliary_k) -> Selection:
    """Returns the selection of `select` from the per-tile candidates of encode_tiles."""
    latents = weights.shape[1]
    tiles = math.ceil(latents / TILE_LATENTS)
    keep = tile_keep(k / tiles, tiles)
    scales = torch.ones_like(bias) if scales is None else scales.contiguous()

    def main_dense(rows):
        return dense_topk(inputs[rows], weights, bias, k, scales)

    auxiliary = dead is not None and auxiliary_k > 0
    if not auxiliary:
        values, indices = backend.encode_tiles(inputs, weights, bias, scales, keep)
        return from_tiles(values, indices, k, keep, False, main_dense)
    dead = dead.bool().contiguous()
    per_tile = F.pad(dead.int(), (0, tiles * TILE_LATENTS - latents)).view(tiles, TILE_LATENTS).sum(dim=-1)
    largest, total = (int(value) for value in torch.stack([per_tile.max(), per_tile.sum()]).tolist())
    # The densest tile holds a share largest / total of the dead latents, and so of the AuxK selections.
    auxiliary_keep = min(largest, tile_keep(auxiliary_k * largest / total, tiles))
    values, indices, auxiliary_values, auxiliary_indices = backend.encode_tiles(
        inputs, weights, bias, scales, keep, dead, auxiliary_keep
    )
    selection = from_tiles(values, indices, k, keep, False, main_dense)
    selection.auxiliary = from_tiles(
        auxiliary_values,
        auxiliary_indices,
        auxiliary_k,
        auxiliary_keep,
        auxiliary_keep == largest,
        lambda rows: dense_auxiliary(inputs[rows], weights, bias, auxiliary_k, scales, dead),
    )
    return selection


def next_threshold(values: torch.Tensor) -> float:
    """Returns the threshold for the next step from the selected pre-activations of this step."""
    return values.min(dim=-1).values.quantile(THRESHOLD_QUANTILE).item()


@torch.no_grad()
@torch.profiler.record_function(FUSED_ENCODER)
def select(
    backend: KernelBackend,
    inputs: torch.Tensor,
    weights: torch.Tensor,
    bias: torch.Tensor,
    k: int,
    threshold: float | None,
    scales: torch.Tensor | None = None,
    dead: torch.Tensor | None = None,
    auxiliary_k: int = 0,
    auxiliary_threshold: float | None = None,
) -> Selection:
    """
    Returns the k largest pre-activations of each token and their latents.

    `weights` is sae_lens's W_enc, with one column per latent. If `scales` is given, each latent's
    pre-activation is multiplied by its entry, which is how sae_lens rescales by the decoder norms.
    With encode_tiles, the selection needs no threshold. Otherwise, without a threshold, which is the
    case in the first step, every token is computed densely.

    If `dead` is a bool mask of the dead latents, the result also holds the auxiliary_k largest
    pre-activations of each token among them, found with `auxiliary_threshold` in the same way.
    """
    if backend.encode_tiles is not None:
        return select_tiles(backend, inputs, weights, bias, k, scales, dead, auxiliary_k)
    tokens = inputs.shape[0]
    auxiliary = dead is not None and auxiliary_k > 0
    if threshold is None:
        values, indices = dense_topk(inputs, weights, bias, k, scales)
        selection = Selection(values, indices, tokens, next_threshold(values))
        fused_auxiliary = False
    else:
        capacity = CAPACITY_FACTOR * k
        auxiliary_capacity = CAPACITY_FACTOR * auxiliary_k
        if scales is None:
            scales = torch.ones_like(bias)
        scales = scales.contiguous()
        fused_auxiliary = auxiliary and backend.auxiliary_candidates and auxiliary_threshold is not None
        if fused_auxiliary:
            dead = dead.bool().contiguous()
            results = backend.encode_candidates(
                inputs,
                weights,
                bias,
                scales,
                threshold,
                capacity,
                dead,
                auxiliary_threshold,
                auxiliary_capacity,
            )
        else:
            results = backend.encode_candidates(inputs, weights, bias, scales, threshold, capacity)
        selection = from_candidates(
            *results[:3], k, capacity, lambda rows: dense_topk(inputs[rows], weights, bias, k, scales)
        )
        if fused_auxiliary:
            selection.auxiliary = from_candidates(
                *results[3:],
                auxiliary_k,
                auxiliary_capacity,
                lambda rows: dense_auxiliary(inputs[rows], weights, bias, auxiliary_k, scales, dead),
            )
    if auxiliary and not fused_auxiliary:
        values, indices = dense_auxiliary(inputs, weights, bias, auxiliary_k, scales, dead)
        selection.auxiliary = Selection(values, indices, tokens, next_threshold(values))
    return selection
