"""Tests encode_candidates, encode_tiles and the fused top-k selection against a dense top-k."""

import pytest
import torch

from fsae.kernels import load_backend
from fsae.sae.selection import CAPACITY_FACTOR, TILE_LATENTS, dense_auxiliary, dense_topk, select, tile_keep
from support import backends

pytestmark = pytest.mark.gpu

# Each shape is (tokens, d_in, d_sae, k).
SHAPES = {
    "training": (4096, 640, 16_384, 32),
    "width1024": (512, 1024, 32_768, 32),
    "k64": (256, 2048, 32_768, 64),
    "ragged": (333, 257, 3000, 16),
    "one-token": (1, 640, 4096, 32),
}

# The kernels add the products in a different order than cuBLAS, so a value can differ by this much.
TOLERANCE = 1e-4


def inputs(tokens, width, latents, seed=0):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(tokens, width, device="cuda", generator=generator)
    weights = torch.randn(width, latents, device="cuda", generator=generator) / width**0.5
    bias = torch.randn(latents, device="cuda", generator=generator) * 0.1
    return x, weights, bias


def norms(latents, seed=0):
    """Returns per-latent scales between 0.5 and 1.5, like decoder row norms."""
    generator = torch.Generator(device="cuda").manual_seed(seed + 100)
    return 0.5 + torch.rand(latents, device="cuda", generator=generator)


def kth_largest_quantile(x, weights, bias, k, quantile, scales=None):
    values, _ = dense_topk(x, weights, bias, k, scales)
    return values.min(dim=-1).values.quantile(quantile).item()


@pytest.mark.parametrize("backend", backends("triton", "cuda"))
@pytest.mark.parametrize("sizes", SHAPES.values(), ids=SHAPES.keys())
def test_candidates_match_dense_product(backend, sizes):
    tokens, width, latents, k = sizes
    x, weights, bias = inputs(tokens, width, latents)
    scales = norms(latents)
    threshold = kth_largest_quantile(x, weights, bias, k, 0.5, scales)
    capacity = CAPACITY_FACTOR * k
    values, indices, counts = load_backend(backend).encode_candidates(
        x, weights, bias, scales, threshold, capacity
    )
    dense = (x @ weights + bias) * scales

    # Every kept value is the pre-activation of its latent.
    kept = values > float("-inf")
    rows = torch.arange(tokens, device="cuda")[:, None].expand_as(indices)
    expected = dense[rows[kept], indices[kept].long()]
    torch.testing.assert_close(values[kept], expected, atol=TOLERANCE, rtol=TOLERANCE)
    assert (values[kept] > threshold).all()

    # The count of a token differs from the dense count only by values within rounding of the threshold.
    above = (dense > threshold).sum(dim=-1)
    near = ((dense - threshold).abs() <= TOLERANCE).sum(dim=-1)
    assert ((counts.long() - above).abs() <= near).all()
    # A token keeps min(count, capacity) values, and no latent twice.
    assert torch.equal(kept.sum(dim=-1), counts.clamp(max=capacity).long())
    for row in range(min(tokens, 64)):
        latents_kept = indices[row][kept[row]]
        assert latents_kept.unique().numel() == latents_kept.numel()


def check_selection(selection, x, weights, bias, k, scales=None, dead=None):
    """
    Checks that the selection holds the k largest pre-activations of every token, or the k largest
    among the latents in `dead` if it is given.
    """
    dense = x @ weights + bias
    if scales is not None:
        dense = dense * scales
    if dead is None:
        expected, _ = dense_topk(x, weights, bias, k, scales)
    else:
        expected = dense.masked_fill(~dead, float("-inf")).topk(k, dim=-1).values
        assert dead[selection.indices].all()
    assert selection.indices.shape == (x.shape[0], k)
    # The selected values are the pre-activations of the selected latents.
    torch.testing.assert_close(
        selection.values, dense.gather(-1, selection.indices), atol=TOLERANCE, rtol=TOLERANCE
    )
    # They are the k largest. Sorting compares them without depending on the order of ties.
    torch.testing.assert_close(
        selection.values.sort(dim=-1).values, expected.sort(dim=-1).values, atol=TOLERANCE, rtol=TOLERANCE
    )
    for row in range(min(x.shape[0], 64)):
        assert selection.indices[row].unique().numel() == k


@pytest.mark.parametrize("backend", backends("triton", "cuda", "cuda-threshold"))
@pytest.mark.parametrize("sizes", SHAPES.values(), ids=SHAPES.keys())
def test_selection_matches_topk(backend, sizes):
    tokens, width, latents, k = sizes
    x, weights, bias = inputs(tokens, width, latents)
    threshold = kth_largest_quantile(x, weights, bias, k, 0.02)
    selection = select(load_backend(backend), x, weights, bias, k, threshold)
    check_selection(selection, x, weights, bias, k)
    assert selection.fallback < tokens


@pytest.mark.parametrize("backend", backends("triton", "cuda", "cuda-threshold"))
def test_selection_with_decoder_norms(backend):
    tokens, width, latents, k = SHAPES["width1024"]
    x, weights, bias = inputs(tokens, width, latents)
    scales = norms(latents)
    threshold = kth_largest_quantile(x, weights, bias, k, 0.02, scales)
    selection = select(load_backend(backend), x, weights, bias, k, threshold, scales)
    check_selection(selection, x, weights, bias, k, scales)
    assert selection.fallback < tokens // 10


@pytest.mark.parametrize("backend", backends("triton", "cuda-threshold"))
@pytest.mark.parametrize("threshold", [1e30, -1e30], ids=["too-high", "too-low"])
def test_every_token_falls_back(backend, threshold):
    # Too high a threshold keeps fewer than k values per token, and too low a threshold overflows the
    # buffer. Both send every token to the dense path, which must still give the right result.
    tokens, width, latents, k = SHAPES["ragged"]
    x, weights, bias = inputs(tokens, width, latents)
    selection = select(load_backend(backend), x, weights, bias, k, threshold)
    assert selection.fallback == tokens
    check_selection(selection, x, weights, bias, k)


def test_first_step_is_dense():
    tokens, width, latents, k = SHAPES["ragged"]
    x, weights, bias = inputs(tokens, width, latents)
    selection = select(load_backend("cuda-threshold"), x, weights, bias, k, None)
    assert selection.fallback == tokens
    check_selection(selection, x, weights, bias, k)


@pytest.mark.parametrize("backend", backends("triton", "cuda-threshold"))
def test_threshold_carries_to_the_next_batch(backend):
    # The threshold of one batch, applied to a new batch from the same distribution, sends only a few
    # tokens to the dense path.
    tokens, width, latents, k = SHAPES["training"]
    x, weights, bias = inputs(tokens, width, latents, seed=0)
    first = select(load_backend(backend), x, weights, bias, k, None)
    x, _, _ = inputs(tokens, width, latents, seed=1)
    second = select(load_backend(backend), x, weights, bias, k, first.threshold)
    check_selection(second, x, weights, bias, k)
    assert second.fallback < tokens // 10


def dead_mask(latents, seed=0):
    generator = torch.Generator(device="cuda").manual_seed(seed + 200)
    return torch.rand(latents, device="cuda", generator=generator) < 0.3


def auxiliary_quantile(x, weights, bias, k, quantile, scales, dead):
    values, _ = dense_auxiliary(x, weights, bias, k, scales, dead)
    return values.min(dim=-1).values.quantile(quantile).item()


@pytest.mark.parametrize("backend", backends("triton", "cuda", "cuda-threshold"))
@pytest.mark.parametrize("sizes", SHAPES.values(), ids=SHAPES.keys())
def test_auxiliary_selection_matches_topk(backend, sizes):
    # The AuxK loss selects d_in / 2 latents among the dead ones. Backends without AuxK candidates
    # select them with a dense product, and the others from the same encoder product as the main
    # selection.
    tokens, width, latents, k = sizes
    x, weights, bias = inputs(tokens, width, latents)
    scales, dead = norms(latents), dead_mask(latents)
    auxiliary_k = width // 2
    threshold = kth_largest_quantile(x, weights, bias, k, 0.02, scales)
    auxiliary_threshold = auxiliary_quantile(x, weights, bias, auxiliary_k, 0.02, scales, dead)
    kernels = load_backend(backend)
    selection = select(
        kernels, x, weights, bias, k, threshold, scales, dead, auxiliary_k, auxiliary_threshold
    )
    check_selection(selection, x, weights, bias, k, scales)
    check_selection(selection.auxiliary, x, weights, bias, auxiliary_k, scales, dead)
    if not kernels.auxiliary_candidates:
        assert selection.auxiliary.fallback == tokens
    elif tokens > 1:
        # A single token's threshold is its own value at rank auxiliary_k, so it keeps one value
        # fewer and always falls back.
        assert selection.auxiliary.fallback < tokens // 10


@pytest.mark.parametrize("threshold", [1e30, -1e30, None], ids=["too-high", "too-low", "none"])
def test_every_auxiliary_token_falls_back(threshold):
    tokens, width, latents, k = SHAPES["ragged"]
    x, weights, bias = inputs(tokens, width, latents)
    scales, dead = norms(latents), dead_mask(latents)
    auxiliary_k = width // 2
    main_threshold = kth_largest_quantile(x, weights, bias, k, 0.02, scales)
    selection = select(
        load_backend("cuda-threshold"),
        x,
        weights,
        bias,
        k,
        main_threshold,
        scales,
        dead,
        auxiliary_k,
        threshold,
    )
    assert selection.auxiliary.fallback == tokens
    check_selection(selection.auxiliary, x, weights, bias, auxiliary_k, scales, dead)


@pytest.mark.parametrize("sizes", SHAPES.values(), ids=SHAPES.keys())
def test_tiles_match_dense_product(sizes):
    # Each tile of 128 latents keeps its `keep` largest pre-activations of each token, largest first,
    # and the AuxK outputs keep the largest among the dead latents of the tile in the same way.
    tokens, width, latents, k = sizes
    x, weights, bias = inputs(tokens, width, latents)
    scales, dead = norms(latents), dead_mask(latents)
    keep, auxiliary_keep = 5, 9
    values, indices, auxiliary_values, auxiliary_indices = load_backend("cuda").encode_tiles(
        x, weights, bias, scales, keep, dead, auxiliary_keep
    )
    tiles = -(-latents // TILE_LATENTS)
    padding = tiles * TILE_LATENTS - latents
    dense = (x @ weights + bias) * scales
    for kept, kept_latents, scores, count in (
        (values, indices, dense, keep),
        (auxiliary_values, auxiliary_indices, dense.masked_fill(~dead, float("-inf")), auxiliary_keep),
    ):
        padded = torch.nn.functional.pad(scores, (0, padding), value=float("-inf"))
        padded = padded.view(tokens, tiles, TILE_LATENTS)
        expected = padded.topk(count, dim=-1).values
        kept = kept.view(tokens, tiles, count)
        torch.testing.assert_close(kept, expected, atol=TOLERANCE, rtol=TOLERANCE)
        # Each finite value is the pre-activation of its latent, which lies in its tile.
        finite = kept > float("-inf")
        kept_latents = kept_latents.view(tokens, tiles, count).long()
        rows = torch.arange(tokens, device="cuda")[:, None, None].expand_as(kept_latents)
        torch.testing.assert_close(
            kept[finite], scores[rows[finite], kept_latents[finite]], atol=TOLERANCE, rtol=TOLERANCE
        )
        tile_numbers = torch.arange(tiles, device="cuda")[None, :, None].expand_as(kept_latents)
        assert torch.equal(kept_latents[finite] // TILE_LATENTS, tile_numbers[finite])


def test_crowded_tile_falls_back():
    # A large bias on the first k latents puts every token's top k into the first tile, which keeps
    # fewer than k values, so every token is recomputed densely and still gets the right latents.
    tokens, width, latents, k = SHAPES["width1024"]
    x, weights, bias = inputs(tokens, width, latents)
    bias[:k] += 100.0
    selection = select(load_backend("cuda"), x, weights, bias, k, None)
    assert selection.fallback == tokens
    check_selection(selection, x, weights, bias, k)


@pytest.mark.parametrize("sizes", SHAPES.values(), ids=SHAPES.keys())
def test_tile_selection_rarely_falls_back(sizes):
    tokens, width, latents, k = sizes
    x, weights, bias = inputs(tokens, width, latents)
    scales, dead = norms(latents), dead_mask(latents)
    selection = select(load_backend("cuda"), x, weights, bias, k, None, scales, dead, width // 2)
    check_selection(selection, x, weights, bias, k, scales)
    check_selection(selection.auxiliary, x, weights, bias, width // 2, scales, dead)
    assert selection.threshold is None
    assert selection.fallback <= max(1, tokens // 100)
    assert selection.auxiliary.fallback <= max(1, tokens // 100)


def test_tile_keep():
    # With one selection per tile on average, a tile holds 7 or more with probability 8.3e-5, below
    # TILE_MISS, and 6 or more with probability 5.9e-4, above it.
    assert tile_keep(1.0, 1) == 7
    assert tile_keep(0.0, 100) == 1
    # More tiles need a larger keep for the same rate.
    assert tile_keep(0.25, 256) >= tile_keep(0.25, 16)
