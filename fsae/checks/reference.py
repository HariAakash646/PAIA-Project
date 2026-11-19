"""
Kernel inputs, and float64 references with a bound on the rounding error.

A kernel sums k float32 products for each output element. Whatever order it adds them in, the result
differs from the exact sum by at most (k + 1) * u * (sum of |product|), where u = 2^-24 is the
float32 unit roundoff. Every correct kernel stays inside this bound. A kernel that drops or
miscomputes a product lands far outside it. sparse_dot sums d_in products per output, so its bound
has d_in in place of k.
"""

from dataclasses import dataclass

import torch

from fsae.configs import SAEShape

FLOAT32_UNIT_ROUNDOFF = 2.0**-24


@dataclass(frozen=True)
class Reference:
    """The exact result in float64, and the largest allowed error for each element."""

    value: torch.Tensor
    bound: torch.Tensor


class IncorrectOutput(AssertionError):
    pass


def check_within_bound(output: torch.Tensor, reference: Reference, label: str) -> None:
    """
    Raises IncorrectOutput if any element of `output` lies outside the bound.

    The message names the first such element.
    """
    if output.dtype != torch.float32:
        raise IncorrectOutput(f"{label}: dtype {output.dtype}, expected torch.float32")
    if output.shape != reference.value.shape:
        expected = tuple(reference.value.shape)
        raise IncorrectOutput(f"{label}: shape {tuple(output.shape)}, expected {expected}")

    # A NaN compares false with any bound, so it would pass the comparison below.
    if not torch.isfinite(output).all():
        raise IncorrectOutput(f"{label}: output contains non-finite values")
    error = (output.double() - reference.value).abs()
    # The small constant changes the comparison only where every product is zero, so the bound is zero too.
    outside = error > reference.bound + 1e-30
    if outside.any():
        position = tuple(outside.nonzero()[0].tolist())
        raise IncorrectOutput(
            f"{label}: {int(outside.sum())} elements outside the float32 rounding bound. "
            f"The first is at {position}: got {output[position].item():.8g}, "
            f"expected {reference.value[position].item():.8g}, "
            f"error {error[position].item():.3g} > bound {reference.bound[position].item():.3g}."
        )


# The exponent of the Zipf distribution of zipf_indices. Latent i of the popularity order is selected
# with a probability proportional to 1 / (i + 1) ** ZIPF_EXPONENT.
ZIPF_EXPONENT = 1.0


def zipf_indices(tokens: int, k: int, latents: int, generator: torch.Generator) -> torch.Tensor:
    """
    Returns (tokens, k) int64 indices in which a few latents are selected by most tokens.

    Each token draws k distinct latents from the Zipf distribution of ZIPF_EXPONENT. A fixed random
    permutation maps the popularity order to latent numbers, so the popular latents are not neighbours.
    """
    weights = 1.0 / torch.arange(1, latents + 1, device="cuda", dtype=torch.float32) ** ZIPF_EXPONENT
    permutation = torch.randperm(latents, device="cuda", generator=generator)
    indices = torch.empty(tokens, k, device="cuda", dtype=torch.int64)
    # multinomial needs a row of probabilities per token, so the tokens are drawn in chunks.
    for start in range(0, tokens, 256):
        count = min(256, tokens - start)
        drawn = torch.multinomial(weights.expand(count, -1), k, replacement=False, generator=generator)
        indices[start : start + count] = permutation[drawn]
    return indices


def sparse_decode_inputs(
    shape: SAEShape, index_dtype: torch.dtype = torch.int64, seed: int = 0, zipf: bool = False
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns random indices, values and weights for sparse_decode.

    The values are non-negative, like top-k activations after the ReLU. The indices are uniform, or
    drawn by zipf_indices if `zipf` is set.
    """
    generator = torch.Generator(device="cuda").manual_seed(seed)
    size = (shape.batch, shape.k)
    if zipf and shape.k > 0:
        indices = zipf_indices(shape.batch, shape.k, shape.d_sae, generator).to(index_dtype)
    else:
        indices = torch.randint(0, shape.d_sae, size, device="cuda", generator=generator, dtype=index_dtype)
    if shape.batch > 0 and shape.k > 0:
        # Select the last and the first row, so that off-by-one addressing produces a wrong result.
        indices[0, 0] = shape.d_sae - 1
        indices[-1, -1] = 0
    values = torch.randn(size, device="cuda", generator=generator).relu()
    weights = torch.randn(shape.d_sae, shape.d_in, device="cuda", generator=generator)
    return indices, values, weights


def sparse_decode_reference(
    indices: torch.Tensor, values: torch.Tensor, weights: torch.Tensor, chunk: int = 256
) -> Reference:
    """
    Computes sparse_decode in float64, together with its rounding-error bound.

    The work runs in chunks of `chunk` tokens, because the selected rows of all tokens in float64
    hold tokens x k x d_in values.
    """
    weights = weights.double()
    tokens, selected = indices.shape
    value = torch.empty(tokens, weights.shape[1], device=weights.device, dtype=torch.float64)
    magnitude = torch.empty_like(value)
    for start in range(0, tokens, chunk):
        block = slice(start, start + chunk)
        products = values[block].double().unsqueeze(-1) * weights[indices[block].long()]
        value[block] = products.sum(1)
        magnitude[block] = products.abs().sum(1)
    return Reference(value, (selected + 1) * FLOAT32_UNIT_ROUNDOFF * magnitude)


def sparse_dot_inputs(
    shape: SAEShape, index_dtype: torch.dtype = torch.int64, seed: int = 0, device: str = "cuda"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns random inputs, weights and uniform indices for sparse_dot on `device`."""
    generator = torch.Generator(device=device).manual_seed(seed)
    inputs = torch.randn(shape.batch, shape.d_in, device=device, generator=generator)
    weights = torch.randn(shape.d_sae, shape.d_in, device=device, generator=generator)
    indices = torch.randint(
        shape.d_sae, (shape.batch, shape.k), device=device, generator=generator, dtype=index_dtype
    )
    if indices.numel():
        # Select the last and the first row, so that off-by-one addressing produces a wrong result.
        indices[0, 0] = shape.d_sae - 1
        indices[-1, -1] = 0
    return inputs, weights, indices


def sparse_dot_reference(inputs: torch.Tensor, weights: torch.Tensor, indices: torch.Tensor) -> Reference:
    """Computes sparse_dot in float64, together with its rounding-error bound."""
    tokens, selected = indices.shape
    width = inputs.shape[1]
    value = torch.empty(tokens, selected, dtype=torch.float64, device=inputs.device)
    magnitude = torch.empty_like(value)
    weights = weights.double()
    # The AuxK term selects over a thousand rows per token, so the gathered rows are kept to about
    # a million float64 values at a time.
    chunk = max(1, 1_048_576 // max(1, selected * width))
    for start in range(0, tokens, chunk):
        block = slice(start, start + chunk)
        products = inputs[block].double().unsqueeze(1) * weights[indices[block].long()]
        value[block] = products.sum(-1)
        magnitude[block] = products.abs().sum(-1)
    rounding = (width + 1) * FLOAT32_UNIT_ROUNDOFF
    if rounding >= 1:
        raise ValueError("width is too large for the float32 rounding-error bound")
    return Reference(value, rounding / (1 - rounding) * magnitude)
