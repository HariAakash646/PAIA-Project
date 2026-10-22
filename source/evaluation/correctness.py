"""
Kernel inputs, and float64 references with a bound on the rounding error.

A kernel sums k float32 products for each output element. Whatever order it adds them in, the result
differs from the exact sum by at most (k + 1) * u * (sum of |product|), where u = 2^-24 is the
float32 unit roundoff. Every correct kernel stays inside this bound. A kernel that drops or
miscomputes a product lands far outside it.
"""

from dataclasses import dataclass

import torch

from source.configs import SAEShape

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


def sparse_decode_inputs(
    shape: SAEShape, index_dtype: torch.dtype = torch.int64, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns random indices, values and weights for sparse_decode.

    The values are non-negative, like top-k activations after the ReLU.
    """
    generator = torch.Generator(device="cuda").manual_seed(seed)
    size = (shape.batch, shape.k)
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

    The work runs in chunks of `chunk` tokens. Gathering all selected rows at once in float64 would
    take 6.7 GB at 4096 tokens, k = 320 and d_in = 640.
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
