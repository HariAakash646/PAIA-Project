"""Inputs and chunked references shared by sparse_dot tests and its standalone benchmark."""

import torch

from source.configs import SAEShape
from source.evaluation.correctness import (
    FLOAT32_UNIT_ROUNDOFF,
    IncorrectOutput,
    Reference,
    check_within_bound,
)


def sparse_dot_inputs(
    shape: SAEShape,
    index_dtype: torch.dtype = torch.int64,
    seed: int = 0,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device=device).manual_seed(seed)
    inputs = torch.randn(shape.batch, shape.d_in, device=device, generator=generator)
    weights = torch.randn(shape.d_sae, shape.d_in, device=device, generator=generator)
    indices = torch.randint(
        shape.d_sae, (shape.batch, shape.k), device=device, generator=generator, dtype=index_dtype
    )
    if indices.numel():
        # Exercise both row boundaries so an addressing error cannot hide behind random sampling.
        indices[0, 0] = shape.d_sae - 1
        indices[-1, -1] = 0
    return inputs, weights, indices


def sparse_dot_reference(inputs: torch.Tensor, weights: torch.Tensor, indices: torch.Tensor) -> Reference:
    """Bound error along D, the reduction width, independently of the selection count K."""
    tokens, selected = indices.shape
    width = inputs.shape[1]
    value = torch.empty(tokens, selected, dtype=torch.float64, device=inputs.device)
    magnitude = torch.empty_like(value)
    weights64 = weights.double()
    # AuxK can select over a thousand rows. Bound temporary gathers independently
    # of the batch size so correctness checking does not exhaust GPU memory.
    chunk = max(1, 1_048_576 // max(1, selected * width))
    for start in range(0, tokens, chunk):
        block = slice(start, start + chunk)
        products = inputs[block].double().unsqueeze(1) * weights64[indices[block].long()]
        value[block] = products.sum(-1)
        magnitude[block] = products.abs().sum(-1)
    rounding = (width + 1) * FLOAT32_UNIT_ROUNDOFF
    if rounding >= 1:
        raise ValueError("width is too large for the float32 rounding-error bound")
    return Reference(value, rounding / (1 - rounding) * magnitude)


def check_sparse_dot(output: torch.Tensor, reference: Reference, label: str) -> None:
    # NaNs compare false to an error bound; reject them before the ordinary comparison.
    if not torch.isfinite(output).all():
        raise IncorrectOutput(f"{label}: output contains non-finite values")
    check_within_bound(output, reference, label)
