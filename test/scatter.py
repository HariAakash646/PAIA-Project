"""
Tests scatter_add on every backend against a float64 reference.

Output row r sums one float32 product for each selection of r, so its error bound uses the number of
times r was selected, as the bound of sparse_decode uses k.
"""

import pytest
import torch

from fsae.checks.reference import FLOAT32_UNIT_ROUNDOFF, Reference, check_within_bound
from fsae.kernels import load_backend
from support import backends, requires

pytestmark = pytest.mark.gpu


@pytest.fixture(autouse=True)
def release_memory():
    """
    Returns the cached GPU memory after each test.

    The torch backend builds a (tokens * k, d_in) tensor of updates, which is large at the auxk shape.
    If the allocator keeps it cached, the tests that run next can run out of GPU memory.
    """
    yield
    torch.cuda.empty_cache()


# Each shape is (tokens, selected latents per token, d_in, d_sae).
SHAPES = {
    "training": (4096, 64, 640, 16_384),
    # The AuxK loss selects d_in / 2 = 320 latents per token.
    "auxk": (4096, 320, 640, 16_384),
    "smallest": (1, 1, 640, 16_384),
    # No size is a multiple of the block size.
    "unaligned": (3, 17, 641, 1_000),
    "d1": (5, 64, 1, 10),
    # With no selections, the output is all zeros.
    "k0": (7, 0, 640, 100),
    "b0": (0, 64, 640, 100),
}


def inputs(tokens, selected, width, rows, index_dtype=torch.int64, seed=0):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    size = (tokens, selected)
    indices = torch.randint(0, rows, size, device="cuda", generator=generator, dtype=index_dtype)
    if tokens > 0 and selected > 0:
        # Select the last and the first row, so that off-by-one addressing produces a wrong result.
        indices[0, 0] = rows - 1
        indices[-1, -1] = 0
    values = torch.randn(size, device="cuda", generator=generator).relu()
    activations = torch.randn(tokens, width, device="cuda", generator=generator)
    return indices, values, activations, rows


def reference(indices, values, activations, rows, chunk=256) -> Reference:
    """Computes scatter_add in float64, together with its rounding-error bound."""
    tokens, selected = indices.shape
    width = activations.shape[1]
    value = torch.zeros(rows, width, device="cuda", dtype=torch.float64)
    magnitude = torch.zeros_like(value)
    for start in range(0, tokens, chunk):
        block = slice(start, start + chunk)
        products = values[block].double().unsqueeze(-1) * activations[block].double().unsqueeze(1)
        flat = indices[block].flatten().long()
        value.index_add_(0, flat, products.flatten(0, 1))
        magnitude.index_add_(0, flat, products.abs().flatten(0, 1))
    counts = torch.bincount(indices.flatten().long(), minlength=rows).double().unsqueeze(-1)
    return Reference(value, (counts + 1) * FLOAT32_UNIT_ROUNDOFF * magnitude)


@pytest.mark.parametrize("backend", backends("torch", "openai", "triton", "cuda"))
@pytest.mark.parametrize("index_dtype", [torch.int64, torch.int32], ids=["int64", "int32"])
@pytest.mark.parametrize("sizes", SHAPES.values(), ids=SHAPES.keys())
def test_matches_reference(backend, sizes, index_dtype):
    if backend != "cuda" and index_dtype == torch.int32:
        pytest.skip(f"the {backend} backend only indexes with int64")
    arguments = inputs(*sizes, index_dtype=index_dtype)
    output = load_backend(backend).scatter_add(*arguments)
    check_within_bound(output, reference(*arguments), f"{backend} {sizes}")


@pytest.mark.parametrize("backend", backends("torch", "openai", "triton", "cuda"))
def test_repeated_indices_are_summed(backend):
    # sae_lens never selects a latent twice for one token, but the kernel must still add every term.
    indices, values, activations, rows = inputs(64, 32, 640, 50)
    indices[:, 16:] = indices[:, :16]
    output = load_backend(backend).scatter_add(indices, values, activations, rows)
    check_within_bound(output, reference(indices, values, activations, rows), backend)


@pytest.mark.parametrize("backend", backends("torch", "openai", "triton", "cuda"))
def test_every_token_selects_one_row(backend):
    # All 4096 * 32 additions land in row 0, which is the worst case for contention.
    indices, values, activations, rows = inputs(4096, 32, 640, 100)
    indices.zero_()
    output = load_backend(backend).scatter_add(indices, values, activations, rows)
    check_within_bound(output, reference(indices, values, activations, rows), backend)


@requires("cuda")
def test_cuda_deterministic():
    # The CUDA kernel adds the terms of each row in position order, with no atomics. The other
    # backends add atomically, so their results can differ between runs.
    arguments = inputs(*SHAPES["auxk"])
    kernel = load_backend("cuda").scatter_add
    assert torch.equal(kernel(*arguments), kernel(*arguments))


def bad_inputs(case: str) -> tuple:
    indices, values, activations, rows = inputs(8, 16, 640, 100)
    cases = {
        "cpu-tensors": lambda: (indices.cpu(), values.cpu(), activations.cpu(), rows),
        "float64-inputs": lambda: (indices, values, activations.double(), rows),
        "float16-values": lambda: (indices, values.half(), activations, rows),
        "float-indices": lambda: (indices.float(), values, activations, rows),
        "non-contiguous-values": lambda: (indices, torch.randn(16, 8, device="cuda").t(), activations, rows),
        "non-contiguous-inputs": lambda: (indices, values, torch.randn(640, 8, device="cuda").t(), rows),
        "shape-mismatch": lambda: (indices, values[:, :8].contiguous(), activations, rows),
        "token-mismatch": lambda: (indices, values, activations[:4].contiguous(), rows),
        "1d-indices": lambda: (indices.flatten(), values.flatten(), activations, rows),
        "negative-rows": lambda: (indices, values, activations, -1),
    }
    return cases[case]()


@requires("cuda")
@pytest.mark.parametrize(
    "case",
    [
        "cpu-tensors",
        "float64-inputs",
        "float16-values",
        "float-indices",
        "non-contiguous-values",
        "non-contiguous-inputs",
        "shape-mismatch",
        "token-mismatch",
        "1d-indices",
        "negative-rows",
    ],
)
def test_cuda_rejects_bad_inputs(case):
    with pytest.raises(RuntimeError):
        load_backend("cuda").scatter_add(*bad_inputs(case))
