"""
Tests sparse_decode on every backend against the float64 reference.

To check memory accesses as well, run
compute-sanitizer --tool memcheck uv run pytest test/decode.py
"""

import pytest
import torch

from fsae.checks.reference import (
    Reference,
    check_within_bound,
    sparse_decode_inputs,
    sparse_decode_reference,
    zipf_indices,
)
from fsae.configs import SAEShape
from fsae.kernels import load_backend
from support import backends, requires

pytestmark = pytest.mark.gpu

# Each shape is (tokens, selected latents per token, d_in, d_sae).
SHAPES = {
    "training": (4096, 64, 640, 16_384),
    # The AuxK loss selects d_in / 2 = 320 latents per token.
    "auxk": (4096, 320, 640, 16_384),
    "wide": (37, 320, 640, 65_536),
    "smallest": (1, 1, 640, 16_384),
    # No size is a multiple of the block size.
    "unaligned": (3, 17, 641, 1_000),
    # The CUDA kernel picks its slice width from the number of latents and the L2 size, so the shapes
    # cover several numbers of latents.
    "4k-latents": (64, 64, 640, 4_096),
    # With d_in = 1, one thread per block does any work.
    "d1": (5, 64, 1, 10),
    # With no selected latents, the output is all zeros.
    "k0": (7, 0, 640, 100),
    "b0": (0, 64, 640, 100),
}


def inputs(tokens, selected, width, latents, index_dtype=torch.int64):
    shape = SAEShape("test", d_in=width, d_sae=latents, k=selected, batch=tokens)
    return sparse_decode_inputs(shape, index_dtype)


@pytest.mark.parametrize("backend", backends("torch", "openai", "triton", "cuda", "cuda-tiled"))
@pytest.mark.parametrize("index_dtype", [torch.int64, torch.int32], ids=["int64", "int32"])
@pytest.mark.parametrize("sizes", SHAPES.values(), ids=SHAPES.keys())
def test_matches_reference(backend, sizes, index_dtype):
    if backend in ("torch", "openai") and index_dtype == torch.int32:
        pytest.skip(f"the {backend} backend only indexes with int64")
    if backend == "openai" and sizes == SHAPES["k0"]:
        pytest.skip("the OpenAI kernel does not compile for k = 0, because Triton rejects an empty arange")
    indices, values, weights = inputs(*sizes, index_dtype=index_dtype)
    output = load_backend(backend).sparse_decode(indices, values, weights)
    check_within_bound(output, sparse_decode_reference(indices, values, weights), f"{backend} {sizes}")


@pytest.mark.parametrize("backend", backends("torch", "openai", "triton", "cuda", "cuda-tiled"))
def test_misaligned_weights(backend):
    # A weight matrix that starts 4 bytes into its storage cannot be read with float4 loads, so the
    # CUDA kernel must fall back to scalar loads.
    indices, values, weights = inputs(64, 32, 640, 100)
    weights = torch.cat([weights.new_zeros(1), weights.flatten()])[1:].view(weights.shape)
    assert weights.is_contiguous() and weights.data_ptr() % 16 != 0
    output = load_backend(backend).sparse_decode(indices, values, weights)
    check_within_bound(output, sparse_decode_reference(indices, values, weights), backend)


@pytest.mark.parametrize("backend", backends("torch", "openai", "triton", "cuda", "cuda-tiled"))
def test_repeated_indices_are_summed(backend):
    # sae_lens never selects a latent twice for one token, but the kernel must still add every term.
    indices, values, weights = inputs(64, 32, 640, 50)
    indices[:, 16:] = indices[:, :16]
    output = load_backend(backend).sparse_decode(indices, values, weights)
    check_within_bound(output, sparse_decode_reference(indices, values, weights), backend)


@pytest.mark.parametrize("backend", backends("openai", "triton", "cuda", "cuda-tiled"))
def test_deterministic(backend):
    indices, values, weights = inputs(*SHAPES["training"])
    kernel = load_backend(backend).sparse_decode
    assert torch.equal(kernel(indices, values, weights), kernel(indices, values, weights))


@requires("cuda")
@requires("triton")
@pytest.mark.parametrize("selected", [64, 320])
def test_cuda_matches_triton(selected):
    indices, values, weights = inputs(4096, selected, 640, 16_384)
    bound = sparse_decode_reference(indices, values, weights).bound
    # Each output lies within `bound` of the exact result, so the two differ by at most twice the bound.
    triton = load_backend("triton").sparse_decode(indices, values, weights)
    cuda = load_backend("cuda").sparse_decode(indices, values, weights)
    check_within_bound(cuda, Reference(triton.double(), 2 * bound), f"cuda against triton, k = {selected}")


def bad_inputs(case: str) -> tuple:
    indices, values, weights = inputs(8, 16, 640, 100)
    cases = {
        "cpu-tensors": lambda: (indices.cpu(), values.cpu(), weights.cpu()),
        "float64-weights": lambda: (indices, values, weights.double()),
        "float16-values": lambda: (indices, values.half(), weights),
        "float-indices": lambda: (indices.float(), values, weights),
        "non-contiguous-values": lambda: (indices, torch.randn(16, 8, device="cuda").t(), weights),
        "non-contiguous-weights": lambda: (indices, values, torch.randn(640, 100, device="cuda").t()),
        "shape-mismatch": lambda: (indices, values[:, :8].contiguous(), weights),
        "1d-indices": lambda: (indices.flatten(), values.flatten(), weights),
    }
    return cases[case]()


@requires("cuda")
@pytest.mark.parametrize(
    "case",
    [
        "cpu-tensors",
        "float64-weights",
        "float16-values",
        "float-indices",
        "non-contiguous-values",
        "non-contiguous-weights",
        "shape-mismatch",
        "1d-indices",
    ],
)
@pytest.mark.parametrize("backend", ["cuda", "cuda-tiled"])
def test_cuda_rejects_bad_inputs(case, backend):
    with pytest.raises(RuntimeError):
        load_backend(backend).sparse_decode(*bad_inputs(case))


@requires("cuda")
@pytest.mark.parametrize("selected", [32, 64])
def test_tiled_matches_reference_on_zipf_indices(selected):
    # With Zipf indices most tokens of a tile select the same few latents, so a tile has long runs of
    # one latent after the sort.
    _, values, weights = inputs(4096, selected, 1024, 32_768)
    indices = zipf_indices(4096, selected, 32_768, torch.Generator(device="cuda").manual_seed(0))
    output = load_backend("cuda-tiled").sparse_decode(indices, values, weights)
    check_within_bound(output, sparse_decode_reference(indices, values, weights), f"zipf k = {selected}")
