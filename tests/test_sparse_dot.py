"""Validate the CUDA primitive independently of scatter_add and of full SAE training."""

import pytest
import torch

from source.backends import load_backend
from source.backends.cuda import extension
from source.configs import SAEShape
from source.evaluation.sparse_dot_correctness import (
    check_sparse_dot,
    sparse_dot_inputs,
    sparse_dot_reference,
)
from support import requires

pytestmark = pytest.mark.gpu

SHAPES = {
    "training": (4096, 64, 640, 16_384),
    "auxk": (37, 320, 640, 16_384),
    "width1024": (19, 32, 1024, 32_768),
    "width1152": (19, 32, 1152, 36_864),
    "width2048-auxk": (7, 1024, 2048, 32_768),
    "unaligned": (3, 17, 641, 1000),
    # The kernel picks its slice width from the number of latents and the L2 size, so the shapes cover
    # several numbers of latents.
    "4k-latents": (64, 64, 640, 4096),
    "smallest": (1, 1, 1, 1),
    "short-width": (5, 7, 13, 10),
    "k0": (7, 0, 640, 100),
    "b0": (0, 17, 640, 100),
    "d0": (3, 7, 0, 10),
}


def inputs(sizes=(8, 17, 641, 100), index_dtype=torch.int64, device="cuda"):
    batch, selected, width, latents = sizes
    shape = SAEShape("test", d_in=width, d_sae=latents, k=selected, batch=batch)
    return sparse_dot_inputs(shape, index_dtype=index_dtype, device=device)


@pytest.mark.parametrize("sizes", SHAPES.values(), ids=SHAPES.keys())
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64], ids=["int32", "int64"])
def test_cuda_matches_reference(sizes, index_dtype):
    arguments = inputs(sizes, index_dtype)
    output = load_backend("cuda").sparse_dot(*arguments)
    check_sparse_dot(output, sparse_dot_reference(*arguments), f"cuda {sizes}")
    assert output.is_contiguous()
    assert output.device == arguments[0].device


def test_repeated_indices_preserve_output_positions():
    x, weights, indices = inputs()
    indices[:, 1::2] = indices[:, :1]
    output = load_backend("cuda").sparse_dot(x, weights, indices)
    check_sparse_dot(output, sparse_dot_reference(x, weights, indices), "repeated indices")
    assert torch.equal(output[:, 1::2], output[:, :1].expand(-1, indices[:, 1::2].shape[1]))


@pytest.mark.parametrize("operand", ["inputs", "weights"])
def test_misaligned_operands(operand):
    # A matrix that starts 4 bytes into its storage cannot be read with float4 loads, so the kernel
    # must fall back to scalar loads.
    x, weights, indices = inputs((64, 64, 640, 100))
    shifted = {"inputs": x, "weights": weights}[operand]
    shifted = torch.cat([shifted.new_zeros(1), shifted.flatten()])[1:].view(shifted.shape)
    assert shifted.is_contiguous() and shifted.data_ptr() % 16 != 0
    if operand == "inputs":
        x = shifted
    else:
        weights = shifted
    output = load_backend("cuda").sparse_dot(x, weights, indices)
    check_sparse_dot(output, sparse_dot_reference(x, weights, indices), f"misaligned {operand}")


def test_deterministic():
    arguments = inputs()
    kernel = load_backend("cuda").sparse_dot
    assert torch.equal(kernel(*arguments), kernel(*arguments))


@requires("triton")
def test_cuda_and_triton_match_reference():
    arguments = inputs((37, 320, 640, 16_384))
    reference = sparse_dot_reference(*arguments)
    for name in ("cuda", "triton"):
        check_sparse_dot(load_backend(name).sparse_dot(*arguments), reference, name)


def test_encoder_forward_selected_values():
    from source.sae.autograd import SparseEncode

    x, weights, indices = inputs()
    bias = torch.linspace(-1, 1, weights.shape[0], device=x.device)
    output = SparseEncode.apply(load_backend("cuda"), x, weights, bias, indices)
    expected = (x.double() @ weights.double().T).gather(1, indices) + bias[indices].double()
    # This exercises the actual bias addition at the call site, beyond the primitive's reduction.
    torch.testing.assert_close(output.double(), expected, atol=2e-5, rtol=1e-4)


def test_decoder_backward_selected_gradients():
    from source.sae.autograd import SparseDecode

    gradient, weights, indices = inputs()
    values = torch.ones(indices.shape, device=gradient.device, requires_grad=True)
    decoded = SparseDecode.apply(load_backend("cuda"), indices, values, weights)
    # Frozen weights isolate the sparse_dot branch without supplying a scatter_add implementation.
    decoded.backward(gradient)
    check_sparse_dot(values.grad, sparse_dot_reference(gradient, weights, indices), "decoder backward")


def test_non_default_stream():
    extension()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        arguments = inputs()
        output = load_backend("cuda").sparse_dot(*arguments)
        reference = sparse_dot_reference(*arguments)
    torch.cuda.current_stream().wait_stream(stream)
    check_sparse_dot(output, reference, "non-default stream")


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
def test_device_guard_and_mixed_devices():
    arguments = inputs(device="cuda:1")
    with torch.cuda.device(0):
        output = load_backend("cuda").sparse_dot(*arguments)
        assert output.device.index == 1
        assert torch.cuda.current_device() == 0
        check_sparse_dot(output, sparse_dot_reference(*arguments), "second device")
        with pytest.raises(RuntimeError, match="different devices"):
            load_backend("cuda").sparse_dot(arguments[0].to("cuda:0"), *arguments[1:])


def bad_inputs(case):
    x, weights, indices = inputs()
    cases = {
        "cpu": lambda: (x.cpu(), weights.cpu(), indices.cpu()),
        "float64-inputs": lambda: (x.double(), weights, indices),
        "float16-weights": lambda: (x, weights.half(), indices),
        "float-indices": lambda: (x, weights, indices.float()),
        "noncontiguous-inputs": lambda: (x.T.contiguous().T, weights, indices),
        "noncontiguous-weights": lambda: (x, weights.T.contiguous().T, indices),
        "noncontiguous-indices": lambda: (x, weights, indices.T.contiguous().T),
        "batch-mismatch": lambda: (x[:1], weights, indices),
        "width-mismatch": lambda: (x, weights[:, :1].contiguous(), indices),
        "rank": lambda: (x.flatten(), weights, indices),
        "empty-dictionary": lambda: (x, weights[:0], indices),
    }
    return cases[case]()


@pytest.mark.parametrize(
    "case",
    [
        "cpu",
        "float64-inputs",
        "float16-weights",
        "float-indices",
        "noncontiguous-inputs",
        "noncontiguous-weights",
        "noncontiguous-indices",
        "batch-mismatch",
        "width-mismatch",
        "rank",
        "empty-dictionary",
    ],
)
def test_rejects_invalid_metadata(case):
    with pytest.raises(RuntimeError, match="sparse_dot:"):
        load_backend("cuda").sparse_dot(*bad_inputs(case))
