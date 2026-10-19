"""
The three kernels written in Triton.

Triton needs compute capability 7.0 or newer, so this backend does not run on Pascal GPUs such as the
GTX 1080 Ti.

Each Triton program handles one token. The kernels index the weight matrix as a flat array, so the
element in row r and column c is at weights + r * width + c. Row numbers are cast to int64 before
this multiplication so that it cannot overflow.
"""

import torch
import triton
import triton.language as tl

from source.backends.base import KernelBackend

LATENT_BLOCK = 16  # Selected latents that a program processes in one loop step.
COLUMN_BLOCK = 128  # Columns of the weight matrix that a program processes at once.


@triton.jit
def sparse_decode_kernel(
    indices, values, weights, output, selected, width, LATENT_BLOCK: tl.constexpr, COLUMN_BLOCK: tl.constexpr
):
    # The program computes one block of columns of output[token].
    token = tl.program_id(0)
    columns = tl.program_id(1) * COLUMN_BLOCK + tl.arange(0, COLUMN_BLOCK)
    column_mask = columns < width
    total = tl.zeros((COLUMN_BLOCK,), dtype=tl.float32)
    for start in range(0, selected, LATENT_BLOCK):
        positions = start + tl.arange(0, LATENT_BLOCK)
        latent_mask = positions < selected
        rows = tl.load(indices + token * selected + positions, mask=latent_mask, other=0).to(tl.int64)
        scales = tl.load(values + token * selected + positions, mask=latent_mask, other=0.0)
        block = tl.load(
            weights + rows[:, None] * width + columns[None, :],
            mask=latent_mask[:, None] & column_mask[None, :],
            other=0.0,
        )
        total += tl.sum(block * scales[:, None], axis=0)
    tl.store(output + token * width + columns, total, mask=column_mask)


@triton.jit
def sparse_dot_kernel(
    inputs, weights, indices, output, selected, width, LATENT_BLOCK: tl.constexpr, COLUMN_BLOCK: tl.constexpr
):
    # The program computes one block of the dot products of one token, and loops over the columns.
    token = tl.program_id(0)
    positions = tl.program_id(1) * LATENT_BLOCK + tl.arange(0, LATENT_BLOCK)
    latent_mask = positions < selected
    rows = tl.load(indices + token * selected + positions, mask=latent_mask, other=0).to(tl.int64)
    total = tl.zeros((LATENT_BLOCK,), dtype=tl.float32)
    for start in range(0, width, COLUMN_BLOCK):
        columns = start + tl.arange(0, COLUMN_BLOCK)
        column_mask = columns < width
        row = tl.load(inputs + token * width + columns, mask=column_mask, other=0.0)
        block = tl.load(
            weights + rows[:, None] * width + columns[None, :],
            mask=latent_mask[:, None] & column_mask[None, :],
            other=0.0,
        )
        total += tl.sum(block * row[None, :], axis=1)
    tl.store(output + token * selected + positions, total, mask=latent_mask)


@triton.jit
def scatter_add_kernel(
    indices, values, inputs, output, selected, width, LATENT_BLOCK: tl.constexpr, COLUMN_BLOCK: tl.constexpr
):
    # The program adds one block of columns of inputs[token] into every selected row of the output.
    # Different tokens can select the same row, so the additions are atomic.
    token = tl.program_id(0)
    columns = tl.program_id(1) * COLUMN_BLOCK + tl.arange(0, COLUMN_BLOCK)
    column_mask = columns < width
    row = tl.load(inputs + token * width + columns, mask=column_mask, other=0.0)
    for start in range(0, selected, LATENT_BLOCK):
        positions = start + tl.arange(0, LATENT_BLOCK)
        latent_mask = positions < selected
        rows = tl.load(indices + token * selected + positions, mask=latent_mask, other=0).to(tl.int64)
        scales = tl.load(values + token * selected + positions, mask=latent_mask, other=0.0)
        tl.atomic_add(
            output + rows[:, None] * width + columns[None, :],
            scales[:, None] * row[None, :],
            mask=latent_mask[:, None] & column_mask[None, :],
        )


def sparse_decode(indices: torch.Tensor, values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    tokens, selected = indices.shape
    width = weights.shape[1]
    output = torch.empty(tokens, width, device=weights.device, dtype=torch.float32)
    grid = (tokens, triton.cdiv(width, COLUMN_BLOCK))
    sparse_decode_kernel[grid](
        indices.contiguous(),
        values.contiguous(),
        weights.contiguous(),
        output,
        selected,
        width,
        LATENT_BLOCK=LATENT_BLOCK,
        COLUMN_BLOCK=COLUMN_BLOCK,
    )
    return output


def sparse_dot(inputs: torch.Tensor, weights: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    tokens, selected = indices.shape
    width = weights.shape[1]
    output = torch.empty(tokens, selected, device=weights.device, dtype=torch.float32)
    grid = (tokens, triton.cdiv(selected, LATENT_BLOCK))
    sparse_dot_kernel[grid](
        inputs.contiguous(),
        weights.contiguous(),
        indices.contiguous(),
        output,
        selected,
        width,
        LATENT_BLOCK=LATENT_BLOCK,
        COLUMN_BLOCK=COLUMN_BLOCK,
    )
    return output


def scatter_add(indices: torch.Tensor, values: torch.Tensor, inputs: torch.Tensor, rows: int) -> torch.Tensor:
    tokens, selected = indices.shape
    width = inputs.shape[1]
    output = torch.zeros(rows, width, device=inputs.device, dtype=torch.float32)
    grid = (tokens, triton.cdiv(width, COLUMN_BLOCK))
    scatter_add_kernel[grid](
        indices.contiguous(),
        values.contiguous(),
        inputs.contiguous(),
        output,
        selected,
        width,
        LATENT_BLOCK=LATENT_BLOCK,
        COLUMN_BLOCK=COLUMN_BLOCK,
    )
    return output


BACKEND = KernelBackend("triton", sparse_decode, sparse_dot, scatter_add)
