"""
The kernels written in Triton.

Triton needs compute capability 7.0 or newer, so this backend does not run on Pascal GPUs such as the
GTX 1080 Ti.

Each program of sparse_decode, sparse_dot and scatter_add handles one token. The fused decoder
backward (decode_backward) and the fused encoder backward (encode_backward) walk the selections in
the order of sort_by_latent, and each of their programs handles one latent. The kernels index the
weight matrix as a flat array, so the element in row r and column c is at weights + r * width + c.
Row numbers are cast to int64 before this multiplication so that it cannot overflow.
"""

import torch
import triton
import triton.language as tl

from fsae.kernels.base import KernelBackend

LATENT_BLOCK = 16  # A program processes this many selected latents in one loop step.
COLUMN_BLOCK = 128  # A program processes this many columns of the weight matrix at once.
TOKEN_TILE = 64  # An encode_candidates program computes this many tokens.
LATENT_TILE = 128  # An encode_candidates program computes this many latents.
DEPTH = 32  # One step of the encode_candidates product reads this many input columns.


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


@triton.jit
def encode_candidates_kernel(
    inputs,
    weights,
    bias,
    scales,
    values,
    indices,
    counts,
    tokens,
    width,
    latents,
    threshold,
    capacity,
    TOKEN_TILE: tl.constexpr,
    LATENT_TILE: tl.constexpr,
    DEPTH: tl.constexpr,
):
    # The program computes one tile of the pre-activations and keeps the ones above the threshold.
    # Neighbouring programs take neighbouring token tiles of the same latent tile.
    rows = tl.program_id(0) * TOKEN_TILE + tl.arange(0, TOKEN_TILE)
    columns = tl.program_id(1) * LATENT_TILE + tl.arange(0, LATENT_TILE)
    row_mask = rows < tokens
    column_mask = columns < latents
    total = tl.zeros((TOKEN_TILE, LATENT_TILE), dtype=tl.float32)
    for start in range(0, width, DEPTH):
        depths = start + tl.arange(0, DEPTH)
        depth_mask = depths < width
        left = tl.load(
            inputs + rows[:, None].to(tl.int64) * width + depths[None, :],
            mask=row_mask[:, None] & depth_mask[None, :],
            other=0.0,
        )
        right = tl.load(
            weights + depths[:, None].to(tl.int64) * latents + columns[None, :],
            mask=depth_mask[:, None] & column_mask[None, :],
            other=0.0,
        )
        # The default precision rounds the operands to TF32, which can change which latents are kept.
        total += tl.dot(left, right, input_precision="ieee")
    total += tl.load(bias + columns, mask=column_mask, other=0.0)[None, :]
    total *= tl.load(scales + columns, mask=column_mask, other=0.0)[None, :]

    kept = (total > threshold) & row_mask[:, None] & column_mask[None, :]
    flags = kept.to(tl.int32)
    # One atomic addition per token reserves room for the kept values of this tile. Each kept value
    # then goes to the reserved position plus the number of kept values to its left.
    base = tl.atomic_add(counts + rows, tl.sum(flags, axis=1), mask=row_mask)
    slots = base[:, None] + tl.cumsum(flags, axis=1) - 1
    store_mask = kept & (slots < capacity)
    positions = rows[:, None].to(tl.int64) * capacity + slots
    tl.store(values + positions, total, mask=store_mask)
    tl.store(indices + positions, columns[None, :] + tl.zeros_like(slots), mask=store_mask)


@triton.jit
def decode_backward_kernel(
    positions,
    starts,
    values,
    gradient,
    weights,
    values_gradient,
    weights_gradient,
    selected,
    width,
    LATENT_BLOCK: tl.constexpr,
    COLUMN_BLOCK: tl.constexpr,
):
    # The program handles latent `row`. For each block of columns it reads that part of the weight row
    # once, then walks the latent's selections. It adds value * gradient into the weight gradient, and
    # adds the dot product of the gradient with the weight row into each selection's value gradient.
    # Only this program writes those value gradients, so it adds into them without atomics.
    row = tl.program_id(0).to(tl.int64)
    begin = tl.load(starts + row)
    end = tl.load(starts + row + 1)
    for column_start in range(0, width, COLUMN_BLOCK):
        columns = column_start + tl.arange(0, COLUMN_BLOCK)
        column_mask = columns < width
        weight = tl.load(weights + row * width + columns, mask=column_mask, other=0.0)
        total = tl.zeros((COLUMN_BLOCK,), dtype=tl.float32)
        for start in range(begin, end, LATENT_BLOCK):
            offsets = start + tl.arange(0, LATENT_BLOCK)
            latent_mask = offsets < end
            position = tl.load(positions + offsets, mask=latent_mask, other=0)
            tokens = (position // selected).to(tl.int64)
            scale = tl.load(values + position, mask=latent_mask, other=0.0)
            block = tl.load(
                gradient + tokens[:, None] * width + columns[None, :],
                mask=latent_mask[:, None] & column_mask[None, :],
                other=0.0,
            )
            total += tl.sum(block * scale[:, None], axis=0)
            dots = tl.sum(block * weight[None, :], axis=1)
            earlier = tl.load(values_gradient + position, mask=latent_mask, other=0.0)
            tl.store(values_gradient + position, earlier + dots, mask=latent_mask)
        tl.store(weights_gradient + row * width + columns, total, mask=column_mask)


@triton.jit
def encode_backward_kernel(
    positions,
    starts,
    gradient,
    inputs,
    weights_gradient,
    bias_gradient,
    selected,
    width,
    LATENT_BLOCK: tl.constexpr,
    COLUMN_BLOCK: tl.constexpr,
):
    # The program handles latent `row`. It adds gradient * inputs[token] over the latent's selections
    # into the weight gradient, and the gradient entries into the bias gradient.
    row = tl.program_id(0).to(tl.int64)
    begin = tl.load(starts + row)
    end = tl.load(starts + row + 1)
    bias = tl.zeros((LATENT_BLOCK,), dtype=tl.float32)
    for column_start in range(0, width, COLUMN_BLOCK):
        columns = column_start + tl.arange(0, COLUMN_BLOCK)
        column_mask = columns < width
        total = tl.zeros((COLUMN_BLOCK,), dtype=tl.float32)
        for start in range(begin, end, LATENT_BLOCK):
            offsets = start + tl.arange(0, LATENT_BLOCK)
            latent_mask = offsets < end
            position = tl.load(positions + offsets, mask=latent_mask, other=0)
            tokens = (position // selected).to(tl.int64)
            scale = tl.load(gradient + position, mask=latent_mask, other=0.0)
            block = tl.load(
                inputs + tokens[:, None] * width + columns[None, :],
                mask=latent_mask[:, None] & column_mask[None, :],
                other=0.0,
            )
            total += tl.sum(block * scale[:, None], axis=0)
            if column_start == 0:
                bias += scale
        tl.store(weights_gradient + row * width + columns, total, mask=column_mask)
    tl.store(bias_gradient + row, tl.sum(bias, axis=0))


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


def encode_candidates(
    inputs: torch.Tensor,
    weights: torch.Tensor,
    bias: torch.Tensor,
    scales: torch.Tensor,
    threshold: float,
    capacity: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tokens, width = inputs.shape
    latents = weights.shape[1]
    values = torch.full((tokens, capacity), float("-inf"), device=inputs.device, dtype=torch.float32)
    indices = torch.zeros(tokens, capacity, device=inputs.device, dtype=torch.int32)
    counts = torch.zeros(tokens, device=inputs.device, dtype=torch.int32)
    grid = (triton.cdiv(tokens, TOKEN_TILE), triton.cdiv(latents, LATENT_TILE))
    encode_candidates_kernel[grid](
        inputs.contiguous(),
        weights.contiguous(),
        bias.contiguous(),
        scales.contiguous(),
        values,
        indices,
        counts,
        tokens,
        width,
        latents,
        threshold,
        capacity,
        TOKEN_TILE=TOKEN_TILE,
        LATENT_TILE=LATENT_TILE,
        DEPTH=DEPTH,
    )
    return values, indices, counts


def sort_by_latent(indices: torch.Tensor, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
    # torch's stable sort keeps the selections of a latent in position order, as CUB's radix sort
    # does in the CUDA backend.
    latents, positions = indices.flatten().sort(stable=True)
    starts = torch.searchsorted(latents, torch.arange(rows + 1, device=indices.device, dtype=latents.dtype))
    return positions.to(torch.int32), starts.to(torch.int32)


def check_strategy(order, strategy: str):
    if strategy != "sort":
        raise ValueError(f"the Triton backward kernels only have the sort strategy, not {strategy}")
    if order is None:
        raise ValueError("the sort strategy needs the order of sort_by_latent")


def decode_backward(indices, values, gradient, weights, order, strategy):
    check_strategy(order, strategy)
    positions, starts = order
    rows, width = weights.shape
    values_gradient = torch.zeros(indices.shape, device=weights.device, dtype=torch.float32)
    weights_gradient = torch.empty_like(weights)
    if rows == 0 or width == 0:
        return values_gradient, weights_gradient
    decode_backward_kernel[(rows,)](
        positions,
        starts,
        values.contiguous(),
        gradient.contiguous(),
        weights.contiguous(),
        values_gradient,
        weights_gradient,
        indices.shape[1],
        width,
        LATENT_BLOCK=LATENT_BLOCK,
        COLUMN_BLOCK=COLUMN_BLOCK,
    )
    return values_gradient, weights_gradient


def encode_backward(indices, gradient, inputs, rows, order, strategy):
    check_strategy(order, strategy)
    positions, starts = order
    width = inputs.shape[1]
    weights_gradient = torch.empty(rows, width, device=inputs.device, dtype=torch.float32)
    bias_gradient = torch.empty(rows, device=inputs.device, dtype=torch.float32)
    if rows == 0:
        return weights_gradient, bias_gradient
    encode_backward_kernel[(rows,)](
        positions,
        starts,
        gradient.contiguous(),
        inputs.contiguous(),
        weights_gradient,
        bias_gradient,
        indices.shape[1],
        width,
        LATENT_BLOCK=LATENT_BLOCK,
        COLUMN_BLOCK=COLUMN_BLOCK,
    )
    return weights_gradient, bias_gradient


BACKEND = KernelBackend(
    "triton",
    sparse_decode,
    sparse_dot,
    scatter_add,
    encode_candidates,
    sort_by_latent,
    decode_backward,
    encode_backward,
)
