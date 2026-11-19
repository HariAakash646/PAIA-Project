"""
The kernels written in CUDA C++.

The extension is compiled with torch.utils.cpp_extension the first time a kernel is called, and the
build is cached. After editing a file in csrc/, the next call rebuilds it.

The build needs nvcc from a CUDA toolkit with the same major version as torch, which is 12. On ada,
`module load u22/cuda/12.6` provides it. The CUTLASS headers come from the nvidia-cutlass package.
Each GPU architecture has its own build directory, so a build for the 2080 Ti (sm_75) is never loaded
on the 1080 Ti (sm_61).
"""

import functools
import importlib.util
import os
from pathlib import Path

import torch

from fsae.kernels.base import KernelBackend
from fsae.paths import SCRATCH_DIR

SOURCE_DIR = Path(__file__).parent / "csrc"
SOURCES = (
    "bindings.cpp",
    "decode.cu",
    "dot.cu",
    "scatter.cu",
    "chunk.cu",
    "encoder.cu",
    "backward.cu",
)


@functools.cache
def extension():
    from torch.utils.cpp_extension import load

    major, minor = torch.cuda.get_device_capability()
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", f"{major}.{minor}")
    directory = SCRATCH_DIR / "cuda_build" / f"sm_{major}{minor}"
    directory.mkdir(parents=True, exist_ok=True)
    # nvidia-cutlass installs the CUTLASS headers inside the cutlass_library package. Its location is
    # looked up without importing it, because the import loads the CUTLASS Python tools.
    cutlass = Path(importlib.util.find_spec("cutlass_library").submodule_search_locations[0])
    return load(
        name="fused_sae_cuda",
        sources=[str(SOURCE_DIR / name) for name in SOURCES],
        # The -lineinfo flag lets ncu and compute-sanitizer show source lines.
        extra_cuda_cflags=["-O3", "-lineinfo", "--expt-relaxed-constexpr"],
        extra_include_paths=[str(cutlass / "source" / "include")],
        build_directory=str(directory),
        verbose=False,
    )


def sparse_decode(indices: torch.Tensor, values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return extension().sparse_decode(indices, values, weights)


def decode_tiles(indices: torch.Tensor, values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return extension().decode_tiles(indices, values, weights)


def sparse_dot(inputs: torch.Tensor, weights: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    return extension().sparse_dot(inputs, weights, indices)


def scatter_add(indices: torch.Tensor, values: torch.Tensor, inputs: torch.Tensor, rows: int) -> torch.Tensor:
    return extension().scatter_add(indices, values, inputs, rows)


def encode_candidates(
    inputs: torch.Tensor,
    weights: torch.Tensor,
    bias: torch.Tensor,
    scales: torch.Tensor,
    threshold: float,
    capacity: int,
    dead: torch.Tensor | None = None,
    auxiliary_threshold: float = 0.0,
    auxiliary_capacity: int = 0,
) -> tuple[torch.Tensor, ...]:
    mask = dead if dead is not None else torch.empty(0, dtype=torch.bool, device=inputs.device)
    results = extension().encode_candidates(
        inputs, weights, bias, scales, threshold, capacity, mask, auxiliary_threshold, auxiliary_capacity
    )
    return tuple(results) if dead is not None else tuple(results[:3])


def encode_tiles(
    inputs: torch.Tensor,
    weights: torch.Tensor,
    bias: torch.Tensor,
    scales: torch.Tensor,
    keep: int,
    dead: torch.Tensor | None = None,
    auxiliary_keep: int = 0,
) -> tuple[torch.Tensor, ...]:
    mask = dead if dead is not None else torch.empty(0, dtype=torch.bool, device=inputs.device)
    results = extension().encode_tiles(inputs, weights, bias, scales, keep, mask, auxiliary_keep)
    return tuple(results) if dead is not None else tuple(results[:2])


def sort_by_latent(indices: torch.Tensor, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
    return tuple(extension().sort_by_latent(indices, rows))


def order_tensors(order, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns the tensors of an order, or empty ones for the atomic and range strategies, which have none."""
    if order is not None:
        return order
    empty = torch.empty(0, dtype=torch.int32, device=device)
    return empty, empty


def decode_backward(indices, values, gradient, weights, order, strategy):
    positions, starts = order_tensors(order, indices.device)
    return tuple(extension().decode_backward(indices, values, gradient, weights, positions, starts, strategy))


def encode_backward(indices, gradient, inputs, rows, order, strategy):
    positions, starts = order_tensors(order, indices.device)
    return tuple(extension().encode_backward(indices, gradient, inputs, rows, positions, starts, strategy))


BACKEND = KernelBackend(
    "cuda",
    sparse_decode,
    sparse_dot,
    scatter_add,
    encode_candidates,
    sort_by_latent,
    decode_backward,
    encode_backward,
    auxiliary_candidates=True,
    encode_tiles=encode_tiles,
)
