"""
Kernel backends, loaded by name.

The "triton" backend is in triton.py and the "cuda" backend is in cuda/. The "torch" and "openai"
backends are in base/. A backend module is imported only when it is loaded, so a machine
without Triton or nvcc can still use the other backends.
"""

import dataclasses
import importlib

import torch

from fsae.kernels.base import KernelBackend

BACKEND_NAMES = ("torch", "openai", "triton", "cuda")
MODULES = {
    "torch": "base.gather",
    "openai": "base.openai",
    "triton": "fsae.kernels.triton",
    "cuda": "fsae.kernels.cuda",
}

# A backend name with this suffix runs that backend without its fused kernels, as in "cuda-separate".
# The step then uses the dense encoder product, torch.topk, and separate kernels for each gradient.
SEPARATE = "-separate"
SEPARATE_NAMES = tuple(name + SEPARATE for name in ("triton", "cuda"))
# A backend name with one of these suffixes runs the CUDA backward kernels with another accumulation
# strategy, as in "cuda-chunk", "cuda-atomic" and "cuda-range".
STRATEGY_SUFFIXES = {"-chunk": "chunk", "-atomic": "atomic", "-range": "range"}
STRATEGY_NAMES = tuple("cuda" + suffix for suffix in STRATEGY_SUFFIXES)
# A backend name with this suffix selects the top k with the threshold of encode_candidates instead
# of the per-tile selection of encode_tiles, as in "cuda-threshold".
THRESHOLD = "-threshold"
# A backend name with this suffix runs sparse_decode as the shared-row decoder, decode_tiles, as in
# "cuda-tiled". It sorts the selections of each tile of 16 tokens by latent and reads each distinct
# weight row once per tile.
TILED = "-tiled"
VARIANT_NAMES = SEPARATE_NAMES + STRATEGY_NAMES + ("cuda" + THRESHOLD, "cuda" + TILED)

# These backends and implementations run Triton kernels.
TRITON_NAMES = ("openai", "triton", "sparsify")


def load_backend(name: str) -> KernelBackend:
    """Returns the backend of a name in BACKEND_NAMES or VARIANT_NAMES."""
    if name.endswith(SEPARATE):
        backend = load_backend(name.removesuffix(SEPARATE))
        fused = ("encode_candidates", "encode_tiles", "sort_by_latent", "decode_backward", "encode_backward")
        return dataclasses.replace(backend, name=name, **dict.fromkeys(fused))
    if name.endswith(TILED):
        backend = load_backend(name.removesuffix(TILED))
        tiled = importlib.import_module(MODULES["cuda"]).decode_tiles
        return dataclasses.replace(backend, name=name, sparse_decode=tiled)
    if name.endswith(THRESHOLD):
        return dataclasses.replace(load_backend(name.removesuffix(THRESHOLD)), name=name, encode_tiles=None)
    for suffix, strategy in STRATEGY_SUFFIXES.items():
        if name.endswith(suffix):
            return dataclasses.replace(load_backend(name.removesuffix(suffix)), name=name, strategy=strategy)
    return importlib.import_module(MODULES[name]).BACKEND


def unavailable_reason(name: str) -> str | None:
    """Returns why the backend or implementation cannot run on the current GPU, or None if it can."""
    if not torch.cuda.is_available():
        return "no CUDA device"
    if name.removesuffix(SEPARATE) in TRITON_NAMES and torch.cuda.get_device_capability() < (7, 0):
        return "Triton needs compute capability 7.0 or newer"
    return None


__all__ = [
    "BACKEND_NAMES",
    "SEPARATE",
    "SEPARATE_NAMES",
    "STRATEGY_NAMES",
    "TILED",
    "VARIANT_NAMES",
    "KernelBackend",
    "load_backend",
    "unavailable_reason",
]
