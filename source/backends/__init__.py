"""
Kernel backends, loaded by name.

The "torch" backend is in reference.py, the "triton" backend is in triton.py, and the "cuda" backend
is in cuda/. A backend module is imported only when it is loaded, so a machine without Triton or
nvcc can still use the other backends.
"""

import importlib

import torch

from source.backends.base import KernelBackend

BACKEND_NAMES = ("torch", "triton", "cuda")
MODULES = {
    "torch": "source.backends.reference",
    "triton": "source.backends.triton",
    "cuda": "source.backends.cuda",
}


def load_backend(name: str) -> KernelBackend:
    return importlib.import_module(MODULES[name]).BACKEND


def unavailable_reason(name: str) -> str | None:
    """Returns why the backend cannot run on the current GPU, or None if it can."""
    if not torch.cuda.is_available():
        return "no CUDA device"
    if name == "triton" and torch.cuda.get_device_capability() < (7, 0):
        return "Triton needs compute capability 7.0 or newer"
    return None


__all__ = ["BACKEND_NAMES", "KernelBackend", "load_backend", "unavailable_reason"]
