# CUDA kernels for sae_lens's TopK SAE. Compiled on first import (needs `pip install ninja`),
# then cached, so editing a .cu file and rerunning is enough to rebuild.

import importlib.util
import os

# torch's CUDA is 13.0 but /usr/local/cuda is 12.4, and a major-version mismatch refuses to build.
# Default to the CUDA 13 toolkit that pip installed alongside torch (nvidia/cu13).
if "CUDA_HOME" not in os.environ:
    _spec = importlib.util.find_spec("nvidia.cu13")
    if _spec is not None:
        os.environ["CUDA_HOME"] = list(_spec.submodule_search_locations)[0]

import torch
from torch.utils.cpp_extension import load

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD_DIR = os.path.join(HERE, "..", "scratch", "cuda_build")   # gitignored, like every other generated file
os.makedirs(BUILD_DIR, exist_ok=True)

_ext = load(
    name="sae_cuda_kernels",
    sources=[os.path.join(HERE, "csrc", "sparse_decode.cu")],
    extra_cuda_cflags=["-O3", "-lineinfo"],   # -lineinfo lets ncu / compute-sanitizer point at source lines
    build_directory=BUILD_DIR,
    verbose=False,
)


def sparse_decode(idx, vals, W):
    """out[b] = sum_j vals[b, j] * W[idx[b, j]]  ->  (B, D) float32"""
    return _ext.sparse_decode(idx, vals, W)
