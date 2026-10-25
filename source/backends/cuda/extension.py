"""Build the shared extension lazily so importing a backend does not require a CUDA toolkit."""

import functools
import os
from pathlib import Path

import torch

from source.paths import SCRATCH_DIR

SOURCE_DIR = Path(__file__).parent / "csrc"


@functools.cache
def extension():
    from torch.utils.cpp_extension import load

    major, minor = torch.cuda.get_device_capability()
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", f"{major}.{minor}")
    directory = SCRATCH_DIR / "cuda_build" / f"sm_{major}{minor}"
    directory.mkdir(parents=True, exist_ok=True)
    return load(
        name="fused_sae_cuda",
        sources=[
            str(SOURCE_DIR / "bindings.cpp"),
            str(SOURCE_DIR / "sparse_decode.cu"),
            str(SOURCE_DIR / "ops" / "sparse_dot.cpp"),
            str(SOURCE_DIR / "kernels" / "sparse_dot.cu"),
        ],
        extra_include_paths=[str(SOURCE_DIR / "include")],
        # Source locations make memory errors traceable under compute-sanitizer.
        extra_cuda_cflags=["-O3", "-lineinfo"],
        extra_cflags=["-O3"],
        build_directory=str(directory),
        verbose=False,
    )
