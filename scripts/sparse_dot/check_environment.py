"""Fail early when a runner would otherwise skip every GPU test or fail during compilation."""

import os
import shutil
import subprocess
import sys

import torch
from torch.utils.cpp_extension import CUDA_HOME


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU is visible. Run this script on the RTX 4090 or RTX 2080 Ti machine.")
    if CUDA_HOME is None:
        raise SystemExit("CUDA toolkit not found. Install/load CUDA and set CUDA_HOME if needed.")
    nvcc = os.path.join(CUDA_HOME, "bin", "nvcc")
    if not os.path.isfile(nvcc):
        raise SystemExit(f"CUDA compiler not found: {nvcc}")
    compiler = os.environ.get("CXX", "c++")
    if shutil.which(compiler) is None:
        raise SystemExit(f"Host C++ compiler not found: {compiler}")
    print(f"Python: {sys.version.split()[0]}")
    print(f"PyTorch: {torch.__version__}; CUDA runtime: {torch.version.cuda}")
    print(f"GPU: {torch.cuda.get_device_name()}; capability: {torch.cuda.get_device_capability()}")
    print(f"CUDA_HOME: {CUDA_HOME}; C++ compiler: {compiler}")
    subprocess.run([nvcc, "--version"], check=True)


if __name__ == "__main__":
    main()
