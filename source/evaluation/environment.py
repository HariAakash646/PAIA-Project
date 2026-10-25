"""
The hardware and software that a result was measured on.

Section 8.1 of the proposal requires every result to record the GPU and the versions of the driver,
CUDA, nvcc, PyTorch and Triton.
"""

import importlib.metadata
import os
import platform
import re
import subprocess
from dataclasses import asdict, dataclass
from datetime import UTC, datetime

import torch

from source.paths import REPO_ROOT


@dataclass(frozen=True)
class Environment:
    timestamp: str
    hostname: str
    slurm_job_id: str | None
    git_commit: str | None
    git_dirty: bool | None
    gpu: str
    compute_capability: str
    gpu_memory_gib: float
    peak_bandwidth_gbs: float
    driver: str | None
    cuda_runtime: str | None
    nvcc: str | None
    python: str
    torch: str
    triton: str | None
    sae_lens: str | None

    def as_dict(self) -> dict:
        return asdict(self)

    def __str__(self) -> str:
        return "\n".join(f"{key:<20} {value}" for key, value in asdict(self).items())


def peak_bandwidth_gbs(device: int = 0) -> float:
    """
    Returns the theoretical memory bandwidth in GB/s.

    The bandwidth is the memory clock times the bus width. GDDR memory transfers data twice per clock.
    """
    properties = torch.cuda.get_device_properties(device)
    clock_hz = properties.memory_clock_rate * 1e3
    bus_bytes = properties.memory_bus_width / 8
    return 2 * clock_hz * bus_bytes / 1e9


def collect_environment(device: int = 0) -> Environment:
    properties = torch.cuda.get_device_properties(device)
    commit, dirty = git_state()
    return Environment(
        timestamp=datetime.now(UTC).isoformat(timespec="seconds"),
        hostname=platform.node(),
        slurm_job_id=os.environ.get("SLURM_JOB_ID"),
        git_commit=commit,
        git_dirty=dirty,
        gpu=properties.name,
        compute_capability=f"{properties.major}.{properties.minor}",
        gpu_memory_gib=round(properties.total_memory / 2**30, 2),
        peak_bandwidth_gbs=round(peak_bandwidth_gbs(device), 1),
        driver=driver_version(f"GPU-{properties.uuid}"),
        cuda_runtime=torch.version.cuda,
        nvcc=nvcc_version(),
        python=platform.python_version(),
        torch=torch.__version__,
        triton=package_version("triton"),
        sae_lens=package_version("sae-lens"),
    )


def run(command: list[str]) -> str | None:
    """Returns the standard output of a command, or None if the command fails."""
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip()


def git_state() -> tuple[str | None, bool | None]:
    """Returns the current commit and whether the working tree has uncommitted changes."""
    commit = run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"])
    status = run(["git", "-C", str(REPO_ROOT), "status", "--porcelain"])
    return commit, None if status is None else bool(status)


def driver_version(uuid: str) -> str | None:
    return run(["nvidia-smi", "-i", uuid, "--query-gpu=driver_version", "--format=csv,noheader"])


def nvcc_version() -> str | None:
    from torch.utils.cpp_extension import CUDA_HOME

    if CUDA_HOME is None:
        return None
    output = run([os.path.join(CUDA_HOME, "bin", "nvcc"), "--version"])
    match = re.search(r"release (\S+),", output or "")
    return match.group(1) if match else None


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None
