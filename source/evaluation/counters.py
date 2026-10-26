"""
Hardware performance counters of sparse_decode, read with Nsight Compute.

Nsight Compute replays a kernel and reads the GPU's hardware counters while it runs. Among them are
the bytes the kernel reads from and writes to DRAM, which is the GPU's main memory. Unlike the byte
models of the kernel benchmark, this count includes the effect of the L2 cache, so the DRAM bandwidth
from it is the bandwidth the memory system delivered.

Reading the counters needs permission. On ada the driver allows it only for administrators, and
Nsight Compute stops with ERR_NVGPUCTRPERM. Nsight Compute also does not support Pascal GPUs such as
the GTX 1080 Ti. The proposal plans these measurements on an RTX 3070 laptop and a Colab T4.

For each backend and shape, this module starts a child process under `ncu`, or under the binary that
the FSAE_NCU environment variable names. A machine can have another program called ncu on its PATH,
such as the npm-check-updates package of Node.js. The child calls the
kernel twice untraced, so that compilation and caching happen outside the measurement, and once
between cudaProfilerStart and cudaProfilerStop. Nsight Compute measures every kernel in that range.
The gather backend runs more than one kernel per call, and their counters are added up.

Nsight Compute flushes the L2 cache before each kernel by default, so every kernel starts with a cold
cache. In a training step, the kernels that run in between evict most of the cache too.
"""

import csv
import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import torch

from source.backends import load_backend, unavailable_reason
from source.configs import SAEShape, resolve_shapes
from source.evaluation import trained
from source.evaluation.environment import collect_environment
from source.evaluation.kernels import sparse_decode_bytes
from source.evaluation.records import save_run
from source.evaluation.tables import Column, Table, number
from source.paths import SCRATCH_DIR

COUNTER_DIR = SCRATCH_DIR / "counters"

# The Nsight Compute binary, such as /opt/nvidia/nsight-compute/2025.1.1/ncu. If FSAE_NCU is not set,
# the ncu on PATH is used.
NCU = os.environ.get("FSAE_NCU") or shutil.which("ncu")

# The counters to read. Achieved occupancy is the share of the GPU's warp slots in use.
METRICS = {
    "dram_read_bytes": "dram__bytes_read.sum",
    "dram_write_bytes": "dram__bytes_write.sum",
    "l2_hit_rate": "lts__t_sector_hit_rate.pct",
    "occupancy": "sm__warps_active.avg.pct_of_peak_sustained_active",
    "duration": "gpu__time_duration.sum",
}

# Nsight Compute can print a value in any of these units. Each one maps to bytes, seconds or percent.
# Older versions write times as "nsecond", and Nsight Compute 2025.1 writes them as "ns".
UNITS = {
    "byte": 1.0,
    "Kbyte": 1e3,
    "Mbyte": 1e6,
    "Gbyte": 1e9,
    "nsecond": 1e-9,
    "usecond": 1e-6,
    "msecond": 1e-3,
    "second": 1.0,
    "ns": 1e-9,
    "us": 1e-6,
    "ms": 1e-3,
    "s": 1.0,
    "%": 1.0,
}

TABLE = Table(
    Column("shape", 14),
    Column("backend", 7),
    Column("status", 11),
    Column("kernels", 7, number("d")),
    Column("DRAM MB", 8, number(".1f")),
    Column("model MB", 8, number(".1f")),
    Column("min MB", 7, number(".1f")),
    Column("L2 hit %", 8, number(".1f")),
    Column("occ %", 6, number(".1f")),
    Column("time us", 8, number(".1f")),
    Column("DRAM GB/s", 9, number(".0f")),
    Column("% peak", 6, number(".0f")),
)


class CounterPermissionError(RuntimeError):
    pass


def run_counter_benchmark(
    backends: Sequence[str],
    shapes: Sequence[SAEShape],
    index_dtype: torch.dtype,
    results: Path | None,
    data: str = trained.RANDOM,
) -> list[dict]:
    """
    Reads the counters of sparse_decode and returns one record per shape and backend.

    With trained data, the inputs are those of the kernel benchmark on trained data.

    Each record also holds the two byte models of the kernel benchmark, so the measured DRAM traffic
    can be compared with them. If `results` is a directory, the run is saved there.
    """
    if NCU is None:
        raise RuntimeError("ncu is not on PATH and FSAE_NCU is not set. ncu comes with the CUDA toolkit.")
    if not os.access(NCU, os.X_OK):
        raise RuntimeError(f"{NCU} is not an executable file")
    environment = collect_environment()
    COUNTER_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Nsight Compute counters of sparse_decode on {environment.gpu}, {data} data, with {NCU}")
    print(TABLE.header())

    records = []
    for shape in shapes:
        traffic = sparse_decode_bytes(*trained.sparse_decode_inputs(shape, index_dtype, data))
        for backend in backends:
            record = {"shape": asdict(shape), "data": data, "backend": backend, "bytes": traffic}
            if unavailable_reason(backend) is not None:
                record["status"] = "unavailable"
            else:
                record |= {"status": "ok", **read_counters(backend, shape, index_dtype, data)}
            records.append(record)
            measured = bandwidth = fraction = None
            if record["status"] == "ok":
                measured = record["dram_read_bytes"] + record["dram_write_bytes"]
                bandwidth = record["dram_gbs"] = measured / record["duration"] / 1e9
                fraction = 100 * bandwidth / environment.peak_bandwidth_gbs
            row = TABLE.row(
                shape.name,
                backend,
                record["status"],
                record.get("kernels"),
                None if measured is None else measured / 1e6,
                traffic["no_reuse"] / 1e6,
                traffic["compulsory"] / 1e6,
                record.get("l2_hit_rate"),
                record.get("occupancy"),
                1e6 * record["duration"] if "duration" in record else None,
                bandwidth,
                fraction,
            )
            print(row, flush=True)
        torch.cuda.empty_cache()

    if results is not None:
        parameters = {
            "backends": list(backends),
            "index_dtype": str(index_dtype),
            "data": data,
            "metrics": METRICS,
        }
        path = save_run(results, "counters", environment, None, parameters, records)
        print(f"\nwrote {path}")
    return records


def read_counters(backend: str, shape: SAEShape, index_dtype: torch.dtype, data: str) -> dict:
    """
    Runs one sparse_decode call under Nsight Compute and returns its counters.

    Byte counts and the duration (in seconds) are summed over the kernels of the call. The L2 hit rate
    and the occupancy are averaged over the kernels, weighted by their duration.
    """
    log = COUNTER_DIR / f"{backend}_{shape.name}_{data}.csv"
    # A log left by an earlier run would be read as this run's output if ncu does not write a new one.
    log.unlink(missing_ok=True)
    command = [
        NCU,
        "--profile-from-start",
        "off",
        "--clock-control",
        "none",
        "--metrics",
        ",".join(METRICS.values()),
        "--csv",
        "--page",
        "raw",
        "--print-units",
        "base",
        "--log-file",
        str(log),
        sys.executable,
        "-m",
        "source.evaluation.counters",
        backend,
        shape.name,
        str(index_dtype).removeprefix("torch."),
        data,
    ]
    child = subprocess.run(command, capture_output=True, text=True)
    output = log.read_text() if log.exists() else ""
    if "ERR_NVGPUCTRPERM" in output + child.stdout + child.stderr:
        raise CounterPermissionError(
            f"{NCU} has no access to the GPU performance counters. Nsight Compute needs administrator "
            "rights here, or a driver loaded with NVreg_RestrictProfilingToAdminUsers=0."
        )
    if child.returncode != 0:
        raise RuntimeError(f"{NCU} failed with exit code {child.returncode}:\n{child.stderr[-3000:]}")
    kernels = parse_counters(output)
    if not kernels:
        raise RuntimeError(f"ncu recorded no kernels. Its log is {log}.")

    duration = sum(kernel["duration"] for kernel in kernels)
    return {
        "kernels": len(kernels),
        "dram_read_bytes": sum(kernel["dram_read_bytes"] for kernel in kernels),
        "dram_write_bytes": sum(kernel["dram_write_bytes"] for kernel in kernels),
        "duration": duration,
        "l2_hit_rate": sum(kernel["l2_hit_rate"] * kernel["duration"] for kernel in kernels) / duration,
        "occupancy": sum(kernel["occupancy"] * kernel["duration"] for kernel in kernels) / duration,
        "kernel_names": [kernel["name"] for kernel in kernels],
    }


def parse_counters(output: str) -> list[dict]:
    """
    Reads the CSV that `ncu --csv --page raw` writes, with one row per kernel.

    The first row names the columns and the second gives their units. Lines that Nsight Compute
    prints about its own progress start with "==" and are skipped.
    """
    rows = list(csv.reader(line for line in output.splitlines() if line.startswith('"')))
    if len(rows) < 3:
        return []
    header, units, values = rows[0], rows[1], rows[2:]
    columns = {name: header.index(metric) for name, metric in METRICS.items()}
    kernels = []
    for row in values:
        kernel = {"name": row[header.index("Kernel Name")]}
        for name, column in columns.items():
            unit = units[column]
            if unit not in UNITS:
                raise ValueError(f"unknown unit {unit!r} for {METRICS[name]}")
            kernel[name] = float(row[column].replace(",", "")) * UNITS[unit]
        kernels.append(kernel)
    return kernels


def run_measured_call(backend: str, name: str, index_dtype: str, data: str) -> None:
    """Runs in the child process under ncu. Only the call between start and stop is measured."""
    inputs = trained.sparse_decode_inputs(resolve_shapes([name])[0], getattr(torch, index_dtype), data)
    kernel = load_backend(backend).sparse_decode
    for _ in range(2):
        kernel(*inputs)
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    kernel(*inputs)
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()


if __name__ == "__main__":
    backend, name, index_dtype, data = sys.argv[1:]
    run_measured_call(backend, name, index_dtype, data)
