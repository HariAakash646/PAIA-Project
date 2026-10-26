"""
Hardware performance counters of sparse_decode and of whole training steps, read with Nsight Compute.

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

`run_step_counter_benchmark` reads the same counters, and the FP32 instruction counts, for every
kernel of one training step. Each kernel is assigned to a group by its name, so the record shows how
the DRAM traffic and the floating-point work of the step divide among the matrix products, the top-k
selection, the sparse kernels, the optimizer and the elementwise kernels. The roofline of the slides
places each group from these numbers.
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

# The FP32 instructions that a kernel executes. A fused multiply-add counts as two floating-point
# operations, and an add or a multiply as one.
OPERATION_METRICS = {
    "fadd": "sm__sass_thread_inst_executed_op_fadd_pred_on.sum",
    "fmul": "sm__sass_thread_inst_executed_op_fmul_pred_on.sum",
    "ffma": "sm__sass_thread_inst_executed_op_ffma_pred_on.sum",
}

# The groups of a training step's kernels, as (group, parts of a kernel name). A kernel joins the first
# group with a part that its name contains, ignoring case, and the elementwise group otherwise. The
# top-k group comes first, because torch.topk runs a kernel called gatherTopK. The sparse group comes
# next, because the sorts of the scatter_add kernels and the gathers of the gather backend are part of
# the sparse operations.
KERNEL_GROUPS = (
    ("top-k selection", ("topk",)),
    (
        "sparse kernels",
        (
            "sparse_decode",
            "sparse_dot",
            "scatter_add",
            "selection_keys",
            "row_starts",
            "triton_sparse",
            "sparseout",
            "radixsort",
            "embedding_bag",
            "indexfunc",
            "gather",
        ),
    ),
    ("matrix products", ("gemm", "cutlass")),
    ("optimizer", ("multi_tensor_apply", "foreach", "adam")),
)
ELEMENTWISE = "elementwise and other"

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
    # Instruction counts have the unit "inst".
    "inst": 1.0,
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
    check_ncu()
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
    kernels = parse_counters(output, METRICS)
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


def parse_counters(output: str, metrics: dict[str, str]) -> list[dict]:
    """
    Reads the CSV that `ncu --csv --page raw` writes, with one row per kernel.

    The first row names the columns and the second gives their units. Lines that Nsight Compute
    prints about its own progress start with "==" and are skipped.
    """
    rows = list(csv.reader(line for line in output.splitlines() if line.startswith('"')))
    if len(rows) < 3:
        return []
    header, units, values = rows[0], rows[1], rows[2:]
    columns = {name: header.index(metric) for name, metric in metrics.items()}
    kernels = []
    for row in values:
        kernel = {"name": row[header.index("Kernel Name")]}
        for name, column in columns.items():
            unit = units[column]
            if unit not in UNITS:
                raise ValueError(f"unknown unit {unit!r} for {metrics[name]}")
            kernel[name] = float(row[column].replace(",", "")) * UNITS[unit]
        kernels.append(kernel)
    return kernels


STEP_TABLE = Table(
    Column("shape", 14),
    Column("impl", 8),
    Column("status", 11),
    Column("kernels", 7, number("d")),
    Column("ms", 7, number(".2f")),
    Column("DRAM MB", 8, number(".0f")),
    Column("GFLOP", 7, number(".1f")),
    Column("products %", 10, number(".0f")),
    Column("top-k %", 7, number(".0f")),
    Column("sparse %", 8, number(".0f")),
    Column("elementwise %", 13, number(".0f")),
    Column("optimizer %", 11, number(".0f")),
)


def kernel_group(name: str) -> str:
    """Returns the group of a kernel of a training step, from its name."""
    lowered = name.lower()
    for group, parts in KERNEL_GROUPS:
        if any(part in lowered for part in parts):
            return group
    return ELEMENTWISE


def run_step_counter_benchmark(
    implementations: Sequence[str], shapes: Sequence[SAEShape], results: Path | None, data: str = trained.RANDOM
) -> list[dict]:
    """
    Reads the counters of every kernel of one training step and returns one record per shape and
    implementation.

    Each record holds the counters of every kernel in launch order, and the table shows the share of
    the step's DRAM traffic that each group of kernels moves. With random data the step has no dead
    latents, and with trained data it has those of the trained SAE.
    """
    from source.sae import SAE_LENS_IMPLEMENTATIONS

    check_ncu()
    environment = collect_environment()
    COUNTER_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Nsight Compute counters of one training step on {environment.gpu}, {data} data, with {NCU}")
    print(STEP_TABLE.header())

    records = []
    for shape in shapes:
        for implementation in implementations:
            record = {"shape": asdict(shape), "data": data, "implementation": implementation}
            if implementation not in SAE_LENS_IMPLEMENTATIONS and unavailable_reason(implementation) is not None:
                record["status"] = "unavailable"
            else:
                record |= read_step_counters(implementation, shape, data)
            records.append(record)
            shares = {}
            if record["status"] == "ok":
                traffic = sum(kernel["dram_bytes"] for kernel in record["kernels"])
                for kernel in record["kernels"]:
                    shares[kernel["group"]] = shares.get(kernel["group"], 0.0) + 100 * kernel["dram_bytes"] / traffic
            kernels = record.get("kernels", [])
            print(
                STEP_TABLE.row(
                    shape.name,
                    implementation,
                    record["status"],
                    len(kernels) if kernels else None,
                    1e3 * sum(kernel["duration"] for kernel in kernels) if kernels else None,
                    sum(kernel["dram_bytes"] for kernel in kernels) / 1e6 if kernels else None,
                    sum(kernel["operations"] for kernel in kernels) / 1e9 if kernels else None,
                    shares.get("matrix products"),
                    shares.get("top-k selection"),
                    shares.get("sparse kernels"),
                    shares.get(ELEMENTWISE),
                    shares.get("optimizer"),
                ),
                flush=True,
            )
            torch.cuda.empty_cache()

    if results is not None:
        parameters = {
            "implementations": list(implementations),
            "data": data,
            "metrics": METRICS | OPERATION_METRICS,
            "groups": {group: list(parts) for group, parts in KERNEL_GROUPS},
        }
        path = save_run(results, "step_counters", environment, None, parameters, records)
        print(f"\nwrote {path}")
    return records


def read_step_counters(implementation: str, shape: SAEShape, data: str) -> dict:
    """
    Runs one training step under Nsight Compute and returns the counters of each of its kernels.

    The status is "ok", or "oom" if the step runs out of memory under Nsight Compute, or "failed".
    """
    log = COUNTER_DIR / f"step_{implementation}_{shape.name}_{data}.csv"
    log.unlink(missing_ok=True)
    metrics = METRICS | OPERATION_METRICS
    command = [
        NCU,
        "--profile-from-start",
        "off",
        "--clock-control",
        "none",
        "--metrics",
        ",".join(metrics.values()),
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
        "step",
        implementation,
        shape.name,
        data,
    ]
    child = subprocess.run(command, capture_output=True, text=True)
    output = log.read_text() if log.exists() else ""
    if "ERR_NVGPUCTRPERM" in output + child.stdout + child.stderr:
        raise CounterPermissionError(f"{NCU} has no access to the GPU performance counters.")
    if "OutOfMemoryError" in child.stderr:
        return {"status": "oom"}
    if child.returncode != 0:
        print(f"{implementation} failed under {NCU} with exit code {child.returncode}")
        return {"status": "failed", "exit_code": child.returncode, "error": child.stderr[-2000:]}
    kernels = []
    for kernel in parse_counters(output, metrics):
        kernels.append(
            {
                "name": kernel["name"],
                "group": kernel_group(kernel["name"]),
                "dram_bytes": kernel["dram_read_bytes"] + kernel["dram_write_bytes"],
                "operations": kernel["fadd"] + kernel["fmul"] + 2 * kernel["ffma"],
                "duration": kernel["duration"],
                "l2_hit_rate": kernel["l2_hit_rate"],
                "occupancy": kernel["occupancy"],
            }
        )
    if not kernels:
        return {"status": "failed", "error": f"ncu recorded no kernels. Its log is {log}."}
    return {"status": "ok", "kernels": kernels}


def check_ncu() -> None:
    """Raises if there is no Nsight Compute binary to run."""
    if NCU is None:
        raise RuntimeError("ncu is not on PATH and FSAE_NCU is not set. ncu comes with the CUDA toolkit.")
    if not os.access(NCU, os.X_OK):
        raise RuntimeError(f"{NCU} is not an executable file")


def run_measured_step(implementation: str, name: str, data: str) -> None:
    """Runs in the child process under ncu. Only the step between start and stop is measured."""
    from source.evaluation.step import build_step

    step = build_step(implementation, resolve_shapes([name])[0], 0.0, data)
    # The warm-up steps compile the kernels and fill the caches of the allocator and of Triton.
    for _ in range(3):
        step()
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    step()
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()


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
    if sys.argv[1] == "step":
        implementation, name, data = sys.argv[2:]
        run_measured_step(implementation, name, data)
    else:
        backend, name, index_dtype, data = sys.argv[1:]
        run_measured_call(backend, name, index_dtype, data)
