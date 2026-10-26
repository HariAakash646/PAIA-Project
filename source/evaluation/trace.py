"""
Nsight Systems traces of the training step.

Nsight Systems records every kernel launch and memory operation on the GPU, with its start time and
duration. It needs no hardware performance counters, so it runs on ada.

For each implementation and shape, this module starts a child process under `nsys profile`. The
child builds the training step, runs a few untraced steps, and then runs `steps` traced steps
between cudaProfilerStart and cudaProfilerStop, which bound the recording. The parent exports the
recorded GPU operations with `nsys stats` and computes these values per step:

- the number of kernel launches,
- the busy time, which is the total duration of all kernels and memory operations,
- the span, which is the time from the start of the first operation to the end of the last,
- the idle fraction, which is the share of the span in which the GPU ran nothing,
- the kernels with the largest total time, which show where the step spends its time.

The idle time includes the gaps in which the GPU waits for the CPU to launch the next kernel.
"""

import csv
import os
import shutil
import subprocess
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import torch

from source.backends import unavailable_reason
from source.configs import SAEShape, resolve_shapes
from source.evaluation import trained
from source.evaluation.environment import collect_environment
from source.evaluation.records import save_run
from source.evaluation.step import build_step
from source.evaluation.tables import Column, Table, number
from source.paths import SCRATCH_DIR
from source.sae import SAE_LENS_IMPLEMENTATIONS

WARMUP_STEPS = 3
TOP_KERNELS = 10
TRACE_DIR = SCRATCH_DIR / "trace"

TABLE = Table(
    Column("shape", 14),
    Column("dead", 4, number(".1f")),
    Column("impl", 7),
    Column("status", 11),
    Column("launches", 8, number(".0f")),
    Column("busy ms", 8, number(".2f")),
    Column("span ms", 8, number(".2f")),
    Column("idle %", 6, number(".1f")),
    Column("largest kernel", 44, lambda name: "-" if name is None else name[:44]),
)


def run_trace_benchmark(
    implementations: Sequence[str],
    shapes: Sequence[SAEShape],
    dead_fractions: Sequence[float],
    steps: int,
    results: Path | None,
    data: str = trained.RANDOM,
) -> list[dict]:
    """
    Traces the training step and returns one record per shape, dead fraction and implementation.

    With trained data, each shape has the one dead fraction of its trained SAE, as in the step benchmark.

    The Nsight Systems reports stay in scratch/trace/ and open in the Nsight Systems GUI. If
    `results` is a directory, the run is saved there.
    """
    if shutil.which("nsys") is None:
        raise RuntimeError("nsys is not on PATH. On ada, run `module load u22/cuda/12.6` first.")
    environment = collect_environment()
    TRACE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Nsight Systems trace of the SAE training step on {environment.gpu}, {data} data, {steps} steps each")
    print(TABLE.header())

    records = []
    for shape in shapes:
        for dead_fraction in trained.dead_fractions(shape, dead_fractions, data):
            for implementation in implementations:
                record = {
                    "shape": asdict(shape),
                    "data": data,
                    "dead_fraction": dead_fraction,
                    "implementation": implementation,
                }
                record |= trace_implementation(implementation, shape, dead_fraction, steps, data)
                records.append(record)
                largest = record["kernels"][0]["name"] if record["status"] == "ok" else None
                row = TABLE.row(
                    shape.name,
                    dead_fraction,
                    implementation,
                    record["status"],
                    record.get("launches"),
                    record.get("busy_ms"),
                    record.get("span_ms"),
                    100 * record["idle_fraction"] if "idle_fraction" in record else None,
                    largest,
                )
                print(row, flush=True)

    if results is not None:
        parameters = {
            "implementations": list(implementations),
            "dead_fractions": list(dead_fractions),
            "data": data,
            "steps": steps,
            "warmup_steps": WARMUP_STEPS,
        }
        path = save_run(results, "trace", environment, None, parameters, records)
        print(f"\nwrote {path}")
    return records


def trace_implementation(
    implementation: str, shape: SAEShape, dead_fraction: float, steps: int, data: str
) -> dict:
    """
    Traces one implementation in a child process and summarizes the trace.

    The result always has a "status", which is "ok", "unavailable", "oom" or "failed". When the status
    is "ok", it also has the per-step summary from `summarize`. When it is "failed", it has the exit
    code and the end of the child's error output.
    """
    if implementation not in SAE_LENS_IMPLEMENTATIONS and unavailable_reason(implementation) is not None:
        return {"status": "unavailable"}
    # The dead fraction goes into the name as a percentage, because a dot in the name would look like
    # a file extension to nsys.
    report = TRACE_DIR / f"{implementation}_{shape.name}_{data}_dead{round(100 * dead_fraction)}"
    command = [
        "nsys",
        "profile",
        "--capture-range=cudaProfilerApi",
        "--capture-range-end=stop",
        "--trace=cuda",
        # Each kernel inside a CUDA graph is recorded as its own operation, so the launch count of the
        # compiled step also counts the kernels its CUDA graphs replay.
        "--cuda-graph-trace=node",
        "--sample=none",
        "--cpuctxsw=none",
        "--force-overwrite=true",
        f"--output={report}",
        sys.executable,
        "-m",
        "source.evaluation.trace",
        implementation,
        shape.name,
        str(dead_fraction),
        str(steps),
        data,
    ]
    # With the default nsys settings and parallel compilation, the compiled implementation crashed under
    # nsys. It runs with node-level CUDA graph tracing and with compilation in the child process itself.
    environment = {**os.environ, "TORCHINDUCTOR_COMPILE_THREADS": "1"}
    child = subprocess.run(command, capture_output=True, text=True, env=environment)
    if "OutOfMemoryError" in child.stderr:
        return {"status": "oom"}
    if child.returncode != 0:
        print(f"{implementation} failed under nsys with exit code {child.returncode}")
        return {"status": "failed", "exit_code": child.returncode, "error": child.stderr[-2000:]}
    path = report.parent / f"{report.name}.nsys-rep"
    return {"status": "ok", "report": str(path), **summarize(export_operations(path), steps)}


def export_operations(path: Path) -> list[tuple[int, int, str]]:
    """Returns the start time and duration in nanoseconds, and the name, of every recorded GPU operation."""
    command = [
        "nsys",
        "stats",
        "--report",
        "cuda_gpu_trace",
        "--format",
        "csv",
        "--output",
        "-",
        "--force-export=true",
        str(path),
    ]
    output = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    # nsys prints progress messages before the table, so the table starts at its header line.
    lines = output.splitlines()
    header = next(index for index, line in enumerate(lines) if "Start (ns)" in line)
    operations = []
    for row in csv.DictReader(lines[header:]):
        start = row.get("Start (ns)", "")
        if start.isdigit():
            operations.append((int(start), int(row["Duration (ns)"]), row["Name"]))
    return operations


def summarize(operations: list[tuple[int, int, str]], steps: int) -> dict:
    """
    Computes the per-step launch count, busy time, span, idle fraction and largest kernels.

    Memory copies and memsets count toward the busy time but not toward the launches. Their names
    start with "[CUDA".
    """
    kernels = [operation for operation in operations if not operation[2].startswith("[CUDA")]
    busy = sum(duration for _, duration, _ in operations)
    span = max(start + duration for start, duration, _ in operations) - min(
        start for start, _, _ in operations
    )
    totals: Counter[str] = Counter()
    calls: Counter[str] = Counter()
    for _, duration, name in kernels:
        totals[name] += duration
        calls[name] += 1
    largest = [
        {"name": name, "ms": total / steps / 1e6, "calls": calls[name] / steps, "share": total / busy}
        for name, total in totals.most_common(TOP_KERNELS)
    ]
    return {
        "launches": len(kernels) / steps,
        "busy_ms": busy / steps / 1e6,
        "span_ms": span / steps / 1e6,
        "idle_fraction": 1 - busy / span,
        "kernels": largest,
    }


def run_traced_steps(implementation: str, name: str, dead_fraction: float, steps: int, data: str) -> None:
    """Runs in the child process under nsys. Only the steps between start and stop are recorded."""
    step = build_step(implementation, resolve_shapes([name])[0], dead_fraction, data)
    for _ in range(WARMUP_STEPS):
        step()
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    for _ in range(steps):
        step()
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()


if __name__ == "__main__":
    implementation, name, dead_fraction, steps, data = sys.argv[1:]
    run_traced_steps(implementation, name, float(dead_fraction), int(steps), data)
