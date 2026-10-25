"""Standalone sparse_dot benchmark: python -m source.evaluation.sparse_dot --help.

The existing fsae kernels command remains a sparse_decode benchmark. Keeping separate result
directories prevents its plots from interpreting these selected-dot measurements as decoder times.
"""

import argparse
from dataclasses import asdict, replace
from pathlib import Path

import torch

from source.backends import BACKEND_NAMES, load_backend, unavailable_reason
from source.configs import SAEShape, resolve_shapes
from source.evaluation.correctness import IncorrectOutput
from source.evaluation.environment import collect_environment
from source.evaluation.records import save_run
from source.evaluation.sparse_dot_correctness import (
    check_sparse_dot,
    sparse_dot_inputs,
    sparse_dot_reference,
)
from source.evaluation.tables import Column, Table, number
from source.evaluation.timing import TimingProtocol, measure
from source.paths import RESULTS_DIR

TABLE = Table(
    Column("shape", 23),
    Column("backend", 7),
    Column("status", 11),
    Column("median ms", 10, number(".4f")),
    Column("IQR ms", 9, number(".4f")),
    Column("CV %", 6, number(".2f")),
    Column("speedup", 8, number(".2f")),
)


def parser() -> argparse.ArgumentParser:
    arguments = argparse.ArgumentParser(
        description="Check and time selected dot products on identical inputs."
    )
    arguments.add_argument("--backends", nargs="+", choices=BACKEND_NAMES, default=["triton", "cuda"])
    arguments.add_argument("--baseline", choices=BACKEND_NAMES, default="triton")
    arguments.add_argument("--shapes", nargs="+", default=["dev", "auxk", "proposal"])
    arguments.add_argument("--include-auxk", action="store_true", help="also measure K=D/2 for each shape")
    arguments.add_argument("--batch-size", type=int, help="override the configured token count")
    arguments.add_argument("--index-dtype", choices=["int32", "int64"], default="int64")
    arguments.add_argument("--warmup", type=int, default=10)
    arguments.add_argument("--repetitions", type=int, default=50)
    arguments.add_argument("--seed", type=int, default=0)
    arguments.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    arguments.add_argument("--no-save", action="store_true")
    return arguments


def benchmark_shapes(options: argparse.Namespace) -> list[SAEShape]:
    shapes = resolve_shapes(options.shapes)
    if options.batch_size is not None:
        shapes = [replace(shape, batch=options.batch_size) for shape in shapes]
    if options.include_auxk:
        shapes += [
            replace(shape, name=f"{shape.name}-auxk", k=shape.d_in // 2)
            for shape in shapes.copy()
            if shape.k != shape.d_in // 2
        ]
    return shapes


def measure_backend(name, arguments, reference, protocol) -> dict:
    reason = unavailable_reason(name)
    if reason is not None:
        return {"status": "unavailable", "error": reason}
    if arguments[2].dtype == torch.int32 and name in ("torch", "openai"):
        return {"status": "unsupported", "error": "this baseline is tested with int64 indices only"}
    kernel = load_backend(name).sparse_dot
    if kernel is None:
        return {"status": "missing"}
    try:
        # Compile and validate outside timing so first-use cost cannot masquerade as kernel latency.
        check_sparse_dot(kernel(*arguments), reference, name)
        measurement = measure(lambda: kernel(*arguments), protocol)
        return {
            "status": "ok",
            "timing": measurement.timing.summary(),
            "peak_memory_bytes": measurement.peak_memory_bytes,
        }
    except IncorrectOutput as error:
        return {"status": "incorrect", "error": str(error)}
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        return {"status": "oom"}


@torch.no_grad()
def run_benchmark(options: argparse.Namespace, protocol: TimingProtocol) -> list[dict]:
    environment = collect_environment()
    print(f"sparse_dot on {environment.gpu}; speedup relative to {options.baseline}")
    print("Inputs and weights are signed float32; TF32 is disabled. Times describe warm-cache calls.")
    print(TABLE.header())
    records = []
    # Measure the baseline first regardless of CLI order, so every successful row can have a speedup.
    names = list(dict.fromkeys([options.baseline, *options.backends]))
    for shape in benchmark_shapes(options):
        arguments = sparse_dot_inputs(shape, getattr(torch, options.index_dtype), options.seed)
        reference = sparse_dot_reference(*arguments)
        baseline_ms = None
        for name in names:
            record = {"shape": asdict(shape), "backend": name}
            record.update(measure_backend(name, arguments, reference, protocol))
            median = iqr = variation = speedup = None
            if record["status"] == "ok":
                timing = record["timing"]
                median, iqr = timing["median_ms"], timing["iqr_ms"]
                variation = timing["cv"] * 100
                if name == options.baseline:
                    baseline_ms = median
                if baseline_ms is not None and median > 0:
                    speedup = record["speedup"] = baseline_ms / median
            records.append(record)
            print(TABLE.row(shape.name, name, record["status"], median, iqr, variation, speedup), flush=True)
            if "error" in record:
                print(f"  {record['error']}", flush=True)
        del arguments, reference
        torch.cuda.empty_cache()

    if not options.no_save:
        parameters = {
            "backends": names,
            "baseline": options.baseline,
            "index_dtype": options.index_dtype,
            "seed": options.seed,
            "include_auxk": options.include_auxk,
            "batch_size": options.batch_size,
            "allow_tf32": False,
            "input_distribution": "standard normal; uniform row indices with replacement",
        }
        path = save_run(options.results_dir, "sparse_dot", environment, protocol, parameters, records)
        print(f"\nwrote {path}")
    return records


def main(arguments: list[str] | None = None) -> None:
    arguments_parser = parser()
    options = arguments_parser.parse_args(arguments)
    if options.batch_size is not None and options.batch_size <= 0:
        arguments_parser.error("--batch-size must be positive")
    try:
        protocol = TimingProtocol(options.warmup, options.repetitions)
        benchmark_shapes(options)
    except ValueError as error:
        arguments_parser.error(str(error))
    if not torch.cuda.is_available():
        arguments_parser.error("a CUDA device is required")
    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        records = run_benchmark(options, protocol)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_tf32
    if any(record["status"] != "ok" for record in records):
        raise SystemExit("Some measurements did not complete; inspect the statuses above.")


if __name__ == "__main__":
    main()
