"""
Kernel microbenchmarks, which are experiment E2 of the proposal.

The benchmark times sparse_decode on every backend, on the shapes that training uses. It first checks
each backend's output against the float64 reference. A backend that gives a wrong answer is reported
as incorrect and is not timed.

Timing alone cannot tell how many bytes a kernel moves to and from GPU memory, because the L2 cache
serves repeated reads of the same weight row. The benchmark therefore reports two bandwidths. The
effective bandwidth counts every selected row once per token, as if the cache served nothing, so it
can exceed the GPU's peak. The compulsory bandwidth counts each distinct row once, as if the cache
served every repeated read, so it is a lower bound. The bytes that reach memory lie between the two.
The `counters` command measures them with Nsight Compute where the GPU allows it.
"""

from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import torch

from source.backends import load_backend, unavailable_reason
from source.configs import SAEShape
from source.evaluation import trained
from source.evaluation.correctness import (
    IncorrectOutput,
    check_within_bound,
    sparse_decode_reference,
)
from source.evaluation.energy import EnergyMeter, EnergyProtocol
from source.evaluation.environment import collect_environment
from source.evaluation.records import save_run
from source.evaluation.tables import Column, Table, number
from source.evaluation.timing import TimingProtocol, measure

TABLE = Table(
    Column("shape", 14),
    Column("B", 5),
    Column("K", 4),
    Column("D", 5),
    Column("N", 6),
    Column("backend", 7),
    Column("status", 11),
    Column("median ms", 9, number(".3f")),
    Column("IQR ms", 7, number(".3f")),
    Column("CV %", 5, number(".1f")),
    Column("eff GB/s", 8, number(".0f")),
    Column("min GB/s", 8, number(".0f")),
    Column("mJ", 6, number(".1f")),
    Column("speedup", 7, number(".2f")),
)


def sparse_decode_bytes(indices: torch.Tensor, values: torch.Tensor, weights: torch.Tensor) -> dict[str, int]:
    """
    Returns two counts of the bytes that sparse_decode moves between memory and the GPU.

    Both counts include the indices, the values and the output. "no_reuse" adds every selected weight
    row once per token that selects it. "compulsory" adds each distinct selected row once.
    """
    row = weights.shape[1] * weights.element_size()
    selection = indices.numel() * (indices.element_size() + values.element_size())
    output = indices.shape[0] * row
    return {
        "no_reuse": indices.numel() * row + selection + output,
        "compulsory": indices.unique().numel() * row + selection + output,
    }


def run_kernel_benchmark(
    backends: Sequence[str],
    shapes: Sequence[SAEShape],
    baseline: str,
    protocol: TimingProtocol,
    energy: EnergyProtocol | None,
    index_dtype: torch.dtype,
    results: Path | None,
    data: str = trained.RANDOM,
) -> list[dict]:
    """
    Benchmarks sparse_decode and returns one record per shape and backend.

    With trained data, the indices and values are the top-k latents that a trained SAE selects for its
    last training batch, and the weights are its decoder.

    The speedup of a backend is the median time of the `baseline` backend divided by its own. If
    `energy` is None, the benchmark skips the energy measurement. If `results` is a directory, the run
    is saved there.
    """
    environment = collect_environment()
    meter = None if energy is None else EnergyMeter()
    print(f"sparse_decode on {environment.gpu} (peak {environment.peak_bandwidth_gbs:.0f} GB/s), {data} data")
    if meter is not None:
        print(f"energy from the NVML {meter.source}, idle power {meter.idle_watts:.1f} W")
    print(TABLE.header())

    records = []
    for shape in shapes:
        inputs = trained.sparse_decode_inputs(shape, index_dtype, data)
        reference = sparse_decode_reference(*inputs)
        traffic = sparse_decode_bytes(*inputs)
        medians: dict[str, float] = {}
        for backend in backends:
            record = {"shape": asdict(shape), "data": data, "backend": backend, "bytes": traffic}
            record |= check_and_measure(backend, inputs, reference, protocol, meter, energy)
            median = iqr = variation = effective = compulsory = millijoules = speedup = None
            if record["status"] == "ok":
                timing = record["timing"]
                median = medians[backend] = timing["median_ms"]
                iqr = timing["iqr_ms"]
                variation = 100 * timing["cv"]
                effective = record["effective_gbs"] = traffic["no_reuse"] / (median * 1e-3) / 1e9
                compulsory = record["compulsory_gbs"] = traffic["compulsory"] / (median * 1e-3) / 1e9
                if "energy" in record:
                    millijoules = 1e3 * record["energy"]["median_j"]
                if baseline in medians:
                    speedup = medians[baseline] / median
            records.append(record)
            row = TABLE.row(
                shape.name,
                shape.batch,
                shape.k,
                shape.d_in,
                shape.d_sae,
                backend,
                record["status"],
                median,
                iqr,
                variation,
                effective,
                compulsory,
                millijoules,
                speedup,
            )
            print(row, flush=True)
        del inputs, reference
        torch.cuda.empty_cache()

    if results is not None:
        parameters = {
            "backends": list(backends),
            "baseline": baseline,
            "index_dtype": str(index_dtype),
            "data": data,
        }
        if energy is not None:
            parameters["energy"] = asdict(energy)
        path = save_run(results, "kernels", environment, protocol, parameters, records)
        print(f"\nwrote {path}")
    return records


def check_and_measure(backend, inputs, reference, protocol, meter, energy) -> dict:
    """
    Checks one backend against the reference and, if it is correct, measures its time and energy.

    The result always has a "status", which is "ok", "unavailable", "missing", "incorrect" or "oom".
    When the status is "ok", it also has the "timing" summary, and the "energy" summary unless `meter`
    is None.
    """
    if unavailable_reason(backend) is not None:
        return {"status": "unavailable"}
    kernel = load_backend(backend).sparse_decode
    if kernel is None:
        return {"status": "missing"}
    try:
        check_within_bound(kernel(*inputs), reference, backend)
        timing = measure(lambda: kernel(*inputs), protocol).timing
        result = {"status": "ok", "timing": timing.summary()}
        if meter is not None:
            seconds = timing.median_ms * 1e-3
            result["energy"] = meter.measure(lambda: kernel(*inputs), seconds, energy).summary()
        return result
    except IncorrectOutput as error:
        print(error)
        return {"status": "incorrect"}
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        return {"status": "oom"}
