"""
Prints the statistics of the speed and quality results of the report, in three tables.

The first table contains a bootstrap interval for the speedup of each implementation over the
compiled step in one step benchmark. The second table contains the spread of the compiled step over
the step benchmarks with the same inputs. Its code did not change between those runs, so the spread
is the variation between runs. The third table contains the interquartile range of the explained
variance on the training batches of the last 500 steps of each final training run. Next to it is the
difference between the dense run and the CUDA run on the validation text.
"""

import json
import random
from pathlib import Path
from statistics import fmean, median, quantiles

from fsae.evaluation.summary import final_evaluation, latest_records
from fsae.evaluation.tables import Column, Table, number

BASELINE = "compiled"
RESAMPLES = 10_000
SEED = 0
# We take the spread of the explained variance over this number of final training steps.
LAST_STEPS = 500

SPEEDUP = Table(
    Column("shape", 15),
    Column("implementation", 15),
    Column("speedup", 7, number(".3f")),
    Column("low", 6, number(".3f")),
    Column("high", 6, number(".3f")),
)

SPREAD = Table(
    Column("data", 7),
    Column("shape", 15),
    Column("dead", 5, number(".3f")),
    Column("runs", 4),
    Column("lowest ms", 9, number(".1f")),
    Column("highest ms", 10, number(".1f")),
    Column("range %", 7, number(".2f")),
)

QUALITY = Table(
    Column("model", 10),
    Column("dense EV IQR", 12, number(".4f")),
    Column("cuda EV IQR", 11, number(".4f")),
    Column("EV diff", 7, number("+.4f")),
)


def bootstrap(baseline: list[float], candidate: list[float], generator: random.Random) -> tuple[float, float]:
    """
    Returns the 2.5% and 97.5% quantiles of the ratio of the two medians, over resamples drawn with
    replacement from each list of repetition times.
    """
    ratios = sorted(
        median(generator.choices(baseline, k=len(baseline)))
        / median(generator.choices(candidate, k=len(candidate)))
        for _ in range(RESAMPLES)
    )
    return ratios[int(0.025 * RESAMPLES)], ratios[int(0.975 * RESAMPLES) - 1]


def speedups(run: dict) -> list[tuple]:
    generator = random.Random(SEED)
    groups: dict[tuple[str, float], dict[str, list[float]]] = {}
    for record in run["records"]:
        if record["status"] != "ok":
            continue
        key = (record["shape"]["name"], record["dead_fraction"])
        groups.setdefault(key, {})[record["implementation"]] = record["timing"]["samples_ms"]
    rows = []
    for (shape, _), samples in groups.items():
        if BASELINE not in samples:
            continue
        for implementation, times in samples.items():
            if implementation == BASELINE:
                continue
            low, high = bootstrap(samples[BASELINE], times, generator)
            rows.append((shape, implementation, median(samples[BASELINE]) / median(times), low, high))
    return rows


def spreads(directory: Path) -> list[tuple]:
    medians: dict[tuple[str, str, float], list[float]] = {}
    for path in sorted(directory.glob("*.json")):
        run = json.loads(path.read_text())
        if "RTX 2080 Ti" not in run["environment"]["gpu"]:
            continue
        for record in run["records"]:
            if record["implementation"] != BASELINE or record["status"] != "ok":
                continue
            # The current benchmark code writes the kind of input into each record. We skip the older
            # files, because their compiled step can be different.
            if "data" not in record:
                continue
            key = (record["data"], record["shape"]["name"], record["dead_fraction"])
            medians.setdefault(key, []).append(record["timing"]["median_ms"])
    return [
        (*key, len(values), min(values), max(values), 100 * (max(values) - min(values)) / fmean(values))
        for key, values in medians.items()
        if len(values) > 1
    ]


def last_variance_spread(record: dict) -> float:
    """
    Returns the interquartile range of the explained variance on the logged training batches of the
    last LAST_STEPS steps. A single batch with an outlying value does not change this range much.
    """
    final_step = record["history"][-1]["step"]
    values = [
        entry["metrics/explained_variance"]
        for entry in record["history"]
        if entry["step"] > final_step - LAST_STEPS
    ]
    lower, _, upper = quantiles(values, n=4)
    return upper - lower


def explained_variance(record: dict) -> float:
    return final_evaluation(record)["reconstruction_quality"]["explained_variance"]


def quality(directory: Path) -> list[tuple]:
    records = latest_records(directory)
    rows = []
    for (model, implementation), dense in records.items():
        if implementation != "dense" or (model, "cuda") not in records:
            continue
        kernels = records[(model, "cuda")]
        rows.append(
            (
                model,
                last_variance_spread(dense),
                last_variance_spread(kernels),
                explained_variance(kernels) - explained_variance(dense),
            )
        )
    return rows


def print_intervals(step_run: Path, results: Path) -> None:
    run = json.loads(step_run.read_text())
    print(f"speedup over {BASELINE} in {step_run.name}, 95% bootstrap interval of the ratio of medians")
    print(SPEEDUP.header())
    for row in speedups(run):
        print(SPEEDUP.row(*row))
    print(f"\nmedian of {BASELINE} in every RTX 2080 Ti step run with the same inputs")
    print(SPREAD.header())
    for row in spreads(results / "step"):
        print(SPREAD.row(*row))
    print(f"\ninterquartile range of the training-batch explained variance over the last {LAST_STEPS} steps")
    print(QUALITY.header())
    for row in quality(results / "train"):
        print(QUALITY.row(*row))
