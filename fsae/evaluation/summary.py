"""
Prints one table per base model that compares the speed and quality of the finished training runs in
test/results/train/, and a last table that compares the CUDA run of each base model with its dense run.

Only runs with SETTINGS are compared, and the newest run of each base model and implementation is
used. The step time is the median over the steps after the untimed ones, and the speedup is over the
dense run of the same model. The loop time includes the base model, which produces the activations.
The quality columns come from `fsae evaluate` on the saved SAE, or from the evaluation after the last
step for a run without one. The explained variance is the share of the activations' variance that
the SAE reconstructs. The cross-entropy increase is the base model's loss with the SAE spliced in
minus its loss without it.
"""

import json
from pathlib import Path

from fsae.evaluation.tables import Column, Table, number

DENSE = "dense"
KERNELS = "cuda"
# The tables compare only the runs with these settings.
SETTINGS = {
    "training_steps": 5000,
    "lr": None,
    "dead_feature_window": 500,
    "decoder_bias": "mean",
    "unit_norm_decoder": False,
    # The runs over other seeds are compared by `fsae seeds`.
    "seed": 42,
}
BILLION = 1e9
JOULES_PER_KWH = 3.6e6
ORDER = ("dense", "compiled", "torchsparse", "torch", "openai", "triton", "cuda")
MODELS = ("gemma-270m", "qwen-0.6b", "gemma-1b", "qwen-1.7b")

TABLE = Table(
    Column("implementation", 14),
    Column("check", 5),
    Column("steps", 5),
    Column("step ms", 8, number(".2f")),
    Column("speedup", 7, number(".2f")),
    Column("tokens/s", 9, number(".0f")),
    Column("h/Gtok", 6, number(".2f")),
    Column("kWh/Gtok", 8, number(".2f")),
    Column("J/step", 7, number(".2f")),
    Column("peak GiB", 8, number(".2f")),
    Column("expl var", 8, number(".4f")),
    Column("CE no SAE", 9, number(".4f")),
    Column("CE SAE", 7, number(".4f")),
    Column("CE incr", 7, number(".4f")),
    Column("L0", 6, number(".1f")),
    Column("dead", 6),
)


def latest_records(directory: Path) -> dict[tuple[str, str], dict]:
    """Returns the record of the newest run with SETTINGS for every base model and implementation."""
    records = {}
    # The file names start with a UTC timestamp, so sorting them sorts the runs by time.
    for path in sorted(directory.glob("*.json")):
        document = json.loads(path.read_text())
        parameters = document["parameters"]
        if any(parameters.get(name) != value for name, value in SETTINGS.items()):
            continue
        for record in document["records"]:
            records[(record["model"], record["implementation"])] = record
    return records


COMPARISON = Table(
    Column("model", 10),
    Column("dense ms", 8, number(".1f")),
    Column("cuda ms", 7, number(".1f")),
    Column("speedup", 7, number(".2f")),
    Column("dense h/Gtok", 12, number(".2f")),
    Column("cuda h/Gtok", 11, number(".2f")),
    Column("dense kWh/Gtok", 14, number(".2f")),
    Column("cuda kWh/Gtok", 13, number(".2f")),
    Column("dense EV", 8, number(".4f")),
    Column("cuda EV", 7, number(".4f")),
    Column("EV diff", 7, number("+.4f")),
    Column("dense CE incr", 13, number(".4f")),
    Column("cuda CE incr", 12, number(".4f")),
)


def hours_per_billion(record: dict) -> float:
    return BILLION / record["tokens_per_second"] / 3600


def kwh_per_billion(record: dict) -> float:
    return record["energy"]["joules"] / record["tokens"] * BILLION / JOULES_PER_KWH


def final_evaluation(record: dict) -> dict:
    """
    Returns the metrics of the saved SAE's evaluation, or of the evaluation after the last step if the
    SAE was not evaluated on its own, or an empty dictionary if that evaluation failed.
    """
    if "saved_evaluation" in record:
        return record["saved_evaluation"]
    evaluations = record.get("evaluations") or []
    if not evaluations or "error" in evaluations[-1]:
        return {}
    return evaluations[-1]


def row(record: dict, dense_median: float | None) -> tuple:
    evaluation = final_evaluation(record)
    performance = evaluation.get("model_performance_preservation", {})
    without_sae = performance.get("ce_loss_without_sae")
    with_sae = performance.get("ce_loss_with_sae")
    comparison = record.get("comparison")
    median = record["step_timing"]["median_ms"]
    return (
        record["implementation"],
        "-" if comparison is None else ("pass" if comparison["passed"] else "fail"),
        record["steps"],
        median,
        None if dense_median is None else dense_median / median,
        record["tokens_per_second"],
        hours_per_billion(record),
        kwh_per_billion(record),
        record["energy"]["joules_per_step"],
        None if record["peak_memory_bytes"] is None else record["peak_memory_bytes"] / 2**30,
        evaluation.get("reconstruction_quality", {}).get("explained_variance"),
        without_sae,
        with_sae,
        None if without_sae is None or with_sae is None else with_sae - without_sae,
        evaluation.get("sparsity", {}).get("l0"),
        record["dead_latents"],
    )


def quality(record: dict) -> tuple[float | None, float | None]:
    """Returns the explained variance and the cross-entropy increase of a run's final evaluation."""
    evaluation = final_evaluation(record)
    performance = evaluation.get("model_performance_preservation", {})
    without_sae = performance.get("ce_loss_without_sae")
    with_sae = performance.get("ce_loss_with_sae")
    increase = None if without_sae is None or with_sae is None else with_sae - without_sae
    return evaluation.get("reconstruction_quality", {}).get("explained_variance"), increase


def comparison_row(model: str, dense: dict, kernels: dict) -> tuple:
    dense_variance, dense_increase = quality(dense)
    kernel_variance, kernel_increase = quality(kernels)
    dense_median = dense["step_timing"]["median_ms"]
    kernel_median = kernels["step_timing"]["median_ms"]
    return (
        model,
        dense_median,
        kernel_median,
        dense_median / kernel_median,
        hours_per_billion(dense),
        hours_per_billion(kernels),
        kwh_per_billion(dense),
        kwh_per_billion(kernels),
        dense_variance,
        kernel_variance,
        None if dense_variance is None or kernel_variance is None else kernel_variance - dense_variance,
        dense_increase,
        kernel_increase,
    )


def print_summary(directory: Path) -> None:
    records = latest_records(directory)
    if not records:
        raise SystemExit(f"no training results in {directory}")
    for model in MODELS:
        runs = {implementation: record for (name, implementation), record in records.items() if name == model}
        if not runs:
            continue
        dense = runs.get(DENSE)
        dense_median = None if dense is None else dense["step_timing"]["median_ms"]
        first = next(iter(runs.values()))
        print(f"\n{model}, d_in = {first['d_in']}, d_sae = {first['d_sae']}, k = {first['k']}")
        print(TABLE.header())
        for implementation in sorted(
            runs, key=lambda name: ORDER.index(name) if name in ORDER else len(ORDER)
        ):
            print(TABLE.row(*row(runs[implementation], dense_median)))
    pairs = [model for model in MODELS if (model, DENSE) in records and (model, KERNELS) in records]
    if pairs:
        print("\ncuda against dense")
        print(COMPARISON.header())
        for model in pairs:
            print(COMPARISON.row(*comparison_row(model, records[(model, DENSE)], records[(model, KERNELS)])))


SEED_TABLE = Table(
    Column("model", 10),
    Column("implementation", 14),
    Column("seeds", 5),
    Column("EV mean", 7, number(".4f")),
    Column("EV sd", 6, number(".4f")),
    Column("EV range", 8, number(".4f")),
    Column("CE incr mean", 12, number(".4f")),
    Column("CE incr sd", 10, number(".4f")),
    Column("dead mean", 9, number(".0f")),
    Column("dead sd", 7, number(".0f")),
    Column("dead %", 6, number(".2f")),
)


def seed_records(directory: Path) -> dict[tuple[str, str], dict[int, dict]]:
    """
    Returns the newest record of every seed for every base model and implementation, among the runs
    with SETTINGS other than the seed.
    """
    settings = {name: value for name, value in SETTINGS.items() if name != "seed"}
    runs: dict[tuple[str, str], dict[int, dict]] = {}
    for path in sorted(directory.glob("*.json")):
        document = json.loads(path.read_text())
        parameters = document["parameters"]
        if any(parameters.get(name) != value for name, value in settings.items()):
            continue
        for record in document["records"]:
            runs.setdefault((record["model"], record["implementation"]), {})[parameters["seed"]] = record
    return runs


def spread(values: list[float]) -> tuple[float, float | None, float | None]:
    """Returns the mean, the sample standard deviation and the range, or None for one value."""
    mean = sum(values) / len(values)
    if len(values) < 2:
        return mean, None, None
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return mean, variance**0.5, max(values) - min(values)


def print_seeds(directory: Path) -> None:
    """
    Prints the mean and the spread over seeds of the explained variance, the cross-entropy increase
    and the dead latents of each base model and implementation, then each seed's values.
    """
    runs = seed_records(directory)
    if not runs:
        raise SystemExit(f"no training results in {directory}")
    print(SEED_TABLE.header())
    for model in MODELS:
        for implementation in ORDER:
            seeds = runs.get((model, implementation))
            if not seeds:
                continue
            qualities = [quality(record) for record in seeds.values()]
            variances = [variance for variance, _ in qualities if variance is not None]
            increases = [increase for _, increase in qualities if increase is not None]
            dead = [record["dead_latents"] for record in seeds.values()]
            d_sae = next(iter(seeds.values()))["d_sae"]
            ev = spread(variances) if variances else (None, None, None)
            ce = spread(increases) if increases else (None, None, None)
            dead_mean, dead_sd, _ = spread(dead)
            print(
                SEED_TABLE.row(
                    model,
                    implementation,
                    len(seeds),
                    *ev,
                    ce[0],
                    ce[1],
                    dead_mean,
                    dead_sd,
                    100 * dead_mean / d_sae,
                )
            )
    print("\nper seed: explained variance, cross-entropy increase, dead latents")
    for (model, implementation), seeds in sorted(runs.items()):
        values = ", ".join(
            f"{seed}: {quality(record)[0]:.4f} {quality(record)[1]:.4f} {record['dead_latents']}"
            for seed, record in sorted(seeds.items())
            if quality(record)[0] is not None and quality(record)[1] is not None
        )
        print(f"  {model} {implementation}: {values}")
