"""
Compares the speed and the quality of the finished training runs in one table per base model.

Each training run saves one file to results/train/. For every base model and implementation, the
newest file is used. The speed columns come from the training loop: the median step time over the
steps after the untimed ones, the speedup over the dense run of the same model, the tokens per
second of the whole loop, the energy per step and the peak memory. The quality columns come from
the last evaluation, which runs after the last step on 64 context windows of the validation split.
The explained variance is the share of the activations' variance that the SAE reconstructs. The
cross-entropy increase is the base model's loss with the SAE spliced in minus its loss without it.
"""

import json
from pathlib import Path

from source.evaluation.tables import Column, Table, number

DENSE = "dense"
ORDER = ("dense", "compiled", "torchsparse", "torch", "openai", "triton", "cuda")
MODELS = ("gemma-270m", "qwen-0.6b", "gemma-1b", "qwen-1.7b")

TABLE = Table(
    Column("implementation", 14),
    Column("check", 5),
    Column("steps", 5),
    Column("step ms", 8, number(".2f")),
    Column("speedup", 7, number(".2f")),
    Column("tokens/s", 9, number(".0f")),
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
    """Returns the record of the newest run for every base model and implementation."""
    records = {}
    # The file names start with a UTC timestamp, so sorting them sorts the runs by time.
    for path in sorted(directory.glob("*.json")):
        document = json.loads(path.read_text())
        for record in document["records"]:
            records[(record["model"], record["implementation"])] = record
    return records


def final_evaluation(record: dict) -> dict:
    """Returns the metrics of the last evaluation, or an empty dictionary if it failed."""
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
        record["energy"]["joules_per_step"],
        None if record["peak_memory_bytes"] is None else record["peak_memory_bytes"] / 2**30,
        evaluation.get("reconstruction_quality", {}).get("explained_variance"),
        without_sae,
        with_sae,
        None if without_sae is None or with_sae is None else with_sae - without_sae,
        evaluation.get("sparsity", {}).get("l0"),
        record["dead_latents"],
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
        for implementation in sorted(runs, key=lambda name: ORDER.index(name) if name in ORDER else len(ORDER)):
            print(TABLE.row(*row(runs[implementation], dense_median)))
