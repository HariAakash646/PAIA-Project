"""
Splits the kernel time of each training step in a stage result file into the same components for
every implementation, and prints the speedup of each component over the dense step.

The components follow the operations of the step. The encoder is the encoder product, with the
selection inside the fused encoder. Top-k is the selection after it. The fused encoder does part of
the selection, so the sum of the two is the fair comparison of the forward selection. Decode is the
reconstruction and the input gradient, which are dense products in the dense step and sparse_decode
in the sparse steps.
Backward is the latent gradient and the two weight gradients. For the dense and the fused steps,
backward is also split into the decoder backward (the latent gradient and the decoder weight
gradient) and the encoder backward (the encoder weight and bias gradients). The kernel names of the
separate steps do not show which layer a gradient belongs to, so they have no such split. All times
include the second pass for the AuxK term.

The compiled step has no stages, because the profiler cannot link its kernels to operations, so the
dense step is the reference here.
"""

import json
from pathlib import Path

from fsae.evaluation.tables import Column, Table, number

REFERENCE = "dense"
FUSED = ("cuda", "triton", "cuda-threshold", "cuda-tiled")

# Kernel name fragments of the sparse stage. The OpenAI kernels are sparse_dense (decode),
# dense_dense_sparseout (sparse_dot) and sparse_transpose_dense (scatter_add).
DECODE_KERNELS = ("sparse_decode", "triton_sparse_dense_matmul")
DECODER_BACKWARD_KERNELS = ("decode_backward",)
ENCODER_BACKWARD_KERNELS = ("encode_backward", "scatter_add_kernel")
BACKWARD_KERNELS = (
    "sparse_dot",
    "dot_kernel",
    "scatter",
    "triton_dense_dense_sparseout",
    "triton_sparse_transpose_dense",
    "indexFuncLargeIndex",
    "index_add",
    # The sort of the selections by latent before scatter_add.
    "DeviceRadixSort",
    "selection_keys",
    "row_starts",
)

COMPONENTS = (
    "encoder",
    "top-k",
    "encoder + top-k",
    "decode",
    "backward",
    "  decoder backward",
    "  encoder backward",
    "elementwise",
    "optimizer",
    "total",
)


def stage_ms(record: dict, *names: str) -> float:
    return sum(record["stages"][name]["ms"] for name in names if name in record["stages"])


def components(record: dict) -> dict[str, float | None]:
    """Returns the time in milliseconds of each component of one stage record."""
    stages = record["stages"]
    result: dict[str, float | None] = dict.fromkeys(COMPONENTS)
    encoder = stage_ms(record, "encoder product")
    other = 0.0
    if record["implementation"] == REFERENCE:
        # In some runs, the profiler links the dense encoder product to only some of the profiled
        # steps, so its time is divided by the share of linked steps, as in the report.
        linked = stages["encoder product"]["operations"]
        if 0 < linked < 1:
            encoder /= linked
        result["decode"] = stage_ms(record, "decoder product", "input gradient")
        result["  decoder backward"] = stage_ms(record, "latent gradient", "decoder weight gradient")
        result["  encoder backward"] = stage_ms(record, "encoder weight gradient")
        result["backward"] = result["  decoder backward"] + result["  encoder backward"]
    else:
        split = {"decode": 0.0, "backward": 0.0, "  decoder backward": 0.0, "  encoder backward": 0.0}
        for kernel in stages["sparse operations"]["kernels"]:
            name, ms = kernel["name"], kernel["ms"]
            if any(part in name for part in DECODE_KERNELS):
                split["decode"] += ms
            elif any(part in name for part in DECODER_BACKWARD_KERNELS):
                split["  decoder backward"] += ms
            elif any(part in name for part in ENCODER_BACKWARD_KERNELS):
                split["  encoder backward"] += ms
            elif any(part in name for part in BACKWARD_KERNELS):
                split["backward"] += ms
            else:
                # Gathers and other small PyTorch kernels count as elementwise work.
                other += ms
        result["decode"] = split["decode"]
        if record["implementation"] in FUSED:
            result["  decoder backward"] = split["  decoder backward"]
            result["  encoder backward"] = split["  encoder backward"] + split["backward"]
            result["backward"] = result["  decoder backward"] + result["  encoder backward"]
        else:
            result["backward"] = sum(value for key, value in split.items() if key != "decode")
    result["encoder"] = encoder
    result["top-k"] = stage_ms(record, "top-k selection")
    # The fused encoder does part of the selection, so only the sum compares like with like.
    result["encoder + top-k"] = result["encoder"] + result["top-k"]
    result["elementwise"] = other + stage_ms(
        record, "forward elementwise", "backward elementwise", "unattributed"
    )
    result["optimizer"] = stage_ms(record, "optimizer", "gradient clipping")
    result["total"] = sum(
        value
        for key, value in result.items()
        if value is not None and not key.startswith("  ") and key != "encoder + top-k"
    )
    return result


def print_components(path: Path) -> None:
    document = json.loads(path.read_text())
    records = [record for record in document["records"] if record["status"] == "ok"]
    gpu = document["environment"]["gpu"]
    shapes = list(dict.fromkeys(record["shape"]["name"] for record in records))
    for shape in shapes:
        found = {record["implementation"]: record for record in records if record["shape"]["name"] == shape}
        if REFERENCE not in found:
            continue
        names = [REFERENCE] + [name for name in found if name != REFERENCE]
        parts = {name: components(found[name]) for name in names}
        first = found[REFERENCE]
        print(f"\n{shape} ({first['shape']['base_model']}), {first['dead_fraction']:.1%} dead, {gpu}")
        columns = [Column("component", 18)]
        for name in names:
            columns.append(Column(f"{name} ms", max(len(name) + 3, 8), number(".2f")))
        for name in names[1:]:
            columns.append(Column(f"x {name}", max(len(name) + 2, 7), number(".2f")))
        table = Table(*columns)
        print(table.header())
        for component in COMPONENTS:
            times = [parts[name][component] for name in names]
            dense = times[0]
            speedups = [
                None if time is None or dense is None or time <= 0 else dense / time for time in times[1:]
            ]
            print(table.row(component, *times, *speedups))
