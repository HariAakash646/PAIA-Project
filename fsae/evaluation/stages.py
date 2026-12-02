"""
Breaks the kernel time of a training step into stages with the PyTorch profiler.

The profiler records every GPU kernel through CUPTI, with its duration and the PyTorch operation that
launched it. The six dense matrix products are told apart by the shape of their output and by whether
they run in the backward pass. With B tokens, width d_in and d_sae latents, they are:

- the encoder product, a forward product with a (B, d_sae) output,
- the decoder product, a forward product with a (B, d_in) output,
- the latent gradient, a backward product with a (B, d_sae) output,
- the input gradient, a backward product with a (B, d_in) output,
- the decoder weight gradient, a backward product with a (d_sae, d_in) output,
- the encoder weight gradient, a backward product with a (d_in, d_sae) output.

The other stages are the top-k selection (torch.topk and sorts), the sparse operations (Triton,
CUDA and gather kernels that work on the selected latents), the elementwise and memory kernels of the
forward and backward passes, the gradient clipping, and the Adam update. Kernels inside a CUDA graph
are not attributed to operations, so the compiled implementation is not supported here.

For each matrix product the record also holds its floating-point operations and the smallest number
of bytes it can move, which is its inputs and its output each read or written once. The bytes are a
lower bound, because the hardware counters that measure DRAM traffic are not readable on ada.
"""

import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import torch
from torch.autograd.profiler_util import FunctionEvent
from torch.profiler import ProfilerActivity, profile

from fsae.configs import SAEShape
from fsae.evaluation import trained
from fsae.evaluation.environment import collect_environment
from fsae.evaluation.records import save_run
from fsae.evaluation.step import CLIPPING, build_step
from fsae.evaluation.tables import Column, Table, number
from fsae.kernels import unavailable_reason
from fsae.sae import COMPILED, SAE_LENS_IMPLEMENTATIONS
from fsae.sae.selection import FUSED_ENCODER

WARMUP_STEPS = 3

ENCODER = "encoder product"
DECODER = "decoder product"
LATENT_GRADIENT = "latent gradient"
INPUT_GRADIENT = "input gradient"
DECODER_WEIGHT_GRADIENT = "decoder weight gradient"
ENCODER_WEIGHT_GRADIENT = "encoder weight gradient"
SELECTION = "top-k selection"
SPARSE = "sparse operations"
FORWARD_ELEMENTWISE = "forward elementwise"
BACKWARD_ELEMENTWISE = "backward elementwise"
OPTIMIZER = "optimizer"
UNATTRIBUTED = "unattributed"

# The kernels of the fused encoder, which run from the C++ extension.
FUSED_KERNEL = re.compile("encode_candidates|encode_tiles")

STAGES = (
    ENCODER,
    SELECTION,
    DECODER,
    LATENT_GRADIENT,
    DECODER_WEIGHT_GRADIENT,
    INPUT_GRADIENT,
    ENCODER_WEIGHT_GRADIENT,
    SPARSE,
    FORWARD_ELEMENTWISE,
    BACKWARD_ELEMENTWISE,
    CLIPPING,
    OPTIMIZER,
    UNATTRIBUTED,
)

# PyTorch operations that run a dense matrix product.
MATRIX_PRODUCTS = {"aten::mm", "aten::addmm"}
# PyTorch operations of the top-k selection.
SELECTIONS = {"aten::topk", "aten::sort"}
# PyTorch operations of the gather backend and of sparsify that work on the selected latents.
SPARSE_OPERATIONS = {
    "aten::bmm",
    "aten::index",
    "aten::index_add_",
    "aten::_embedding_bag",
    "aten::_embedding_bag_forward_only",
    "aten::embedding_dense_backward",
}

TABLE = Table(
    Column("shape", 14),
    Column("dead", 4, number(".1f")),
    Column("impl", 8),
    Column("status", 11),
    Column("kernel ms", 9, number(".2f")),
    Column("encoder", 7, number(".1f")),
    Column("select", 6, number(".1f")),
    Column("4 bwd", 6, number(".1f")),
    Column("sparse", 6, number(".1f")),
    Column("elementwise", 11, number(".1f")),
    Column("optimizer", 9, number(".1f")),
)


def run_stage_benchmark(
    implementations: Sequence[str],
    shapes: Sequence[SAEShape],
    dead_fractions: Sequence[float],
    steps: int,
    results: Path | None,
    data: str = trained.RANDOM,
) -> list[dict]:
    """
    Profiles the training step and returns one record per shape, dead fraction and implementation.

    With trained data, each shape has the one dead fraction of its trained SAE, as in the step benchmark.

    The table shows the share of the kernel time, in percent, of the encoder product, the
    selection, the four backward products, the sparse operations, the elementwise kernels of both
    passes, and the optimizer. If `results` is a directory, the run is saved there.
    """
    environment = collect_environment()
    print(f"stage breakdown of the SAE training step on {environment.gpu}, {data} data, {steps} steps each")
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
                record |= profile_implementation(implementation, shape, dead_fraction, steps, data)
                records.append(record)
                print(table_row(record), flush=True)

    if results is not None:
        parameters = {
            "implementations": list(implementations),
            "dead_fractions": list(dead_fractions),
            "data": data,
            "steps": steps,
            "warmup_steps": WARMUP_STEPS,
        }
        path = save_run(results, "stages", environment, None, parameters, records)
        print(f"\nwrote {path}")
    return records


def table_row(record: dict) -> str:
    shares = {}
    if record["status"] == "ok":
        total = record["kernel_ms"]
        stages = record["stages"]

        def share(*names: str) -> float:
            return 100 * sum(stages[name]["ms"] for name in names) / total

        shares = {
            "encoder": share(ENCODER),
            "select": share(SELECTION),
            "backward": share(
                LATENT_GRADIENT, DECODER_WEIGHT_GRADIENT, INPUT_GRADIENT, ENCODER_WEIGHT_GRADIENT
            ),
            "sparse": share(SPARSE),
            "elementwise": share(FORWARD_ELEMENTWISE, BACKWARD_ELEMENTWISE),
            "optimizer": share(CLIPPING, OPTIMIZER),
        }
    return TABLE.row(
        record["shape"]["name"],
        record["dead_fraction"],
        record["implementation"],
        record["status"],
        record.get("kernel_ms"),
        shares.get("encoder"),
        shares.get("select"),
        shares.get("backward"),
        shares.get("sparse"),
        shares.get("elementwise"),
        shares.get("optimizer"),
    )


def profile_implementation(
    implementation: str, shape: SAEShape, dead_fraction: float, steps: int, data: str
) -> dict:
    """
    Profiles one implementation and returns its stages per step.

    The result always has a "status", which is "ok", "unavailable", "unsupported" or "oom". When the
    status is "ok", it also has the total "kernel_ms" per step and the "stages".
    """
    if implementation == COMPILED:
        return {"status": "unsupported"}
    if implementation not in SAE_LENS_IMPLEMENTATIONS and unavailable_reason(implementation) is not None:
        return {"status": "unavailable"}
    try:
        step = build_step(implementation, shape, dead_fraction, data)
        for _ in range(WARMUP_STEPS):
            step()
        torch.cuda.synchronize()
        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True
        ) as profiler:
            for _ in range(steps):
                step()
            torch.cuda.synchronize()
    except torch.OutOfMemoryError:
        return {"status": "oom"}
    except NotImplementedError as error:
        return {"status": "unsupported", "error": str(error).split(". ")[0]}
    finally:
        torch.cuda.empty_cache()
    return {"status": "ok", **summarize(profiler.events(), shape, steps)}


def summarize(events: list[FunctionEvent], shape: SAEShape, steps: int) -> dict:
    """Adds the kernel time of every operation into its stage, and returns the totals per step."""
    milliseconds: dict[str, float] = defaultdict(float)
    calls: dict[str, int] = defaultdict(int)
    flops: dict[str, float] = defaultdict(float)
    minimum_bytes: dict[str, float] = defaultdict(float)
    kernels: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))

    # Kernel time by kernel name, over all kernels and over the kernels that an operation launched.
    recorded: dict[str, float] = defaultdict(float)
    attributed: dict[str, float] = defaultdict(float)
    for event in events:
        if event.device_type != torch.autograd.DeviceType.CPU or not event.kernels:
            continue
        stage, product = classify(event, shape)
        for kernel in event.kernels:
            # Kernel durations are in microseconds.
            duration = kernel.duration / 1e3
            milliseconds[stage] += duration
            kernels[stage][kernel.name] += duration
            attributed[kernel.name] += duration
        calls[stage] += 1
        if product is not None:
            rows, inner, columns = product
            flops[stage] += 2 * rows * inner * columns
            minimum_bytes[stage] += 4 * (rows * inner + inner * columns + rows * columns)

    # Kernels that no operation launched, such as those inside CUDA graphs, count as unattributed. The
    # profiler also lists each record_function range, such as the optimizer step, as a GPU event that
    # spans its kernels, so those ranges are left out of the total.
    for event in events:
        if event.device_type == torch.autograd.DeviceType.CUDA and not event.is_user_annotation:
            recorded[event.name] += event.time_range.elapsed_us() / 1e3
    total = sum(recorded.values())
    for name, duration in recorded.items():
        missing = duration - attributed[name]
        if missing > 1e-6:
            # The fused encoder kernel runs from the C++ extension inside the fused encoder range,
            # which the profiler does not link it to.
            stage = ENCODER if FUSED_KERNEL.search(name) else UNATTRIBUTED
            milliseconds[stage] += missing
            kernels[stage][name] += missing

    stages = {}
    for stage in STAGES:
        entry = {"ms": milliseconds[stage] / steps, "operations": calls[stage] / steps}
        if flops[stage]:
            seconds = milliseconds[stage] * 1e-3
            entry["gflop"] = flops[stage] / steps / 1e9
            entry["minimum_mb"] = minimum_bytes[stage] / steps / 1e6
            entry["tflops"] = flops[stage] / seconds / 1e12
            entry["intensity"] = flops[stage] / minimum_bytes[stage]
        # The sparse stage keeps every kernel, so its time can be split into the decoder, the decoder
        # backward and the encoder backward. The other stages keep their three slowest kernels.
        largest = sorted(kernels[stage].items(), key=lambda item: item[1], reverse=True)
        if stage != SPARSE:
            largest = largest[:3]
        entry["kernels"] = [{"name": name, "ms": duration / steps} for name, duration in largest]
        stages[stage] = entry
    return {"kernel_ms": total / steps, "stages": stages}


def classify(event: FunctionEvent, shape: SAEShape) -> tuple[str, tuple[int, int, int] | None]:
    """
    Returns the stage of one profiled operation, and the (rows, inner, columns) sizes of its matrix
    product if it is one of the six dense products.
    """
    phase = phase_of(event)
    if phase in (CLIPPING, OPTIMIZER):
        return phase, None
    if phase == FUSED_ENCODER:
        # The fused encoder runs encode_tiles or encode_candidates, a top-k over the candidates, and the
        # dense products of the fallback tokens.
        return (SELECTION if event.name in SELECTIONS else ENCODER), None
    backward = phase == "backward"
    if event.name in MATRIX_PRODUCTS:
        product = matrix_product_sizes(event.input_shapes)
        if product is not None:
            rows, _, columns = product
            stage = dense_product_stage((rows, columns), shape, backward)
            if stage is not None:
                return stage, product
    if event.name in SELECTIONS:
        return SELECTION, None
    if event.name in SPARSE_OPERATIONS or not event.name.startswith("aten::"):
        # Triton and CUDA kernels launched from Python have no aten operation, so they are counted
        # under the record function or the autograd node that was active when they started.
        return SPARSE, None
    return (BACKWARD_ELEMENTWISE if backward else FORWARD_ELEMENTWISE), None


def phase_of(event: FunctionEvent) -> str:
    """
    Returns "backward", CLIPPING, OPTIMIZER, FUSED_ENCODER or "forward", from the operations that
    enclose `event`.
    """
    parent = event
    while parent is not None:
        if parent.name == FUSED_ENCODER:
            return FUSED_ENCODER
        if parent.name.startswith("autograd::engine::evaluate_function"):
            return "backward"
        if parent.name == CLIPPING:
            return CLIPPING
        if parent.name.startswith("Optimizer."):
            return OPTIMIZER
        parent = parent.cpu_parent
    return "forward"


def matrix_product_sizes(input_shapes: list) -> tuple[int, int, int] | None:
    """
    Returns (rows, inner, columns) of a product from its input shapes.

    aten::mm has inputs (rows, inner) and (inner, columns). aten::addmm has the bias first, then the
    same two matrices, then two scalars.
    """
    matrices = [shape for shape in input_shapes if len(shape) == 2]
    if len(matrices) < 2:
        return None
    (rows, inner), (_, columns) = matrices[-2], matrices[-1]
    return rows, inner, columns


def dense_product_stage(output: tuple[int, int], shape: SAEShape, backward: bool) -> str | None:
    """Returns the dense product that has this output shape, or None if no product has it."""
    batch, width, latents = shape.batch, shape.d_in, shape.d_sae
    if output == (batch, latents):
        return LATENT_GRADIENT if backward else ENCODER
    if output == (batch, width):
        return INPUT_GRADIENT if backward else DECODER
    if output == (latents, width):
        return DECODER_WEIGHT_GRADIENT
    if output == (width, latents):
        return ENCODER_WEIGHT_GRADIENT
    return None
