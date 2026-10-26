"""
Training-step benchmark, which is experiment E3 of the proposal.

The benchmark measures the time and energy of one full SAE training step for each implementation. A
step is the forward pass, the backward pass, gradient clipping and an Adam update. The inputs are
random activations, so the base language model does not run.

The implementations are the dense sae_lens step (B0), the same step under torch.compile (B1), the
sae_lens step with sparse activations (B7), the step of the sparsify library (B3), and the sparse
step on each kernel backend, which includes the OpenAI kernels (B2) and the gather backend (B4). With
`data` set to "trained", the step starts from a trained SAE and runs on its last training batch and
its dead latents instead, as source/evaluation/trained.py describes. The
speedup column is the dense time divided by the implementation's time. It can be compared with the
ideal speedup 6 / (1 + 5 k / n) from Equation (4) of the proposal.
"""

import gc
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path

import torch
from sae_lens import TopKTrainingSAEConfig
from sae_lens.saes.sae import TrainStepInput

from source.backends import unavailable_reason
from source.configs import SAEShape
from source.evaluation import trained
from source.evaluation.energy import EnergyMeter, EnergyProtocol
from source.evaluation.environment import collect_environment
from source.evaluation.records import save_run
from source.evaluation.tables import Column, Table, number
from source.evaluation.timing import TimingProtocol, measure
from source.sae import COMPILED, DENSE, SAE_LENS_IMPLEMENTATIONS, SPARSIFY, TORCH_SPARSE, training_sae_class

LEARNING_RATE = 2e-4
MAX_GRADIENT_NORM = 1.0

# The name of the profiler range around the gradient clipping. The stage breakdown reads it.
CLIPPING = "gradient clipping"

# The compile mode of baseline B1. It autotunes the matrix products and records CUDA graphs, which
# replay the kernels of a step with one launch.
COMPILE_MODE = "max-autotune"

TABLE = Table(
    Column("shape", 14),
    Column("d_in", 5),
    Column("d_sae", 6),
    Column("k", 4),
    Column("dead", 4, number(".1f")),
    Column("impl", 7),
    Column("status", 11),
    Column("median ms", 9, number(".2f")),
    Column("IQR ms", 7, number(".2f")),
    Column("CV %", 5, number(".1f")),
    Column("peak GB", 7, number(".2f")),
    Column("J", 6, number(".2f")),
    Column("speedup", 7, number(".2f")),
    Column("S_ideal", 7, number(".2f")),
)


def run_step_benchmark(
    implementations: Sequence[str],
    shapes: Sequence[SAEShape],
    dead_fractions: Sequence[float],
    protocol: TimingProtocol,
    energy: EnergyProtocol | None,
    results: Path | None,
    data: str = trained.RANDOM,
) -> list[dict]:
    """
    Benchmarks the training step and returns one record per shape, dead fraction and implementation.

    A nonzero dead fraction marks that share of the latents as dead, which enables the AuxK loss. With
    trained data, each shape has the one dead fraction of its trained SAE. If
    `energy` is None, the benchmark skips the energy measurement. If `results` is a directory, the run
    is saved there.
    """
    environment = collect_environment()
    meter = None if energy is None else EnergyMeter()
    print(f"SAE training step on {environment.gpu}, {data} data")
    if meter is not None:
        print(f"energy from the NVML {meter.source}, idle power {meter.idle_watts:.1f} W")
    print(TABLE.header())

    records = []
    for shape in shapes:
        for dead_fraction in trained.dead_fractions(shape, dead_fractions, data):
            dense = None
            for implementation in implementations:
                record = {
                    "shape": asdict(shape),
                    "data": data,
                    "dead_fraction": dead_fraction,
                    "implementation": implementation,
                    "ideal_speedup": shape.ideal_speedup,
                }
                record |= measure_implementation(
                    implementation, shape, dead_fraction, protocol, meter, energy, data
                )
                median = iqr = variation = memory = joules = speedup = None
                if record["status"] == "ok":
                    timing = record["timing"]
                    median = timing["median_ms"]
                    iqr = timing["iqr_ms"]
                    variation = 100 * timing["cv"]
                    memory = record["peak_memory_bytes"] / 1e9
                    if "energy" in record:
                        joules = record["energy"]["median_j"]
                    if implementation == DENSE:
                        dense = median
                    elif dense is not None:
                        speedup = dense / median
                records.append(record)
                row = TABLE.row(
                    shape.name,
                    shape.d_in,
                    shape.d_sae,
                    shape.k,
                    dead_fraction,
                    implementation,
                    record["status"],
                    median,
                    iqr,
                    variation,
                    memory,
                    joules,
                    speedup,
                    shape.ideal_speedup,
                )
                print(row, flush=True)

    if results is not None:
        parameters = {
            "implementations": list(implementations),
            "dead_fractions": list(dead_fractions),
            "data": data,
            "learning_rate": LEARNING_RATE,
        }
        if energy is not None:
            parameters["energy"] = asdict(energy)
        path = save_run(results, "step", environment, protocol, parameters, records)
        print(f"\nwrote {path}")
    return records


def measure_implementation(implementation, shape, dead_fraction, protocol, meter, energy, data) -> dict:
    """
    Measures the time, peak memory and energy of one implementation's training step.

    The result always has a "status", which is "ok", "unavailable", "unsupported" or "oom". The status
    is "unsupported" when PyTorch has no kernel for an operation of the step, and the result then also
    has the "error" message. When the status is "ok",
    it also has the "timing" summary, the "peak_memory_bytes", and the "energy" summary unless `meter`
    is None.
    """
    if implementation not in SAE_LENS_IMPLEMENTATIONS and unavailable_reason(implementation) is not None:
        return {"status": "unavailable"}
    try:
        return measure_step(implementation, shape, dead_fraction, protocol, meter, energy, data)
    except torch.OutOfMemoryError:
        return {"status": "oom"}
    except NotImplementedError as error:
        message = str(error).split(". ")[0]
        print(f"{implementation} is unsupported: {message}")
        return {"status": "unsupported", "error": message}
    finally:
        if implementation == COMPILED:
            # The compiled graphs and the memory pools of their CUDA graphs outlive the SAE, so they
            # are released here, before the next implementation runs.
            from torch._inductor import cudagraph_trees

            torch._dynamo.reset()
            cudagraph_trees.reset_cudagraph_trees()
        # The SAE and optimizer of measure_step are freed by now, so this returns their memory.
        gc.collect()
        torch.cuda.empty_cache()


def measure_step(implementation, shape, dead_fraction, protocol, meter, energy, data) -> dict:
    step = build_step(implementation, shape, dead_fraction, data)
    measurement = measure(step, protocol)
    result = {
        "status": "ok",
        "timing": measurement.timing.summary(),
        "peak_memory_bytes": measurement.peak_memory_bytes,
    }
    if meter is not None:
        seconds = measurement.timing.median_ms * 1e-3
        result["energy"] = meter.measure(step, seconds, energy).summary()
    return result


def build_step(
    implementation: str, shape: SAEShape, dead_fraction: float, data: str = trained.RANDOM
) -> Callable[[], None]:
    """
    Creates an SAE, an optimizer and a batch of inputs, and returns one training step on them.

    With random data, the SAE has sae_lens's initial weights, the inputs are random and a share of
    `dead_fraction` of the latents is dead. With trained data, the SAE has the trained weights, and the
    inputs and the dead latents are those of the last training step, so `dead_fraction` is not used.
    """
    inputs = trained.load(shape) if data == trained.TRAINED else None
    if implementation == SPARSIFY:
        from baseline.sparsify import build_step as build_sparsify_step

        return build_sparsify_step(shape, dead_fraction, LEARNING_RATE, MAX_GRADIENT_NORM, inputs)

    config = TopKTrainingSAEConfig(
        d_in=shape.d_in,
        d_sae=shape.d_sae,
        k=shape.k,
        dtype="float32",
        device="cuda",
        use_sparse_activations=implementation == TORCH_SPARSE,
    )
    torch.manual_seed(0)
    sae = training_sae_class(implementation)(config)
    if inputs is None:
        activations = torch.randn(shape.batch, shape.d_in, device="cuda")
        dead = torch.rand(shape.d_sae, device="cuda") < dead_fraction
    else:
        inputs.load_into(sae)
        activations = inputs.activations.cuda()
        dead = inputs.dead.cuda()
    optimizer = torch.optim.Adam(sae.parameters(), lr=LEARNING_RATE)
    step_input = TrainStepInput(
        sae_in=activations,
        coefficients={},
        dead_neuron_mask=dead,
        n_training_steps=0,
        is_logging_step=False,
    )

    forward = sae.training_forward_pass
    if implementation == COMPILED:
        # torch.compile caches its work per function and stops recompiling after a fixed number of
        # new SAEs, so the cache is cleared and every SAE is compiled from the start.
        torch._dynamo.reset()
        forward = torch.compile(forward, mode=COMPILE_MODE)

    def step() -> None:
        if implementation == COMPILED:
            # CUDA graphs reuse the memory of their outputs, so each step starts a new graph iteration.
            torch.compiler.cudagraph_mark_step_begin()
        output = forward(step_input)
        output.loss.backward()
        with torch.profiler.record_function(CLIPPING):
            torch.nn.utils.clip_grad_norm_(sae.parameters(), MAX_GRADIENT_NORM)
        optimizer.step()
        optimizer.zero_grad()

    return step
