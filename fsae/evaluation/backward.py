"""
Times the backward pass of the sparse decoder and the sparse encoder, comparing the fused decoder
backward and the fused encoder backward under each accumulation strategy with separate kernels.

The decoder needs the gradients of the values and of W_dec. A "<backend> separate" row computes them
with that backend's sparse_dot and scatter_add, so "openai separate" is the sort that OpenAI's
released kernels use. A fused decoder row is one decode_backward launch. The encoder needs the
gradients of W_enc and b_enc, which a separate row computes with scatter_add and torch's index_add,
and a fused encoder row computes with one encode_backward launch. The input gradient of the encoder
is sparse_decode in every case and is not timed.

The sort and chunk strategies need the order from sort_by_latent, which a training step computes once
and shares between the decoder and the encoder. The "sort" row times the order alone, and the fused
rows with the sort and chunk strategies exclude it. The "step" rows time the decoder and encoder
backward together, as a training step runs them. Each result is checked against "cuda separate",
within TOLERANCE of the largest entry, before it is timed.
"""

from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import torch

from fsae.configs import SAEShape
from fsae.evaluation import trained
from fsae.evaluation.environment import collect_environment
from fsae.evaluation.records import save_run
from fsae.evaluation.tables import Column, Table, number
from fsae.evaluation.timing import TimingProtocol, measure
from fsae.kernels import load_backend, unavailable_reason
from fsae.sae.autograd import ORDERED_STRATEGIES

TABLE = Table(
    Column("shape", 14),
    Column("data", 7),
    Column("workload", 22),
    Column("status", 11),
    Column("median ms", 9, number(".3f")),
    Column("IQR ms", 7, number(".3f")),
    Column("CV %", 5, number(".1f")),
    Column("vs separate", 11, number(".2f")),
)

STRATEGIES = ("sort", "chunk", "atomic", "range")

# A result may differ from the reference by this fraction of the reference's largest entry, because
# the kernels add in other orders.
TOLERANCE = 1e-5


def backward_inputs(shape: SAEShape, data: str) -> dict[str, torch.Tensor]:
    """Returns the selections of a decoder and the gradients and inputs that its backward pass reads."""
    indices, values, decoder = trained.sparse_decode_inputs(shape, torch.int64, data)
    generator = torch.Generator(device="cuda").manual_seed(1)
    return {
        "indices": indices,
        "values": values,
        "decoder": decoder,
        "output_gradient": torch.randn(shape.batch, shape.d_in, device="cuda", generator=generator),
        "inputs": torch.randn(shape.batch, shape.d_in, device="cuda", generator=generator),
        "preactivation_gradient": torch.randn(shape.batch, shape.k, device="cuda", generator=generator),
    }


def workloads(tensors: dict[str, torch.Tensor], rows: int, backends: Sequence[str]) -> dict:
    """Returns the functions to time, by name. Each returns the gradients it computes."""
    indices, values, decoder = tensors["indices"], tensors["values"], tensors["decoder"]
    output_gradient, inputs = tensors["output_gradient"], tensors["inputs"]
    gradient = tensors["preactivation_gradient"]
    cuda = load_backend("cuda")
    order = cuda.sort_by_latent(indices, rows)

    def separate_decoder(backend):
        return (
            backend.sparse_dot(output_gradient, decoder, indices),
            backend.scatter_add(indices, values, output_gradient, rows),
        )

    def separate_encoder(backend):
        bias = torch.zeros(rows, device="cuda").index_add_(0, indices.flatten(), gradient.flatten())
        return backend.scatter_add(indices, gradient, inputs, rows), bias

    def fused_decoder(strategy, order):
        return cuda.decode_backward(indices, values, output_gradient, decoder, order, strategy)

    def fused_encoder(strategy, order):
        return cuda.encode_backward(indices, gradient, inputs, rows, order, strategy)

    def fused_step(strategy):
        order = cuda.sort_by_latent(indices, rows) if strategy in ORDERED_STRATEGIES else None
        return fused_decoder(strategy, order) + fused_encoder(strategy, order)

    functions = {"sort": ("order", lambda: cuda.sort_by_latent(indices, rows))}
    for name in backends:
        backend = load_backend(name)
        functions[f"decoder {name} separate"] = ("decoder", lambda backend=backend: separate_decoder(backend))
    for strategy in STRATEGIES:
        given = order if strategy in ORDERED_STRATEGIES else None
        functions[f"decoder K3 {strategy}"] = (
            "decoder",
            lambda strategy=strategy, given=given: fused_decoder(strategy, given),
        )
    for name in backends:
        backend = load_backend(name)
        functions[f"encoder {name} separate"] = ("encoder", lambda backend=backend: separate_encoder(backend))
    for strategy in STRATEGIES:
        given = order if strategy in ORDERED_STRATEGIES else None
        functions[f"encoder K4 {strategy}"] = (
            "encoder",
            lambda strategy=strategy, given=given: fused_encoder(strategy, given),
        )
    for name in backends:
        backend = load_backend(name)
        functions[f"step {name} separate"] = (
            "step",
            lambda backend=backend: separate_decoder(backend) + separate_encoder(backend),
        )
    for strategy in STRATEGIES:
        functions[f"step K3+K4 {strategy}"] = ("step", lambda strategy=strategy: fused_step(strategy))
    return functions


def run_backward_benchmark(
    backends: Sequence[str],
    shapes: Sequence[SAEShape],
    protocol: TimingProtocol,
    results: Path | None,
    data: str = trained.RANDOM,
) -> list[dict]:
    """Benchmarks the backward kernels and returns one record per shape and workload."""
    environment = collect_environment()
    backends = [name for name in backends if unavailable_reason(name) is None]
    print(f"sparse backward on {environment.gpu}, {data} data")
    print(TABLE.header())

    records = []
    for shape in shapes:
        records.extend(benchmark_shape(shape, backends, protocol, data))
        torch.cuda.empty_cache()

    if results is not None:
        parameters = {"backends": list(backends), "data": data}
        path = save_run(results, "backward", environment, protocol, parameters, records)
        print(f"\nwrote {path}")
    return records


def benchmark_shape(
    shape: SAEShape, backends: Sequence[str], protocol: TimingProtocol, data: str
) -> list[dict]:
    """Times every workload on one shape, prints a row for each, and returns their records."""
    tensors = backward_inputs(shape, data)
    functions = workloads(tensors, shape.d_sae, ["cuda", *[name for name in backends if name != "cuda"]])
    expected = {
        group: function()
        for group, function in (
            ("decoder", functions["decoder cuda separate"][1]),
            ("encoder", functions["encoder cuda separate"][1]),
            ("step", functions["step cuda separate"][1]),
        )
    }

    separate: dict[str, float] = {}
    records = []
    for workload, (group, function) in functions.items():
        record = {"shape": asdict(shape), "data": data, "workload": workload}
        try:
            if group in expected:
                for result, reference in zip(function(), expected[group], strict=True):
                    scale = reference.abs().max().item() if reference.numel() else 0.0
                    if not torch.allclose(result, reference, rtol=0.0, atol=TOLERANCE * scale + 1e-30):
                        raise ValueError(f"{workload} differs from cuda separate")
            timing = measure(function, protocol).timing
            record |= {"status": "ok", "timing": timing.summary()}
        except ValueError as error:
            print(error)
            record["status"] = "incorrect"
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            record["status"] = "oom"
        records.append(record)

        median = iqr = variation = ratio = None
        if record["status"] == "ok":
            median, iqr = timing.median_ms, timing.iqr_ms
            variation = 100 * timing.coefficient_of_variation
            if workload == f"{group} cuda separate":
                separate[group] = median
            if group in separate:
                ratio = separate[group] / median
        print(
            TABLE.row(shape.name, data, workload, record["status"], median, iqr, variation, ratio), flush=True
        )
    return records
