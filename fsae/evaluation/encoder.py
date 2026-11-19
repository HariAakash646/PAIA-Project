"""
Times the fused encoder against the dense product and torch.topk.

"dense product" is the cuBLAS product inputs @ W_enc + b_enc.
"dense top-k" adds torch.topk to it, which is the selection of the dense step. "<backend> product" is
encode_candidates with an infinite threshold, which keeps no values, so it times the kernel's own
matrix product against cuBLAS. "<backend> fused" is the whole fused selection, including the top-k
over the candidates and the dense fallback. A backend with encode_tiles, such as "cuda", selects
from the largest values of each tile of 128 latents. A backend without it, such as "triton" or
"cuda-threshold", selects from the values above a threshold taken from a previous batch.

"latent MB" is the size of the tensor that the selection writes and reads again. It is the tokens x
d_sae pre-activations for the dense path, the tokens x tiles x keep candidates of the per-tile
selection, and the tokens x capacity candidate buffer of the threshold selection. "fallback" is the
number of tokens that the fused selection recomputed densely.

With random data, the threshold comes from a second batch of the same distribution. With trained data
only one batch exists, so the threshold comes from that batch itself, which makes the fallback count
lower than in training.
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
from fsae.sae.selection import CAPACITY_FACTOR, TILE_LATENTS, dense_topk, select, tile_keep

TABLE = Table(
    Column("shape", 14),
    Column("workload", 15),
    Column("status", 11),
    Column("median ms", 9, number(".3f")),
    Column("IQR ms", 7, number(".3f")),
    Column("CV %", 5, number(".1f")),
    Column("latent MB", 9, number(".1f")),
    Column("fallback", 8),
    Column("vs dense", 8, number(".2f")),
)

# A selected value may differ from cuBLAS's by this much, because the kernels add in another order.
TOLERANCE = 1e-4


def encoder_inputs(shape: SAEShape, data: str) -> tuple[torch.Tensor, ...]:
    """Returns the inputs, W_enc, b_enc and a second batch of inputs that sets the threshold."""
    if data == trained.TRAINED:
        loaded = trained.load(shape)
        weights = {name: tensor.cuda() for name, tensor in loaded.weights.items()}
        inputs = (loaded.activations.cuda() - weights["b_dec"]).contiguous()
        return inputs, weights["W_enc"].contiguous(), weights["b_enc"].contiguous(), inputs
    generator = torch.Generator(device="cuda").manual_seed(0)
    batches = torch.randn(2, shape.batch, shape.d_in, device="cuda", generator=generator)
    encoder = torch.randn(shape.d_in, shape.d_sae, device="cuda", generator=generator) / shape.d_in**0.5
    bias = torch.randn(shape.d_sae, device="cuda", generator=generator) * 0.1
    return batches[0], encoder, bias, batches[1]


def run_encoder_benchmark(
    backends: Sequence[str],
    shapes: Sequence[SAEShape],
    protocol: TimingProtocol,
    results: Path | None,
    data: str = trained.RANDOM,
) -> list[dict]:
    """Benchmarks the dense and the fused encoder and returns one record per shape and workload."""
    environment = collect_environment()
    print(f"encoder product and top-k on {environment.gpu}, {data} data")
    print(TABLE.header())
    # TF32 would change the dense product, and so the latents it selects.
    torch.backends.cuda.matmul.allow_tf32 = False

    records = []
    for shape in shapes:
        records.extend(benchmark_shape(shape, backends, protocol, data))
        torch.cuda.empty_cache()

    if results is not None:
        parameters = {"backends": list(backends), "data": data, "capacity_factor": CAPACITY_FACTOR}
        path = save_run(results, "encoder", environment, protocol, parameters, records)
        print(f"\nwrote {path}")
    return records


def benchmark_shape(
    shape: SAEShape, backends: Sequence[str], protocol: TimingProtocol, data: str
) -> list[dict]:
    """Times every workload on one shape, prints a row for each, and returns their records."""
    inputs, encoder, bias, earlier = encoder_inputs(shape, data)
    k = shape.k
    ones = torch.ones_like(bias)
    dense_bytes = shape.batch * shape.d_sae * 4
    tiles = -(-shape.d_sae // TILE_LATENTS)
    tile_bytes = shape.batch * tiles * tile_keep(k / tiles, tiles) * 8
    threshold_bytes = shape.batch * CAPACITY_FACTOR * k * 8
    expected = dense_topk(inputs, encoder, bias, k).values.sort(dim=-1).values

    # Each workload is a function to time, the backend and threshold of a fused selection or None,
    # and the size of its latent tensor or None.
    workloads = {
        "dense product": (lambda: inputs @ encoder + bias, None, dense_bytes),
        "dense top-k": (lambda: dense_topk(inputs, encoder, bias, k), None, dense_bytes),
    }
    records = []
    for name in backends:
        if unavailable_reason(name) is not None or load_backend(name).encode_candidates is None:
            records.append({"shape": asdict(shape), "data": data, "workload": name, "status": "unavailable"})
            continue
        backend = load_backend(name)
        threshold = select(backend, earlier, encoder, bias, k, None).threshold
        workloads[f"{name} product"] = (
            lambda backend=backend: backend.encode_candidates(inputs, encoder, bias, ones, float("inf"), 1),
            None,
            None,
        )
        workloads[f"{name} fused"] = (
            lambda backend=backend, threshold=threshold: select(backend, inputs, encoder, bias, k, threshold),
            (backend, threshold),
            tile_bytes if backend.encode_tiles is not None else threshold_bytes,
        )

    dense_median = None
    for workload, (function, fused, latent_bytes) in workloads.items():
        record = {"shape": asdict(shape), "data": data, "workload": workload, "latent_bytes": latent_bytes}
        fallback = None
        try:
            if fused is not None:
                selection = select(fused[0], inputs, encoder, bias, k, fused[1])
                fallback = record["fallback_tokens"] = selection.fallback
                record["threshold"] = fused[1]
                values = selection.values.sort(dim=-1).values
                if not torch.allclose(values, expected, atol=TOLERANCE, rtol=TOLERANCE):
                    raise ValueError(f"{workload} selected other values than torch.topk")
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
            if workload == "dense top-k":
                dense_median = median
            if dense_median is not None and workload != "dense product":
                ratio = dense_median / median
        megabytes = None if latent_bytes is None else latent_bytes / 1e6
        print(
            TABLE.row(
                shape.name,
                workload,
                record["status"],
                median,
                iqr,
                variation,
                megabytes,
                "" if fallback is None else fallback,
                ratio,
            ),
            flush=True,
        )
    return records
