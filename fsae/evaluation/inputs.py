"""
Describes the trained inputs of the SAE of each base model, from its final weights and its last
training batch.

The first part is how unevenly the batch selects the latents: the share of all selections that go to
the most popular 1% and 10% of the latents, the share of tokens that select the most popular latent,
and the Gini coefficient of the selection counts, which is 0 when every latent is selected equally
often and close to 1 when a few latents take all selections.

The second part tests the model behind the number of candidates per tile of the fused encoder. That
model treats the number of a token's top k latents in one tile of 128 latents as a Poisson variable
with mean k / tiles, independently for each tile, and sets T so that a token falls back with a
probability below TILE_MISS. A token falls back when one tile holds at least T of its top k. The
table gives the share of tokens that fall back, measured and under the model, and the share of
(token, tile) pairs with at least 2 and at least T of the token's top k, measured and under the model.

The third part is the offset that the activations share: the norm of the mean activation against the
mean norm of an activation, the share of the mean square norm that the mean explains, and the mean
cosine similarity between an activation and the mean activation.
"""

import math
from pathlib import Path

import torch
from sae_lens import TopKTrainingSAE, TopKTrainingSAEConfig

from fsae.configs import resolve_shapes
from fsae.evaluation import trained
from fsae.evaluation.environment import collect_environment
from fsae.evaluation.records import save_run
from fsae.evaluation.tables import Column, Table, number
from fsae.paths import RESULTS_DIR
from fsae.sae.selection import TILE_LATENTS, dense_topk, tile_keep

SELECTION_TABLE = Table(
    Column("shape", 15),
    Column("tokens", 6),
    Column("fired %", 7, number(".1f")),
    Column("top 1% share", 12, number(".3f")),
    Column("top 10% share", 13, number(".3f")),
    Column("top latent tokens", 17, number(".3f")),
    Column("gini", 5, number(".3f")),
)
TILE_TABLE = Table(
    Column("shape", 15),
    Column("tiles", 5),
    Column("T", 2),
    Column("fallback", 8, number(".4f")),
    Column("model", 8, number(".2e")),
    Column(">=2 pairs", 9, number(".2e")),
    Column("model", 8, number(".2e")),
    Column(">=T pairs", 9, number(".2e")),
    Column("model", 8, number(".2e")),
    Column("max in tile", 11),
)
OFFSET_TABLE = Table(
    Column("shape", 15),
    Column("|mean|", 8, number(".2f")),
    Column("mean |x|", 8, number(".2f")),
    Column("mean share", 10, number(".3f")),
    Column("mean cos", 8, number(".3f")),
)


def poisson_tail(rate: float, at_least: int) -> float:
    """Returns the probability that a Poisson variable with mean `rate` is at least `at_least`."""
    below = sum(math.exp(-rate) * rate**value / math.factorial(value) for value in range(at_least))
    return max(0.0, 1.0 - below)


def gini(counts: torch.Tensor) -> float:
    """Returns the Gini coefficient of nonnegative counts."""
    ordered = torch.sort(counts.double()).values
    n = ordered.numel()
    ranks = torch.arange(1, n + 1, dtype=torch.float64, device=ordered.device)
    return float((2 * (ranks * ordered).sum() / (n * ordered.sum()) - (n + 1) / n).item())


@torch.no_grad()
def describe(shape) -> dict:
    """Returns the selection, tile and offset statistics of the trained inputs of one SAE."""
    inputs = trained.load(shape)
    config = TopKTrainingSAEConfig(
        d_in=shape.d_in, d_sae=shape.d_sae, k=shape.k, dtype="float32", device="cuda"
    )
    sae = TopKTrainingSAE(config)
    inputs.load_into(sae)
    activations = inputs.activations.cuda()
    # The same selection as the training step: the processed input, and the pre-activations scaled by
    # the decoder norms if the config rescales them.
    sae_in = sae.process_sae_in(activations)
    scales = sae.W_dec.norm(dim=-1) if config.rescale_acts_by_decoder_norm else None
    _, latents = dense_topk(sae_in, sae.W_enc, sae.b_enc, shape.k, scales)
    tokens = latents.shape[0]

    counts = torch.bincount(latents.flatten(), minlength=shape.d_sae)
    ordered = torch.sort(counts, descending=True).values
    total = latents.numel()
    selection = {
        "tokens": tokens,
        "fired_share": float((counts > 0).float().mean()),
        "top_1_percent_share": float(ordered[: math.ceil(0.01 * shape.d_sae)].sum() / total),
        "top_10_percent_share": float(ordered[: math.ceil(0.10 * shape.d_sae)].sum() / total),
        "top_latent_token_share": float(ordered[0] / tokens),
        "gini": gini(counts),
    }

    tiles = math.ceil(shape.d_sae / TILE_LATENTS)
    rate = shape.k / tiles
    keep = tile_keep(rate, tiles)
    per_tile = torch.zeros(tokens, tiles, device=latents.device)
    per_tile.scatter_add_(1, latents // TILE_LATENTS, torch.ones_like(latents, dtype=per_tile.dtype))
    largest = per_tile.max(dim=-1).values
    tail = poisson_tail(rate, keep)
    tile = {
        "tiles": tiles,
        "keep": keep,
        "fallback_share": float((largest >= keep).float().mean()),
        "model_fallback_share": 1.0 - (1.0 - tail) ** tiles,
        "pairs_at_least_2": float((per_tile >= 2).float().mean()),
        "model_pairs_at_least_2": poisson_tail(rate, 2),
        "pairs_at_least_keep": float((per_tile >= keep).float().mean()),
        "model_pairs_at_least_keep": tail,
        "largest_in_tile": int(largest.max()),
    }

    mean = activations.mean(dim=0)
    norms = activations.norm(dim=-1)
    offset = {
        "mean_norm": float(mean.norm()),
        "norm_mean": float(norms.mean()),
        "mean_share": float(mean.norm() ** 2 / (norms**2).mean()),
        "mean_cosine": float(torch.nn.functional.cosine_similarity(activations, mean[None], dim=-1).mean()),
    }
    return {"shape": shape.name, "selection": selection, "tiles": tile, "offset": offset}


def run_inputs_benchmark(shape_names: list[str], save: bool = True) -> Path | None:
    shapes = resolve_shapes(shape_names)
    records = [describe(shape) for shape in shapes]
    print("selection of the latents in the last training batch")
    print(SELECTION_TABLE.header())
    for record in records:
        s = record["selection"]
        print(
            SELECTION_TABLE.row(
                record["shape"],
                s["tokens"],
                100 * s["fired_share"],
                s["top_1_percent_share"],
                s["top_10_percent_share"],
                s["top_latent_token_share"],
                s["gini"],
            )
        )
    print("\ntop k per tile of 128 latents, measured and under the Poisson model")
    print(TILE_TABLE.header())
    for record in records:
        t = record["tiles"]
        print(
            TILE_TABLE.row(
                record["shape"],
                t["tiles"],
                t["keep"],
                t["fallback_share"],
                t["model_fallback_share"],
                t["pairs_at_least_2"],
                t["model_pairs_at_least_2"],
                t["pairs_at_least_keep"],
                t["model_pairs_at_least_keep"],
                t["largest_in_tile"],
            )
        )
    print("\noffset of the activations")
    print(OFFSET_TABLE.header())
    for record in records:
        o = record["offset"]
        print(
            OFFSET_TABLE.row(
                record["shape"], o["mean_norm"], o["norm_mean"], o["mean_share"], o["mean_cosine"]
            )
        )
    if not save:
        return None
    path = save_run(
        RESULTS_DIR,
        "inputs",
        collect_environment(),
        None,
        {"shapes": [shape.name for shape in shapes]},
        records,
    )
    print(f"\nwrote {path}")
    return path
