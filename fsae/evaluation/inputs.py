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

With `batches`, the same statistics are also computed on that many new batches of 4096 tokens from
the validation split, which the base model computes, and the last table gives their mean and range.
This tests the tile model on batches that the SAE did not train on.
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


# The columns of the table over new batches: the measured mean and range over the batches.
BATCHES_TABLE = Table(
    Column("shape", 15),
    Column("batches", 7),
    Column("fallback", 8, number(".2e")),
    Column("max", 8, number(".2e")),
    Column("model", 8, number(".2e")),
    Column(">=2 pairs", 9, number(".2e")),
    Column("min", 8, number(".2e")),
    Column("max", 8, number(".2e")),
    Column("model", 8, number(".2e")),
    Column("max in tile", 11),
    Column("gini", 5, number(".3f")),
    Column("mean share", 10, number(".3f")),
)
# The base model fills a buffer of 8 x 8 contexts of 1024 tokens, smaller than in training, so that
# the base model and the buffer fit on one GPU next to the SAE.
BUFFER_BATCHES = 8


def trained_sae(shape, inputs) -> TopKTrainingSAE:
    config = TopKTrainingSAEConfig(
        d_in=shape.d_in, d_sae=shape.d_sae, k=shape.k, dtype="float32", device="cuda"
    )
    sae = TopKTrainingSAE(config)
    inputs.load_into(sae)
    return sae


@torch.no_grad()
def describe(shape) -> dict:
    """Returns the selection, tile and offset statistics of the trained inputs of one SAE."""
    inputs = trained.load(shape)
    sae = trained_sae(shape, inputs)
    return {"shape": shape.name, **describe_batch(shape, sae, inputs.activations.cuda())}


@torch.no_grad()
def describe_batch(shape, sae: TopKTrainingSAE, activations: torch.Tensor) -> dict:
    """Returns the selection, tile and offset statistics of one batch of raw activations."""
    config = sae.cfg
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
    return {"selection": selection, "tiles": tile, "offset": offset}


def validation_batches(shape, batches: int):
    """
    Yields `batches` batches of raw activations of the base model with this shape, from the
    validation split, with the same hook, context and special-token handling as training.
    """
    from sae_lens.load_model import load_model
    from sae_lens.training.activations_store import ActivationsStore

    from fsae.train import TrainingSettings, build_runner_config, load_wikitext

    settings = TrainingSettings(
        model=trained.model_for(shape), log_to_wandb=False, n_batches_in_buffer=BUFFER_BATCHES
    )
    config = build_runner_config(settings)
    config.use_cached_activations = False
    config.cached_activations_path = None
    model = load_model(
        config.model_class_name,
        config.model_name,
        device="cuda",
        model_from_pretrained_kwargs=config.model_from_pretrained_kwargs,
        hook_names=[config.hook_name],
    )
    store = ActivationsStore.from_config(model, config, override_dataset=load_wikitext("validation"))
    try:
        for _ in range(batches):
            yield store.next_batch().float().cuda()
    finally:
        del store, model
        torch.cuda.empty_cache()


def describe_new_batches(shape, batches: int) -> dict:
    """Returns the statistics of each of `batches` new validation batches and their mean and range."""
    sae = trained_sae(shape, trained.load(shape))
    records = [describe_batch(shape, sae, batch) for batch in validation_batches(shape, batches)]
    tiles = [record["tiles"] for record in records]

    def over(part: str, key: str) -> dict:
        values = [record[part][key] for record in records]
        return {"mean": sum(values) / len(values), "min": min(values), "max": max(values)}

    summary = {
        "batches": len(records),
        "fallback_share": over("tiles", "fallback_share"),
        "model_fallback_share": tiles[0]["model_fallback_share"],
        "pairs_at_least_2": over("tiles", "pairs_at_least_2"),
        "model_pairs_at_least_2": tiles[0]["model_pairs_at_least_2"],
        "pairs_at_least_keep": over("tiles", "pairs_at_least_keep"),
        "model_pairs_at_least_keep": tiles[0]["model_pairs_at_least_keep"],
        "largest_in_tile": max(tile["largest_in_tile"] for tile in tiles),
        "gini": over("selection", "gini"),
        "top_latent_token_share": over("selection", "top_latent_token_share"),
        "mean_share": over("offset", "mean_share"),
    }
    return {"summary": summary, "batches": records}


def run_inputs_benchmark(shape_names: list[str], save: bool = True, batches: int = 0) -> Path | None:
    shapes = resolve_shapes(shape_names)
    records = [describe(shape) for shape in shapes]
    if batches > 0:
        for shape, record in zip(shapes, records, strict=True):
            record["new_batches"] = describe_new_batches(shape, batches)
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
    if batches > 0:
        print(f"\ntop k per tile over {batches} new validation batches, mean and range, and the model")
        print(BATCHES_TABLE.header())
        for record in records:
            b = record["new_batches"]["summary"]
            print(
                BATCHES_TABLE.row(
                    record["shape"],
                    b["batches"],
                    b["fallback_share"]["mean"],
                    b["fallback_share"]["max"],
                    b["model_fallback_share"],
                    b["pairs_at_least_2"]["mean"],
                    b["pairs_at_least_2"]["min"],
                    b["pairs_at_least_2"]["max"],
                    b["model_pairs_at_least_2"],
                    b["largest_in_tile"],
                    b["gini"]["mean"],
                    b["mean_share"]["mean"],
                )
            )
    if not save:
        return None
    path = save_run(
        RESULTS_DIR,
        "inputs",
        collect_environment(),
        None,
        {"shapes": [shape.name for shape in shapes], "batches": batches},
        records,
    )
    print(f"\nwrote {path}")
    return path
