"""
Benchmark inputs from a trained SAE, so the benchmarks run on the latents that real activations select.

The random inputs of the benchmarks select latents almost uniformly. A trained SAE fires a few
latents far more often than the rest, which changes how often a kernel rereads the same weight row
and how many selections add into the same gradient row. At the end of every training run,
`save_benchmark_inputs` saves the dead-latent mask of the last step and the last training batch of
activations next to the SAE that sae_lens saves. With `--data trained`, a benchmark loads the dense
run of the base model whose SAE has the benchmark's shape, so only the four proposal shapes have
trained inputs.

sae_lens folds the activation scale into the weights when training ends, so the saved weights take
the raw activations of the batch. It also folds the decoder norms into the encoder, so every decoder
row has norm 1. The training config rescales the pre-activations by the decoder norms before the
top-k, and with unit norms that rescaling leaves them unchanged, so a step on the saved weights
selects the same latents as the final weights do before the folding.
"""

import functools
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from source.configs import SAEShape
from source.evaluation.correctness import sparse_decode_inputs as random_decode_inputs
from source.paths import SCRATCH_DIR

RANDOM = "random"
TRAINED = "trained"
DATA = (RANDOM, TRAINED)

# sae_lens's names for the weights file of a saved SAE and for the four tensors in it.
WEIGHTS_FILENAME = "sae_weights.safetensors"
WEIGHT_NAMES = ("W_enc", "b_enc", "W_dec", "b_dec")
# The file that save_benchmark_inputs writes. It holds 34 MB for Qwen3 1.7B, which is the 4096
# activations of the last batch and one byte per latent for the mask.
BENCHMARK_FILENAME = "benchmark.safetensors"


@dataclass(frozen=True)
class TrainedInputs:
    """
    The weights, dead-latent mask and activations of one trained SAE.

    They stay on the CPU, so that a cached copy does not count toward the peak GPU memory of a step.
    """

    weights: dict[str, torch.Tensor]
    dead: torch.Tensor
    activations: torch.Tensor

    @property
    def dead_fraction(self) -> float:
        return self.dead.float().mean().item()

    @torch.no_grad()
    def load_into(self, sae: torch.nn.Module) -> None:
        """Copies the trained weights into an sae_lens SAE of the same shape, on the SAE's device."""
        for name in WEIGHT_NAMES:
            getattr(sae, name).copy_(self.weights[name])


def save_benchmark_inputs(directory: Path, dead: torch.Tensor, activations: torch.Tensor) -> Path:
    """Saves the dead-latent mask and a batch of raw activations into the directory of a saved SAE."""
    path = directory / BENCHMARK_FILENAME
    tensors = {"dead": dead.bool().contiguous().cpu(), "activations": activations.float().contiguous().cpu()}
    save_file(tensors, str(path))
    return path


def model_for(shape: SAEShape) -> str:
    """Returns the base model whose SAE has this shape."""
    from source.train import BASE_MODELS

    for model, base_model in BASE_MODELS.items():
        if base_model.shape.name == shape.name:
            return model
    raise ValueError(
        f"no base model has an SAE of shape {shape.name}, so it has no trained inputs. "
        "With --data trained, use --shapes proposal."
    )


@functools.cache
def load(shape: SAEShape) -> TrainedInputs:
    """Loads the trained inputs of the dense training run of the base model with this shape."""
    from source.train import TrainingSettings

    settings = TrainingSettings(model=model_for(shape))
    directory = settings.output_dir / settings.run_name
    for name in (WEIGHTS_FILENAME, BENCHMARK_FILENAME):
        if not (directory / name).exists():
            raise FileNotFoundError(
                f"{directory / name} does not exist. Train the dense SAE of {settings.model} first, "
                f"with FUSED_SAE_SCRATCH set to the same directory, which is {SCRATCH_DIR} now."
            )
    weights = load_file(str(directory / WEIGHTS_FILENAME))
    tensors = load_file(str(directory / BENCHMARK_FILENAME))
    inputs = TrainedInputs({name: weights[name] for name in WEIGHT_NAMES}, tensors["dead"], tensors["activations"])
    if inputs.activations.shape != (shape.batch, shape.d_in) or inputs.dead.shape != (shape.d_sae,):
        raise ValueError(f"the trained inputs in {directory} do not match the shape {shape.name}")
    return inputs


def dead_fractions(shape: SAEShape, fractions: list[float], data: str) -> list[float]:
    """
    Returns the dead fractions to measure for a shape.

    Random inputs take every fraction that the command gives. Trained inputs have one mask of dead
    latents, so they take the share of dead latents in that mask.
    """
    return [load(shape).dead_fraction] if data == TRAINED else list(fractions)


def sparse_decode_inputs(
    shape: SAEShape, index_dtype: torch.dtype, data: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns the indices, values and weights of a sparse_decode benchmark on random or trained data."""
    if data == TRAINED:
        return trained_decode_inputs(shape, index_dtype)
    return random_decode_inputs(shape, index_dtype)


@torch.no_grad()
def trained_decode_inputs(shape: SAEShape, index_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns the indices, values and weights that the decoder of the sparse step gets on trained inputs.

    The indices are the top k latents of each activation. The values are their pre-activations after
    the ReLU, divided by the decoder norms as the sparse step divides them, and the weights are W_dec.
    """
    inputs = load(shape)
    weights = {name: value.cuda() for name, value in inputs.weights.items()}
    norms = weights["W_dec"].norm(dim=-1)
    # sae_lens subtracts b_dec from the input before the encoder product.
    preactivations = ((inputs.activations.cuda() - weights["b_dec"]) @ weights["W_enc"] + weights["b_enc"]) * norms
    values, indices = preactivations.topk(shape.k, dim=-1, sorted=False)
    values = values.relu() / norms[indices]
    return indices.to(index_dtype).contiguous(), values.contiguous(), weights["W_dec"].contiguous()
