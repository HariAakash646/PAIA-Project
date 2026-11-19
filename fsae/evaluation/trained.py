"""
Loads benchmark inputs from a trained SAE and its last training batch, so the benchmarks run on the
latents that the trained SAE selects.

Random inputs select latents almost uniformly, but a trained SAE fires a few latents far more often
than the rest. This changes how often a kernel rereads the same weight row and how many selections add
into the same gradient row. At the end of every training run, `save_benchmark_inputs` saves the
dead-latent mask and the activations of the last step next to the SAE. With `--data trained`, a
benchmark loads the dense run of the base model whose SAE has the benchmark's shape, so only the
shapes of the `models` set have trained inputs. If the dense run does not exist, it loads the cuda
run, which trains the same SAE within the rounding of the gradient check.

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

from fsae.checks.reference import sparse_decode_inputs as random_decode_inputs
from fsae.configs import SAEShape
from fsae.paths import SCRATCH_DIR

RANDOM = "random"
TRAINED = "trained"
# The kernel benchmarks can also draw random indices from a Zipf distribution, in which a few latents
# are selected far more often than the rest.
ZIPF = "zipf"

# sae_lens's names for the weights file of a saved SAE and for the four tensors in it.
WEIGHTS_FILENAME = "sae_weights.safetensors"
WEIGHT_NAMES = ("W_enc", "b_enc", "W_dec", "b_dec")
# The file that save_benchmark_inputs writes. It holds the activations of the last batch and one byte
# per latent for the dead-latent mask.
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
    from fsae.train import BASE_MODELS

    for model, base_model in BASE_MODELS.items():
        if base_model.shape.name == shape.name:
            return model
    raise ValueError(
        f"no base model has an SAE of shape {shape.name}, so it has no trained inputs. "
        "With --data trained, use --shapes models."
    )


@functools.cache
def load(shape: SAEShape) -> TrainedInputs:
    """Loads the trained inputs of the dense or cuda training run of the base model with this shape."""
    from fsae.train import TrainingSettings

    for implementation in ("dense", "cuda"):
        settings = TrainingSettings(model=model_for(shape), implementation=implementation)
        directory = settings.output_dir / settings.run_name
        if all((directory / name).exists() for name in (WEIGHTS_FILENAME, BENCHMARK_FILENAME)):
            break
    else:
        raise FileNotFoundError(
            f"neither the dense nor the cuda run of {settings.model} is in {SCRATCH_DIR / 'train'}. "
            f"Train an SAE of {settings.model} first, with FUSED_SAE_SCRATCH set to the same directory."
        )
    weights = load_file(str(directory / WEIGHTS_FILENAME))
    tensors = load_file(str(directory / BENCHMARK_FILENAME))
    inputs = TrainedInputs(
        {name: weights[name] for name in WEIGHT_NAMES}, tensors["dead"], tensors["activations"]
    )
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
    """Returns the indices, values and weights of a sparse_decode benchmark on the given data."""
    if data == TRAINED:
        return trained_decode_inputs(shape, index_dtype)
    return random_decode_inputs(shape, index_dtype, zipf=data == ZIPF)


@torch.no_grad()
def trained_decode_inputs(
    shape: SAEShape, index_dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns the indices, values and weights that the decoder of the sparse step gets on trained inputs.

    The indices are the top k latents of each activation. The values are their pre-activations after
    the ReLU, divided by the decoder norms as the sparse step divides them, and the weights are W_dec.
    """
    inputs = load(shape)
    weights = {name: value.cuda() for name, value in inputs.weights.items()}
    norms = weights["W_dec"].norm(dim=-1)
    # sae_lens subtracts b_dec from the input before the encoder product.
    preactivations = (
        (inputs.activations.cuda() - weights["b_dec"]) @ weights["W_enc"] + weights["b_enc"]
    ) * norms
    values, indices = preactivations.topk(shape.k, dim=-1, sorted=False)
    values = values.relu() / norms[indices]
    return indices.to(index_dtype).contiguous(), values.contiguous(), weights["W_dec"].contiguous()
