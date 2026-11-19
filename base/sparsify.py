"""
The training step of EleutherAI's sparsify library, as the "sparsify" implementation.

sparsify trains top-k SAEs with two custom autograd functions. FusedEncoder computes the dense
encoder product, the ReLU and torch.topk, and its backward pass works on the k selected latents
with embedding_bag and index_add_. The decoder is a Triton embedding bag whose backward pass groups
the selections by latent before it adds them, so it needs no atomic additions on the weights.

vendor/sparsify/ is the sparsify/ package from github.com/EleutherAI/sparsify at commit
42c064525b1cdd2b97f4a4807e247e89025d552c (version 1.3.3), unchanged.

The step here is the one sparsify's trainer runs for the "fvu" loss, which is the fraction of
variance unexplained plus the AuxK loss, followed by the gradient clipping and the Adam update of
the other implementations. The trainer's decoder normalization and gradient projection are left
out, because the other implementations do not run them either.
"""

from collections.abc import Callable

import torch

from base.vendor.sparsify import SparseCoder, SparseCoderConfig
from fsae.configs import SAEShape
from fsae.evaluation.step import CLIPPING
from fsae.evaluation.trained import TrainedInputs

# sae_lens weights the AuxK loss by 1, so sparsify's auxk_alpha is set to the same value.
AUXK_ALPHA = 1.0


def build_step(
    shape: SAEShape,
    dead_fraction: float,
    learning_rate: float,
    max_gradient_norm: float,
    trained: TrainedInputs | None = None,
) -> Callable[[], None]:
    """
    Creates a sparsify SAE, an optimizer and a batch of inputs, and returns one training step.

    Without `trained`, the SAE has sparsify's initial weights, the inputs are random and a share of
    `dead_fraction` of the latents is dead. With it, the SAE starts from the trained sae_lens weights
    and runs on the trained inputs.
    """
    torch.manual_seed(0)
    config = SparseCoderConfig(num_latents=shape.d_sae, k=shape.k)
    sae = SparseCoder(shape.d_in, config, device="cuda", dtype=torch.float32)
    if trained is None:
        inputs = torch.randn(shape.batch, shape.d_in, device="cuda")
        dead = torch.rand(shape.d_sae, device="cuda") < dead_fraction
    else:
        load_trained_weights(sae, trained)
        inputs = trained.activations.cuda()
        dead = trained.dead.cuda()
    optimizer = torch.optim.Adam(sae.parameters(), lr=learning_rate)

    # SparseCoder.forward runs under a bfloat16 autocast wherever PyTorch reports bfloat16 support,
    # which includes GPUs that only emulate it. __wrapped__ is the forward pass without the
    # autocast, so the step runs in float32 like every other implementation.
    forward = SparseCoder.forward.__wrapped__

    def step() -> None:
        output = forward(sae, inputs, dead_mask=dead)
        loss = output.fvu + AUXK_ALPHA * output.auxk_loss
        loss.backward()
        with torch.profiler.record_function(CLIPPING):
            torch.nn.utils.clip_grad_norm_(sae.parameters(), max_gradient_norm)
        optimizer.step()
        optimizer.zero_grad()

    return step


@torch.no_grad()
def load_trained_weights(sae: SparseCoder, trained: TrainedInputs) -> None:
    """
    Copies trained sae_lens weights into a sparsify SAE.

    sparsify stores the encoder as a linear layer with one row per latent, so it gets the transpose of
    W_enc. sae_lens multiplies the pre-activations by the decoder norms before the top-k, and sparsify
    does not, so the norms are folded into the encoder and divided out of the decoder. Both SAEs then
    select the same latents and compute the same reconstruction.
    """
    weights = {name: value.cuda() for name, value in trained.weights.items()}
    norms = weights["W_dec"].norm(dim=-1)
    sae.encoder.weight.copy_((weights["W_enc"] * norms).T)
    sae.encoder.bias.copy_(weights["b_enc"] * norms)
    sae.W_dec.copy_(weights["W_dec"] / norms.unsqueeze(-1))
    sae.b_dec.copy_(weights["b_dec"])
