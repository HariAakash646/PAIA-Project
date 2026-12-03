"""
Compares a sparse training step with sae_lens's dense step. Training uses an implementation only
after it passes this comparison.
"""

from dataclasses import dataclass

import torch
from sae_lens import TopKTrainingSAE, TopKTrainingSAEConfig
from sae_lens.saes.sae import TrainStepInput

from fsae.sae.training import training_sae_class

# The gradients of a sparse step must match the dense reference to a relative error below 1e-4.
GRADIENT_TOLERANCE = 1e-4
# A token is a near-tie when the gap between its k-th and (k+1)-th largest pre-activation is below
# this share of its largest pre-activation magnitude. Float32 rounding differs between kernels, so
# the selection of such a token can differ while both are correct.
TIE_GAP = 1e-5


@dataclass(frozen=True)
class StepComparison:
    """
    The result of running one dense step and one sparse step from the same starting point.

    `losses` maps each loss name to its dense and sparse values. `errors` maps each parameter name to
    the largest difference between the two gradients, divided by the largest dense gradient entry.
    """

    implementation: str
    losses: dict[str, tuple[float, float]]
    errors: dict[str, float]
    # Whether the sparse step ran the fused encoder, and how many tokens it recomputed densely.
    fused: bool = False
    fallback: int = 0
    # The tokens left out of the comparison because their top-k or AuxK selection is a near-tie.
    ties: int = 0

    @property
    def worst(self) -> float:
        return max(self.errors.values())

    @property
    def passed(self) -> bool:
        return self.worst < GRADIENT_TOLERANCE

    def __str__(self) -> str:
        lines = [f"{self.implementation} against sae_lens TopKTrainingSAE"]
        for name, (dense, sparse) in self.losses.items():
            lines.append(f"  {name:<32} dense {dense:.6f}  {self.implementation} {sparse:.6f}")
        for name, error in self.errors.items():
            lines.append(f"  relative gradient error {name:<8} {error:.2e}")
        if self.ties:
            lines.append(f"  {self.ties} near-tie tokens left out")
        verdict = "PASS" if self.passed else "FAIL"
        lines.append(f"  {verdict}: worst {self.worst:.2e}, tolerance {GRADIENT_TOLERANCE:.0e}")
        return "\n".join(lines)


def near_ties(preactivations: torch.Tensor, k: int) -> torch.Tensor:
    """Returns which rows have a gap below TIE_GAP between their k-th and (k+1)-th largest entry."""
    if k >= preactivations.shape[-1]:
        return torch.zeros(preactivations.shape[0], dtype=torch.bool, device=preactivations.device)
    values = preactivations.topk(k + 1, dim=-1).values
    finite = values.masked_fill(~values.isfinite(), 0.0)
    scale = finite.abs().amax(dim=-1).clamp_min(1e-30)
    return (values[:, k - 1] - values[:, k]) < TIE_GAP * scale


@torch.no_grad()
def tied_tokens(sae, sae_in: torch.Tensor, dead: torch.Tensor) -> torch.Tensor:
    """
    Returns which tokens have a near-tie at the cut-off of the top-k selection or of the AuxK
    selection among the dead latents, from the dense pre-activations of `sae`.
    """
    inputs = sae.process_sae_in(sae_in)
    preactivations = inputs @ sae.W_enc + sae.b_enc
    if sae.cfg.rescale_acts_by_decoder_norm:
        preactivations = preactivations * sae.W_dec.norm(dim=-1)
    tied = near_ties(preactivations, sae.cfg.k)
    count = int(dead.sum())
    if count > 0:
        masked = preactivations.masked_fill(~dead, float("-inf"))
        tied |= near_ties(masked, min(sae.cfg.d_in // 2, count))
    return tied


def compare_with_sae_lens(
    implementation: str, config: TopKTrainingSAEConfig, tokens: int = 256, dead_fraction: float = 0.3
) -> StepComparison:
    """
    Runs one training step of sae_lens's TopKTrainingSAE and one of `implementation`.

    Both steps start from the same weights and see the same inputs. A random `dead_fraction` of the
    latents is marked dead, so the AuxK loss runs too. Tokens with a near-tie at a selection
    cut-off are left out, because float32 rounding can choose either latent there.
    """
    # TF32 rounds matrix products, which can change the top-k choice between the two steps.
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.manual_seed(0)
        dense = TopKTrainingSAE(config)
        sparse = training_sae_class(implementation)(config)
        sparse.load_state_dict(dense.state_dict())
        sae_in = torch.randn(tokens, config.d_in, device=config.device)
        dead_mask = torch.rand(config.d_sae, device=config.device) < dead_fraction
        tied = tied_tokens(dense, sae_in, dead_mask)
        step_input = TrainStepInput(
            sae_in=sae_in[~tied],
            coefficients={},
            dead_neuron_mask=dead_mask,
            n_training_steps=0,
            is_logging_step=False,
        )

        # A fused step selects densely in its first step and sets the threshold of the next. One
        # forward pass without a weight update sets it, so the compared step runs the fused encoder.
        if getattr(sparse, "fused", False):
            with torch.no_grad():
                sparse.training_forward_pass(step_input)

        losses: dict[str, list[float]] = {}
        for sae in (dense, sparse):
            output = sae.training_forward_pass(step_input)
            output.loss.backward()
            for name, value in output.losses.items():
                losses.setdefault(name, []).append(value.item())

        parameters = dict(sparse.named_parameters())
        errors = {}
        for name, parameter in dense.named_parameters():
            difference = (parameter.grad - parameters[name].grad).abs().max()
            scale = parameter.grad.abs().max().clamp_min(1e-30)
            errors[name] = (difference / scale).item()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous

    return StepComparison(
        implementation=implementation,
        losses={name: (values[0], values[1]) for name, values in losses.items()},
        errors=errors,
        fused=getattr(sparse, "fused", False),
        fallback=getattr(sparse, "fallback", 0),
        ties=int(tied.sum()),
    )
