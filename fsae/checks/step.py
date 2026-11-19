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
        verdict = "PASS" if self.passed else "FAIL"
        lines.append(f"  {verdict}: worst {self.worst:.2e}, tolerance {GRADIENT_TOLERANCE:.0e}")
        return "\n".join(lines)


def compare_with_sae_lens(
    implementation: str, config: TopKTrainingSAEConfig, tokens: int = 256, dead_fraction: float = 0.3
) -> StepComparison:
    """
    Runs one training step of sae_lens's TopKTrainingSAE and one of `implementation`.

    Both steps start from the same weights and see the same inputs. A random `dead_fraction` of the
    latents is marked dead, so the AuxK loss runs too.
    """
    # TF32 rounds matrix products, which can change the top-k choice between the two steps.
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.manual_seed(0)
        dense = TopKTrainingSAE(config)
        sparse = training_sae_class(implementation)(config)
        sparse.load_state_dict(dense.state_dict())
        step_input = TrainStepInput(
            sae_in=torch.randn(tokens, config.d_in, device=config.device),
            coefficients={},
            dead_neuron_mask=torch.rand(config.d_sae, device=config.device) < dead_fraction,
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
    )
