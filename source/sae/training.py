"""
sae_lens's TopKTrainingSAE with the training step running on a kernel backend.

An implementation is the name of a way to run one training step. Three of them run sae_lens's own
TopKTrainingSAE. "dense" is the plain step, which is baseline B0 in the proposal. "compiled" is the
same step under torch.compile, which is baseline B1. "torchsparse" keeps the top-k activations as a
sparse tensor and decodes them with torch.sparse.mm, which is baseline B7. "sparsify" is the step of
EleutherAI's sparsify library, which is baseline B3 and does not use sae_lens. Any backend name,
such as "torch" or "triton", is SparseTopKTrainingSAE running on that backend.
"""

import functools

import torch
from sae_lens import TopKTrainingSAE
from sae_lens.saes.sae import TrainStepInput, TrainStepOutput

from source.backends import BACKEND_NAMES, KernelBackend, load_backend
from source.sae.autograd import SparseDecode, SparseEncode

DENSE = "dense"
COMPILED = "compiled"
TORCH_SPARSE = "torchsparse"
SPARSIFY = "sparsify"
SAE_LENS_IMPLEMENTATIONS: tuple[str, ...] = (DENSE, COMPILED, TORCH_SPARSE)
IMPLEMENTATIONS: tuple[str, ...] = (*SAE_LENS_IMPLEMENTATIONS, SPARSIFY, *BACKEND_NAMES)


class SparseTopKTrainingSAE(TopKTrainingSAE):
    """
    A TopKTrainingSAE whose training step runs on the sparse kernels.

    The weights, config and saved files are the same as TopKTrainingSAE's, so a trained SAE loads as
    a normal "topk" SAE. The encode and decode methods, which the evaluations use, stay on the
    inherited PyTorch code. Each subclass sets `backend`. Use `training_sae_class` to get one.
    """

    backend: KernelBackend

    def __init__(self, config, use_error_term=False):
        if not hasattr(type(self), "backend"):
            raise TypeError(f"{type(self).__name__} must set a `backend` class attribute")
        super().__init__(config, use_error_term)
        if self.cfg.dtype != "float32":
            raise ValueError(f"the {self.backend.name} kernels expect float32 weights")

    def encode_selected(self, inputs, encoder, indices, norms):
        """
        Returns the selected entries of inputs @ W_enc + b_enc, before the ReLU.

        If sae_lens rescales activations by the decoder norms, these entries are rescaled the same way.
        """
        values = SparseEncode.apply(self.backend, inputs, encoder, self.b_enc, indices)
        return values if norms is None else values * norms[indices]

    def decode_selected(self, indices, values, norms):
        """Returns activations @ W_dec for activations that are zero outside `indices`. It omits b_dec."""
        if norms is not None:
            values = values / norms[indices]
        return SparseDecode.apply(self.backend, indices, values, self.W_dec)

    def training_forward_pass(self, step_input: TrainStepInput) -> TrainStepOutput:
        inputs = self.process_sae_in(step_input.sae_in)
        # sae_lens stores W_enc as (d_in, d_sae). The kernels read one row per latent, so they get its
        # transpose.
        encoder = self.W_enc.T.contiguous()
        norms = self.W_dec.norm(dim=-1) if self.cfg.rescale_acts_by_decoder_norm else None

        # The dense pre-activations only choose the top-k latents. Gradients flow through the kernels.
        with torch.no_grad():
            preactivations = inputs @ self.W_enc + self.b_enc
            if norms is not None:
                preactivations = preactivations * norms
        indices = preactivations.topk(self.cfg.k, dim=-1, sorted=False).indices
        values = self.encode_selected(inputs, encoder, indices, norms).relu()
        decoded = self.decode_selected(indices, values, norms) + self.b_dec
        reconstruction = self.run_time_activation_norm_fn_out(decoded)

        mse = self.mse_loss_fn(reconstruction, step_input.sae_in).sum(dim=-1).mean()
        auxiliary = self.auxk_loss(step_input, inputs, reconstruction, encoder, preactivations, norms)

        # The trainer reads the dense activations to count L0 and to find dead latents.
        features = torch.zeros_like(preactivations).scatter_(-1, indices, values.detach())
        return TrainStepOutput(
            sae_in=step_input.sae_in,
            sae_out=reconstruction,
            feature_acts=features,
            hidden_pre=preactivations,
            loss=mse + auxiliary,
            losses={"mse_loss": mse, "auxiliary_reconstruction_loss": auxiliary},
        )

    def auxk_loss(self, step_input, inputs, reconstruction, encoder, preactivations, norms):
        """
        Computes the AuxK loss the same way as TopKTrainingSAE.calculate_topk_aux_loss.

        The loss reconstructs the residual error from the dead latents with the largest
        pre-activations. It pushes dead latents to become useful again.
        """
        dead = step_input.dead_neuron_mask
        if dead is None or (count := int(dead.sum())) == 0:
            return reconstruction.new_tensor(0.0)
        limit = self.cfg.d_in // 2
        scale = min(count / limit, 1.0)
        selected = min(limit, count)
        masked = preactivations.masked_fill(~dead, float("-inf"))
        indices = masked.topk(selected, dim=-1, sorted=False).indices
        values = self.encode_selected(inputs, encoder, indices, norms)
        estimate = self.decode_selected(indices, values, norms)
        residual = (step_input.sae_in - reconstruction).detach()
        error = (estimate - residual).pow(2).sum(dim=-1).mean()
        return self.cfg.aux_loss_coefficient * scale * error


@functools.cache
def training_sae_class(implementation: str) -> type[TopKTrainingSAE]:
    """
    Returns the training SAE class for an implementation.

    The three sae_lens implementations share TopKTrainingSAE. They differ in the config and in how the
    step is run, which `source.evaluation.step.build_step` sets up.
    """
    if implementation in SAE_LENS_IMPLEMENTATIONS:
        return TopKTrainingSAE
    backend = load_backend(implementation)
    name = f"{backend.name.capitalize()}TopKTrainingSAE"
    return type(name, (SparseTopKTrainingSAE,), {"backend": backend, "__doc__": f"Runs on {backend.name}."})
