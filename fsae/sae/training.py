"""
sae_lens's TopKTrainingSAE with the training step running on a kernel backend.

An implementation is the name of a way to run one training step. "dense" runs the step of sae_lens's
TopKTrainingSAE, "compiled" runs the same step under torch.compile, and "torchsparse" keeps the
top-k activations as a sparse tensor and decodes them with torch.sparse.mm. "sparsify" runs the step
of EleutherAI's sparsify library, which does not use sae_lens. A backend name, such as "torch" or
"triton", runs SparseTopKTrainingSAE on that backend. A backend with encode_tiles or
encode_candidates runs the fused encoder, and a backend with decode_backward and encode_backward
runs the fused decoder backward and the fused encoder backward. fsae/kernels/__init__.py defines
the variant names, such as "cuda-separate" and "cuda-tiled".
"""

import functools

import torch
from sae_lens import TopKTrainingSAE
from sae_lens.saes.sae import TrainStepInput, TrainStepOutput

from fsae.kernels import BACKEND_NAMES, VARIANT_NAMES, KernelBackend, load_backend
from fsae.sae.autograd import ORDERED_STRATEGIES, SparseDecode, SparseEncode
from fsae.sae.selection import select

DENSE = "dense"
COMPILED = "compiled"
TORCH_SPARSE = "torchsparse"
SPARSIFY = "sparsify"
SAE_LENS_IMPLEMENTATIONS: tuple[str, ...] = (DENSE, COMPILED, TORCH_SPARSE)
IMPLEMENTATIONS: tuple[str, ...] = (*SAE_LENS_IMPLEMENTATIONS, SPARSIFY, *BACKEND_NAMES, *VARIANT_NAMES)


class SparseTopKTrainingSAE(TopKTrainingSAE):
    """
    A TopKTrainingSAE whose training step runs on the sparse kernels.

    The weights, config and saved files are the same as TopKTrainingSAE's, so a trained SAE loads as
    a normal "topk" SAE. The encode and decode methods, which the evaluations use, stay on the
    inherited PyTorch code. Each subclass sets `backend`, as a class attribute or before it calls
    this method. Use `training_sae_class` to get one, or fsae.FusedTopKTrainingSAE.
    """

    backend: KernelBackend

    def __init__(self, config, use_error_term=False):
        if not hasattr(self, "backend"):
            raise TypeError(f"{type(self).__name__} must set `backend` before it calls this method")
        super().__init__(config, use_error_term)
        if self.cfg.dtype != "float32":
            raise ValueError(f"the {self.backend.name} kernels expect float32 weights")
        # The fused encoder keeps the pre-activations above this threshold. The first step has none
        # and selects densely. `fallback` is the number of tokens of the last step that the fused
        # encoder recomputed densely.
        self.threshold: float | None = None
        self.fallback = 0
        # The same for the AuxK candidates among the dead latents.
        self.auxiliary_threshold: float | None = None
        self.auxiliary_fallback = 0

    @property
    def fused(self) -> bool:
        """Returns whether the step runs the fused encoder."""
        return self.backend.encode_candidates is not None

    def encode_selected(self, inputs, encoder, indices, norms, values=None, order=None):
        """
        Returns the selected entries of inputs @ W_enc + b_enc, before the ReLU.

        If sae_lens rescales activations by the decoder norms, these entries are rescaled the same way.
        If the entries are already known, they are passed as `values`, rescaled, and only the backward
        pass runs the kernels. `order` is the result of latent_order for the indices, or None.
        """
        if values is not None and norms is not None:
            values = values / norms[indices]
        values = SparseEncode.apply(self.backend, inputs, encoder, self.b_enc, indices, values, order)
        return values if norms is None else values * norms[indices]

    def decode_selected(self, indices, values, norms, order=None):
        """Returns activations @ W_dec for activations that are zero outside `indices`. It omits b_dec."""
        if norms is not None:
            values = values / norms[indices]
        return SparseDecode.apply(self.backend, indices, values, self.W_dec, order)

    @torch.no_grad()
    def latent_order(self, indices):
        """
        Returns the order of the selections by latent, which the backward kernels of the encoder and
        the decoder share, or None if the backend does not use one.
        """
        if self.backend.sort_by_latent is None or self.backend.strategy not in ORDERED_STRATEGIES:
            return None
        return self.backend.sort_by_latent(indices, self.cfg.d_sae)

    def training_forward_pass(self, step_input: TrainStepInput) -> TrainStepOutput:
        if self.fused:
            return self.fused_forward_pass(step_input)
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
        pre-activations, so the dead latents receive a gradient.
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

    def fused_forward_pass(self, step_input: TrainStepInput) -> TrainStepOutput:
        """
        Runs the training step with the fused encoder.

        No tensor of tokens x d_sae is built. The trainer gets the activations as a sparse tensor,
        which it accepts for counting L0 and dead latents.
        """
        inputs = self.process_sae_in(step_input.sae_in).contiguous()
        encoder = self.W_enc.T.contiguous()
        norms = self.W_dec.norm(dim=-1) if self.cfg.rescale_acts_by_decoder_norm else None
        dead = step_input.dead_neuron_mask
        dead_count = 0 if dead is None else int(dead.sum())

        selection = select(
            self.backend,
            inputs,
            self.W_enc,
            self.b_enc,
            self.cfg.k,
            self.threshold,
            None if norms is None else norms.detach(),
            dead if dead_count > 0 else None,
            min(self.cfg.d_in // 2, dead_count),
            self.auxiliary_threshold,
        )
        self.threshold = selection.threshold
        self.fallback = selection.fallback
        if selection.auxiliary is not None:
            self.auxiliary_threshold = selection.auxiliary.threshold
            self.auxiliary_fallback = selection.auxiliary.fallback
        indices = selection.indices
        order = self.latent_order(indices)
        values = self.encode_selected(inputs, encoder, indices, norms, selection.values.detach(), order)
        values = values.relu()
        decoded = self.decode_selected(indices, values, norms, order) + self.b_dec
        reconstruction = self.run_time_activation_norm_fn_out(decoded)

        mse = self.mse_loss_fn(reconstruction, step_input.sae_in).sum(dim=-1).mean()
        auxiliary = self.fused_auxk_loss(
            step_input, inputs, reconstruction, encoder, norms, selection, dead_count
        )

        tokens = torch.arange(indices.shape[0], device=indices.device).repeat_interleave(self.cfg.k)
        features = torch.sparse_coo_tensor(
            torch.stack([tokens, indices.flatten()]),
            values.detach().flatten(),
            (indices.shape[0], self.cfg.d_sae),
        )
        return TrainStepOutput(
            sae_in=step_input.sae_in,
            sae_out=reconstruction,
            feature_acts=features,
            # The trainer does not read the pre-activations, and the fused step never builds them.
            hidden_pre=inputs.new_empty(0),
            loss=mse + auxiliary,
            losses={"mse_loss": mse, "auxiliary_reconstruction_loss": auxiliary},
            metrics={
                "fallback_tokens": selection.fallback,
                "auxiliary_fallback_tokens": self.auxiliary_fallback,
            },
        )

    def fused_auxk_loss(self, step_input, inputs, reconstruction, encoder, norms, selection, dead_count):
        """
        Computes the AuxK loss of `auxk_loss` without the tokens x d_sae pre-activations.

        `selection.auxiliary` holds the largest pre-activations among the `dead_count` dead latents,
        which `select` found in the fused encoder or with a product over the dead latents' columns.
        """
        if dead_count == 0:
            return reconstruction.new_tensor(0.0)
        scale = min(dead_count / (self.cfg.d_in // 2), 1.0)
        indices, top = selection.auxiliary.indices, selection.auxiliary.values
        order = self.latent_order(indices)
        values = self.encode_selected(inputs, encoder, indices, norms, top, order)
        estimate = self.decode_selected(indices, values, norms, order)
        residual = (step_input.sae_in - reconstruction).detach()
        error = (estimate - residual).pow(2).sum(dim=-1).mean()
        return self.cfg.aux_loss_coefficient * scale * error


@functools.cache
def training_sae_class(implementation: str) -> type[TopKTrainingSAE]:
    """
    Returns the training SAE class for an implementation.

    The three sae_lens implementations share TopKTrainingSAE. They differ in the config and in how the
    step is run, which `fsae.evaluation.step.build_step` sets up.
    """
    if implementation in SAE_LENS_IMPLEMENTATIONS:
        return TopKTrainingSAE
    backend = load_backend(implementation)
    name = "".join(part.capitalize() for part in implementation.split("-")) + "TopKTrainingSAE"
    return type(name, (SparseTopKTrainingSAE,), {"backend": backend, "__doc__": f"Runs on {backend.name}."})
