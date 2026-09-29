# Backend-independent half of the sparse TopK SAE: the autograd wiring and sae_lens's training step.
# A backend supplies three kernels (see KernelBackend); triton_baseline/ and cuda_implementation/ each
# provide one, and TORCH below is the plain-PyTorch reference they are tested against.

from dataclasses import dataclass
from typing import Callable, ClassVar

import torch
from sae_lens import TopKTrainingSAE
from sae_lens.saes.sae import TrainStepInput, TrainStepOutput


@dataclass(frozen=True)
class KernelBackend:
    """The three sparse kernels. Inputs are contiguous float32 (idx: int64); outputs are new float32 tensors.
    B tokens, K selected latents per token, D = d_in, W is (n_rows, D) with one row per latent."""
    name: str
    sparse_decode: Callable   # (idx (B, K), vals (B, K), W)      -> (B, D):      out[b] = sum_j vals[b, j] * W[idx[b, j]]
    sparse_dot: Callable      # (x (B, D), W, idx (B, K))         -> (B, K):      out[b, j] = x[b] . W[idx[b, j]]
    scatter_add: Callable     # (idx (B, K), vals (B, K), x (B, D), n_rows) -> (n_rows, D): out[idx[b, j]] += vals[b, j] * x[b]


# Plain-PyTorch reference. It materialises W[idx] as a (B, K, D) tensor, so it is for tests, not training.
TORCH = KernelBackend(
    name="torch",
    sparse_decode=lambda idx, vals, W: torch.bmm(vals.unsqueeze(1), W[idx]).squeeze(1),
    sparse_dot=lambda x, W, idx: torch.bmm(W[idx], x.unsqueeze(-1)).squeeze(-1),
    scatter_add=lambda idx, vals, x, n_rows: torch.zeros(n_rows, x.shape[1], device=x.device).index_add_(
        0, idx.flatten(), (vals.unsqueeze(-1) * x.unsqueeze(1)).flatten(0, 1)),
)


class SparseDecode(torch.autograd.Function):
    """out[b] = sum_j vals[b, j] * W[idx[b, j]]"""

    @staticmethod
    def forward(ctx, backend, idx, vals, W):
        ctx.backend = backend
        ctx.save_for_backward(idx, vals, W)
        return backend.sparse_decode(idx, vals.contiguous(), W)

    @staticmethod
    def backward(ctx, grad_out):
        idx, vals, W = ctx.saved_tensors
        grad_out = grad_out.contiguous()
        grad_vals = ctx.backend.sparse_dot(grad_out, W, idx) if ctx.needs_input_grad[2] else None
        grad_W = ctx.backend.scatter_add(idx, vals, grad_out, W.shape[0]) if ctx.needs_input_grad[3] else None
        return None, None, grad_vals, grad_W


class SparseEncode(torch.autograd.Function):
    """vals[b, j] = x[b] . W[idx[b, j]] + bias[idx[b, j]]: only the selected pre-activations."""

    @staticmethod
    def forward(ctx, backend, x, W, bias, idx):
        x = x.contiguous()
        ctx.backend = backend
        ctx.save_for_backward(x, W, idx)
        return backend.sparse_dot(x, W, idx) + bias[idx]

    @staticmethod
    def backward(ctx, grad_vals):
        x, W, idx = ctx.saved_tensors
        grad_vals = grad_vals.contiguous()
        grad_x = ctx.backend.sparse_decode(idx, grad_vals, W) if ctx.needs_input_grad[1] else None
        grad_W = ctx.backend.scatter_add(idx, grad_vals, x, W.shape[0]) if ctx.needs_input_grad[2] else None
        grad_bias = None
        if ctx.needs_input_grad[3]:
            grad_bias = torch.zeros(W.shape[0], device=x.device).index_add_(0, idx.flatten(), grad_vals.flatten())
        return None, grad_x, grad_W, grad_bias, None


class SparseTopKTrainingSAE(TopKTrainingSAE):
    """sae_lens's TopKTrainingSAE with the training step routed through a KernelBackend.
    Subclasses set `backend`. Weights, config and saved files are the same as TopKTrainingSAE's, so the
    result loads as a normal "topk" SAE. encode/decode (used by the evals) stay on the inherited PyTorch code."""

    backend: ClassVar[KernelBackend]

    def __init__(self, cfg, use_error_term=False):
        if not hasattr(type(self), "backend"):
            raise TypeError(f"{type(self).__name__} must set a `backend` class attribute")
        super().__init__(cfg, use_error_term)
        if self.cfg.dtype != "float32":
            raise ValueError(f"the {self.backend.name} kernels expect float32 weights")

    def _encode_sparse(self, sae_in, W_rows, idx, norm):
        # the selected columns of `sae_in @ W_enc + b_enc`, rescaled like sae_lens (before any ReLU)
        vals = SparseEncode.apply(self.backend, sae_in, W_rows, self.b_enc, idx)
        return vals if norm is None else vals * norm[idx]

    def _decode_sparse(self, idx, vals, norm):
        # `acts @ W_dec` for acts that are nonzero only at idx (no b_dec)
        if norm is not None:
            vals = vals / norm[idx]
        return SparseDecode.apply(self.backend, idx, vals, self.W_dec)

    def training_forward_pass(self, step_input: TrainStepInput) -> TrainStepOutput:
        sae_in = self.process_sae_in(step_input.sae_in)
        W_rows = self.W_enc.T.contiguous()   # kernels read latent rows; sae_lens stores W_enc as (d_in, d_sae)
        norm = self.W_dec.norm(dim=-1) if self.cfg.rescale_acts_by_decoder_norm else None

        with torch.no_grad():                # dense pre-activations only pick the top-k; gradients go through the kernels
            hidden_pre = sae_in @ self.W_enc + self.b_enc
            if norm is not None:
                hidden_pre = hidden_pre * norm
        idx = hidden_pre.topk(self.cfg.k, dim=-1, sorted=False).indices
        vals = self._encode_sparse(sae_in, W_rows, idx, norm).relu()
        sae_out = self.run_time_activation_norm_fn_out(self._decode_sparse(idx, vals, norm) + self.b_dec)
        mse_loss = self.mse_loss_fn(sae_out, step_input.sae_in).sum(dim=-1).mean()

        # AuxK loss, as in TopKTrainingSAE.calculate_topk_aux_loss
        dead = step_input.dead_neuron_mask
        if dead is None or (n_dead := int(dead.sum())) == 0:
            aux_loss = sae_out.new_tensor(0.0)
        else:
            k_aux = self.cfg.d_in // 2
            scale = min(n_dead / k_aux, 1.0)
            k_aux = min(k_aux, n_dead)
            aux_idx = hidden_pre.masked_fill(~dead, float("-inf")).topk(k_aux, dim=-1, sorted=False).indices
            recons = self._decode_sparse(aux_idx, self._encode_sparse(sae_in, W_rows, aux_idx, norm), norm)
            residual = (step_input.sae_in - sae_out).detach()
            aux_loss = self.cfg.aux_loss_coefficient * scale * (recons - residual).pow(2).sum(dim=-1).mean()

        feature_acts = torch.zeros_like(hidden_pre).scatter_(-1, idx, vals.detach())   # trainer uses it for L0 / dead latents
        return TrainStepOutput(
            sae_in=step_input.sae_in,
            sae_out=sae_out,
            feature_acts=feature_acts,
            hidden_pre=hidden_pre,
            loss=mse_loss + aux_loss,
            losses={"mse_loss": mse_loss, "auxiliary_reconstruction_loss": aux_loss},
        )


class TorchTopKTrainingSAE(SparseTopKTrainingSAE):
    """The shared training step on the plain-PyTorch reference kernels (tests only: needs B*K*D memory)."""
    backend = TORCH


def check_against_sae_lens(sae_class, sae_cfg, n_tokens=256):
    """Compares losses and gradients of `sae_class` with sae_lens's own TopKTrainingSAE, starting from the
    same weights. Returns the largest gradient difference; run this before training with a new backend."""
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False   # exact fp32 so both versions pick the same top-k
    torch.manual_seed(0)
    ref = TopKTrainingSAE(sae_cfg)
    new = sae_class(sae_cfg)
    new.load_state_dict(ref.state_dict())
    x = torch.randn(n_tokens, sae_cfg.d_in, device=sae_cfg.device)
    dead = torch.rand(sae_cfg.d_sae, device=sae_cfg.device) < 0.3   # marks 30% of latents dead to exercise AuxK
    for sae in (ref, new):
        out = sae.training_forward_pass(TrainStepInput(sae_in=x, coefficients={}, dead_neuron_mask=dead,
                                                       n_training_steps=0, is_logging_step=False))
        out.loss.backward()
        mse, aux = out.losses["mse_loss"].item(), out.losses["auxiliary_reconstruction_loss"].item()
        print(f"{type(sae).__name__:>22}: mse={mse:.6f} aux={aux:.6f}")
    new_params = dict(new.named_parameters())
    worst = 0.0
    for name, p in ref.named_parameters():
        diff = (p.grad - new_params[name].grad).abs().max().item()
        worst = max(worst, diff)
        print(f"max grad difference {name}: {diff:.2e}")
    torch.backends.cuda.matmul.allow_tf32 = tf32
    del ref, new
    torch.cuda.empty_cache()
    return worst
