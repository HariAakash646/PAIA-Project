# Triton kernels for sae_lens's TopK SAE, plugged into ../SAELens/saelens.py.
# Triton replaces the sparse math of the training step; model loading, data, optimizer and evals stay in sae_lens.
# Run:  python triton_baseline/triton_sae.py      (Linux or WSL2)

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import triton
import triton.language as tl
from sae_lens import TopKTrainingSAE, TrainingSAEConfig
from sae_lens.saes.sae import TrainStepInput, TrainStepOutput

BLOCK_K = 16    # TWEAK: latents handled per inner-loop step
BLOCK_D = 128   # TWEAK: columns of d_in handled per program


@triton.jit
def _sparse_decode_kernel(idx_ptr, val_ptr, w_ptr, out_ptr, K, D,
                          BLOCK_K: tl.constexpr, BLOCK_D: tl.constexpr):
    # out[b, d] = sum_j val[b, j] * W[idx[b, j], d]
    b = tl.program_id(0)
    d = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    d_ok = d < D
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        j = k0 + tl.arange(0, BLOCK_K)
        j_ok = j < K
        rows = tl.load(idx_ptr + b * K + j, mask=j_ok, other=0).to(tl.int64)
        v = tl.load(val_ptr + b * K + j, mask=j_ok, other=0.0)
        w = tl.load(w_ptr + rows[:, None] * D + d[None, :], mask=j_ok[:, None] & d_ok[None, :], other=0.0)
        acc += tl.sum(w * v[:, None], axis=0)
    tl.store(out_ptr + b * D + d, acc, mask=d_ok)


@triton.jit
def _sparse_dot_kernel(x_ptr, w_ptr, idx_ptr, out_ptr, K, D,
                       BLOCK_K: tl.constexpr, BLOCK_D: tl.constexpr):
    # out[b, j] = sum_d x[b, d] * W[idx[b, j], d]
    b = tl.program_id(0)
    j = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
    j_ok = j < K
    rows = tl.load(idx_ptr + b * K + j, mask=j_ok, other=0).to(tl.int64)
    acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
    for d0 in range(0, D, BLOCK_D):
        d = d0 + tl.arange(0, BLOCK_D)
        d_ok = d < D
        x = tl.load(x_ptr + b * D + d, mask=d_ok, other=0.0)
        w = tl.load(w_ptr + rows[:, None] * D + d[None, :], mask=j_ok[:, None] & d_ok[None, :], other=0.0)
        acc += tl.sum(w * x[None, :], axis=1)
    tl.store(out_ptr + b * K + j, acc, mask=j_ok)


@triton.jit
def _scatter_add_kernel(idx_ptr, val_ptr, x_ptr, out_ptr, K, D,
                        BLOCK_K: tl.constexpr, BLOCK_D: tl.constexpr):
    # out[idx[b, j], d] += val[b, j] * x[b, d]
    b = tl.program_id(0)
    d = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    d_ok = d < D
    x = tl.load(x_ptr + b * D + d, mask=d_ok, other=0.0)
    for k0 in range(0, K, BLOCK_K):
        j = k0 + tl.arange(0, BLOCK_K)
        j_ok = j < K
        rows = tl.load(idx_ptr + b * K + j, mask=j_ok, other=0).to(tl.int64)
        v = tl.load(val_ptr + b * K + j, mask=j_ok, other=0.0)
        tl.atomic_add(out_ptr + rows[:, None] * D + d[None, :], v[:, None] * x[None, :],
                      mask=j_ok[:, None] & d_ok[None, :])


def sparse_decode(idx, vals, W):
    B, K = idx.shape
    D = W.shape[1]
    out = torch.empty(B, D, device=W.device, dtype=torch.float32)
    grid = (B, triton.cdiv(D, BLOCK_D))
    _sparse_decode_kernel[grid](idx.contiguous(), vals.contiguous(), W.contiguous(), out, K, D,
                                BLOCK_K=BLOCK_K, BLOCK_D=BLOCK_D)
    return out


def sparse_dot(x, W, idx):
    B, K = idx.shape
    D = W.shape[1]
    out = torch.empty(B, K, device=W.device, dtype=torch.float32)
    grid = (B, triton.cdiv(K, BLOCK_K))
    _sparse_dot_kernel[grid](x.contiguous(), W.contiguous(), idx.contiguous(), out, K, D,
                             BLOCK_K=BLOCK_K, BLOCK_D=BLOCK_D)
    return out


def scatter_add(idx, vals, x, n_rows):
    B, K = idx.shape
    D = x.shape[1]
    out = torch.zeros(n_rows, D, device=x.device, dtype=torch.float32)
    grid = (B, triton.cdiv(D, BLOCK_D))
    _scatter_add_kernel[grid](idx.contiguous(), vals.contiguous(), x.contiguous(), out, K, D,
                              BLOCK_K=BLOCK_K, BLOCK_D=BLOCK_D)
    return out


class SparseDecode(torch.autograd.Function):
    """out[b] = sum_j vals[b, j] * W[idx[b, j]]"""

    @staticmethod
    def forward(ctx, idx, vals, W):
        ctx.save_for_backward(idx, vals, W)
        return sparse_decode(idx, vals, W)

    @staticmethod
    def backward(ctx, grad_out):
        idx, vals, W = ctx.saved_tensors
        grad_out = grad_out.contiguous()
        grad_vals = sparse_dot(grad_out, W, idx)
        grad_W = scatter_add(idx, vals, grad_out, W.shape[0])
        return None, grad_vals, grad_W


class SparseEncode(torch.autograd.Function):
    """vals[b, j] = x[b] . W[idx[b, j]] + bias[idx[b, j]]: only the selected pre-activations."""

    @staticmethod
    def forward(ctx, x, W, bias, idx):
        ctx.save_for_backward(x, W, idx)
        return sparse_dot(x, W, idx) + bias[idx]

    @staticmethod
    def backward(ctx, grad_vals):
        x, W, idx = ctx.saved_tensors
        grad_vals = grad_vals.contiguous()
        grad_x = sparse_decode(idx, grad_vals, W)
        grad_W = scatter_add(idx, grad_vals, x, W.shape[0])
        grad_bias = torch.zeros(W.shape[0], device=x.device).index_add_(0, idx.flatten(), grad_vals.flatten())
        return grad_x, grad_W, grad_bias, None


class TritonTopKTrainingSAE(TopKTrainingSAE):
    """sae_lens's TopKTrainingSAE with the training step routed through the Triton kernels.
    Weights, config and saved files are the same as TopKTrainingSAE's, so the result loads as a
    normal "topk" SAE. encode/decode (used by the evals) stay on the inherited PyTorch code."""

    def __init__(self, cfg, use_error_term=False):
        super().__init__(cfg, use_error_term)
        if self.cfg.dtype != "float32":
            raise ValueError("the Triton kernels expect float32 weights")

    def _encode_sparse(self, sae_in, W_rows, idx, norm):
        # the selected columns of `sae_in @ W_enc + b_enc`, rescaled like sae_lens (before any ReLU)
        vals = SparseEncode.apply(sae_in, W_rows, self.b_enc, idx)
        return vals if norm is None else vals * norm[idx]

    def _decode_sparse(self, idx, vals, norm):
        # `acts @ W_dec` for acts that are nonzero only at idx (no b_dec)
        if norm is not None:
            vals = vals / norm[idx]
        return SparseDecode.apply(idx, vals, self.W_dec)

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


def check_against_pytorch(sae_cfg, n_tokens=256):
    """Compares losses and gradients with sae_lens's own TopKTrainingSAE, starting from the same weights.
    Run this before training with the Triton SAE."""
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False   # exact fp32 so both versions pick the same top-k
    torch.manual_seed(0)
    ref = TopKTrainingSAE(sae_cfg)
    tri = TritonTopKTrainingSAE(sae_cfg)
    tri.load_state_dict(ref.state_dict())
    x = torch.randn(n_tokens, sae_cfg.d_in, device=sae_cfg.device)
    dead = torch.rand(sae_cfg.d_sae, device=sae_cfg.device) < 0.3   # marks 30% of latents dead to exercise AuxK
    for sae in (ref, tri):
        out = sae.training_forward_pass(TrainStepInput(sae_in=x, coefficients={}, dead_neuron_mask=dead,
                                                       n_training_steps=0, is_logging_step=False))
        out.loss.backward()
        mse, aux = out.losses["mse_loss"].item(), out.losses["auxiliary_reconstruction_loss"].item()
        print(f"{type(sae).__name__:>22}: mse={mse:.6f} aux={aux:.6f}")
    for name, p in ref.named_parameters():
        diff = (p.grad - dict(tri.named_parameters())[name].grad).abs().max().item()
        print(f"max grad difference {name}: {diff:.2e}")
    torch.backends.cuda.matmul.allow_tf32 = tf32
    del ref, tri
    torch.cuda.empty_cache()


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "SAELens"))
    import saelens as base

    sae_cfg = TrainingSAEConfig.from_dict(base.cfg.get_training_sae_cfg_dict())   # same config the runner would build
    check_against_pytorch(sae_cfg)                 # differences should be tiny, around 1e-5

    base.set_out_dir(base.cfg, os.path.join(base.SCRATCH, "triton_baseline"))   # keep the PyTorch baseline's output separate
    base.cfg.logger.run_name = f"{base.cfg.logger.run_name}-triton"
    base.train(sae=TritonTopKTrainingSAE(sae_cfg))
    base.exit_without_teardown()
