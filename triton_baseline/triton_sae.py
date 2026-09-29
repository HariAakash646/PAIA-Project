# Triton kernels for sae_lens's TopK SAE, plugged into ../SAELens/saelens.py.
# This file only holds the three kernels; the autograd wiring and training step are in ../kernels_common/sae.py.
# Run:  python triton_baseline/triton_sae.py      (Linux or WSL2)

import os
import sys
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import triton
import triton.language as tl
from sae_lens import TrainingSAEConfig

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kernels_common.sae import KernelBackend, SparseTopKTrainingSAE, check_against_sae_lens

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


TRITON = KernelBackend("triton", sparse_decode, sparse_dot, scatter_add)


class TritonTopKTrainingSAE(SparseTopKTrainingSAE):
    """The shared sparse training step (kernels_common/sae.py) on the Triton kernels."""
    backend = TRITON


if __name__ == "__main__":
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "SAELens"))
    import saelens as base

    sae_cfg = TrainingSAEConfig.from_dict(base.cfg.get_training_sae_cfg_dict())   # same config the runner would build
    check_against_sae_lens(TritonTopKTrainingSAE, sae_cfg)   # differences should be tiny, around 1e-5

    base.set_out_dir(base.cfg, os.path.join(base.SCRATCH, "triton_baseline"))   # keep the PyTorch baseline's output separate
    base.cfg.logger.run_name = f"{base.cfg.logger.run_name}-triton"
    base.train(sae=TritonTopKTrainingSAE(sae_cfg))
    base.exit_without_teardown()
