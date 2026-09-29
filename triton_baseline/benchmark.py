# Times one SAE training step (forward, backward, grad clip, Adam) for sae_lens's TopKTrainingSAE
# and the Triton version, on random activations so the LLM is not involved.
# Run:  python triton_baseline/benchmark.py

import os
import sys

import torch
from sae_lens import TopKTrainingSAE, TopKTrainingSAEConfig
from sae_lens.saes.sae import TrainStepInput

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from triton_sae import TritonTopKTrainingSAE

D_IN = 640              # Gemma 3 270M hidden size
BATCH = 4096            # train_batch_size_tokens in saelens.py
SETTINGS = [            # TWEAK: (d_sae, k)
    (16_384, 32), (16_384, 64), (16_384, 128),
    (65_536, 64),
]
WARMUP, ITERS = 5, 20


def time_train_step(cls, d_sae, k, dead_frac):
    try:
        return _time_train_step(cls, d_sae, k, dead_frac)
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        return None, None


def _time_train_step(cls, d_sae, k, dead_frac):
    cfg = TopKTrainingSAEConfig(d_in=D_IN, d_sae=d_sae, k=k, dtype="float32", device="cuda")
    torch.manual_seed(0)
    sae = cls(cfg)
    opt = torch.optim.Adam(sae.parameters(), lr=2e-4)
    x = torch.randn(BATCH, D_IN, device="cuda")
    dead = torch.rand(d_sae, device="cuda") < dead_frac
    step_input = TrainStepInput(sae_in=x, coefficients={}, dead_neuron_mask=dead,
                                n_training_steps=0, is_logging_step=False)

    def step():
        out = sae.training_forward_pass(step_input)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(sae.parameters(), 1.0)
        opt.step()
        opt.zero_grad()

    for _ in range(WARMUP):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(ITERS):
        step()
    end.record()
    torch.cuda.synchronize()
    ms = start.elapsed_time(end) / ITERS
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    del sae, opt, x
    torch.cuda.empty_cache()
    return ms, peak_gb


if __name__ == "__main__":
    print(f"GPU: {torch.cuda.get_device_name()}, batch {BATCH} tokens, d_in {D_IN}")
    print(f"{'d_sae':>7} {'k':>4} {'dead':>5} | {'sae_lens ms':>11} {'triton ms':>10} {'speedup':>8} | "
          f"{'sae_lens GB':>11} {'triton GB':>10}")
    for d_sae, k in SETTINGS:
        for dead_frac in (0.0, 0.3):   # 0.3 turns on the AuxK loss
            ref_ms, ref_gb = time_train_step(TopKTrainingSAE, d_sae, k, dead_frac)
            tri_ms, tri_gb = time_train_step(TritonTopKTrainingSAE, d_sae, k, dead_frac)
            fmt = lambda v, w: f"{'OOM':>{w}}" if v is None else f"{v:>{w}.2f}"
            speedup = f"{ref_ms / tri_ms:>7.2f}x" if ref_ms and tri_ms else f"{'-':>8}"
            print(f"{d_sae:>7} {k:>4} {dead_frac:>5} | {fmt(ref_ms, 11)} {fmt(tri_ms, 10)} {speedup} | "
                  f"{fmt(ref_gb, 11)} {fmt(tri_gb, 10)}")
