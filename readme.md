# Fused Kernels for Sparse Autoencoders

GPU kernels that train top-k sparse autoencoders (SAEs) on the selected latents only, and the code
that checks and measures them. [`docs/report.typ`](docs/report.typ) explains the method, the math
and the results.

## Layout

```
source/
  backends/      the kernels: torch (reference.py), triton (triton.py), cuda (cuda/)
  sae/           the sae_lens training step on a backend, and its comparison with sae_lens
  evaluation/    benchmarks, timing, energy, profilers, correctness checks and result files
  configs.py     the SAE shapes that the benchmarks use
  train.py       end-to-end training
  plots.py       report figures
  cli.py         the `fsae` command
tests/           tests for the kernels and the training step
scripts/         SLURM job scripts for ada
docs/            the report and its figures
```

Runs also write to `results/`, `logs/` and `scratch/`, which git ignores.

## Setup

```sh
uv sync
uv run fsae env
```

The CUDA backend compiles on first use and needs `nvcc` from CUDA 12. Triton needs a Volta or newer
GPU.

## Commands

| Command | What it does | Output |
| --- | --- | --- |
| `uv run pytest` | tests every kernel against a float64 reference, and the training step against sae_lens | test report |
| `uv run fsae validate triton` | compares one training step of a backend with sae_lens | losses, gradient errors, PASS or FAIL |
| `uv run fsae kernels` | times `sparse_decode` on every backend and measures its energy | `results/kernels/*.json` |
| `uv run fsae step` | times a full training step and measures its energy and memory | `results/step/*.json` |
| `uv run fsae trace` | records the training step with Nsight Systems | `results/trace/*.json`, `scratch/trace/*.nsys-rep` |
| `uv run fsae counters` | reads memory traffic and cache hits with Nsight Compute | `results/counters/*.json` |
| `uv run fsae train` | trains an SAE on Gemma 3 270M with sae_lens | `scratch/train/` |
| `uv run fsae plot` | draws figures from the newest results | `docs/figures/*.pdf` |
| `typst compile docs/report.typ` | builds the report | `docs/report.pdf` |

Every command takes `--help`. `--shapes` takes a set name (`dev`, `auxk`, `proposal`) or a shape
name (`C2`, `n16k-k64`). `--no-save` prints the table without writing a result file, and
`--no-energy` skips the energy measurement. `step` and `trace` take `--implementations` from `dense` (the
`sae_lens` step), `compiled` (the same step under `torch.compile`), `torchsparse` (the `sae_lens`
step with sparse activations), and the backends `torch`, `triton` and `cuda`.

The benchmarks print one row per measurement as they go. `fsae kernels` prints rows like these:

```
        shape      B     K      D       N  backend       status  median ms   IQR ms   CV %  eff GB/s  min GB/s      mJ  speedup
-------------------------------------------------------------------------------------------------------------------------------
     n16k-k32   4096    32    640   16384    torch           ok      1.798    0.003    1.8       193        30   376.2     1.00
     n16k-k32   4096    32    640   16384   triton           ok      0.303    0.001   12.0      1149       178    69.9     5.94
     n16k-k32   4096    32    640   16384     cuda           ok      0.437    0.002    1.1       795       124   107.8     4.11
```

`eff GB/s` counts every selected weight row as read from memory, and `min GB/s` counts each distinct
row once. The L2 cache serves repeated rows, so the bandwidth that memory delivers lies between the two. `counters`
measures it, but needs access to the GPU's performance counters, which ada does not give.

A result file holds the environment (GPU, driver, versions, git commit, SLURM job), the timing
protocol, the run's parameters, and one record per measurement.
