# Fused Kernels for Sparse Autoencoders

GPU kernels that train top-k sparse autoencoders (SAEs) on the selected latents only, and the code
that checks and measures them. [`docs/report.typ`](docs/report.typ) explains the method, the math
and the results.

## Layout

```
source/
  backends/      the kernels: triton (triton.py), cuda (cuda/)
  sae/           the sae_lens training step on a backend, and its comparison with sae_lens
  evaluation/    benchmarks, timing, energy, profilers, correctness checks and result files
  configs.py     the SAE shapes that the benchmarks use
  train.py       end-to-end training
  plots.py       report figures
  cli.py         the `fsae` command
baseline/        the baselines: gather kernels (gather.py), OpenAI kernels (openai.py), sparsify (sparsify.py)
  vendor/        external code, unchanged: OpenAI's kernels.py and EleutherAI's sparsify package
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
| `uv run fsae stages` | splits the kernel time of the training step into the six products and the other stages, with the PyTorch profiler | `results/stages/*.json` |
| `uv run fsae counters` | reads memory traffic and cache hits with Nsight Compute, from the `ncu` in `FSAE_NCU` or on PATH | `results/counters/*.json` |
| `uv run fsae train` | trains an SAE on Gemma 3 270M with sae_lens | `scratch/train/` |
| `uv run fsae plot` | draws figures from the newest results | `docs/figures/*.pdf` |
| `typst compile docs/report.typ` | builds the report | `docs/report.pdf` |

Every command takes `--help`. `--shapes` takes a set name (`dev`, `auxk`, `proposal`) or a shape
name (`d1024-n32k-k32`, `d640-n16k-k64`). A shape name gives d_in, d_sae in units of 1024 and k. `--no-save` prints the table without writing a result file, and
`--no-energy` skips the energy measurement. `kernels`, `counters`, `step`, `stages` and `trace` take
`--data trained` with `--shapes proposal`, which runs them on the final weights, dead latents and last
training batch of the dense SAE that `fsae train` saved for each base model, in place of random inputs. `step`, `stages` and `trace` take `--implementations` from
`dense` (the `sae_lens` step), `compiled` (the same step under `torch.compile`), `torchsparse` (the
`sae_lens` step with sparse activations), `sparsify` (the step of EleutherAI's sparsify library), and
the backends `torch` (gathers), `openai` (OpenAI's Triton kernels), `triton` and `cuda`.

The benchmarks print one row per measurement as they go. `fsae kernels` prints rows like these:

```
         shape      B     K      D       N  backend       status  median ms   IQR ms   CV %  eff GB/s  min GB/s      mJ  speedup
--------------------------------------------------------------------------------------------------------------------------------
 d640-n16k-k32   4096    32    640   16384    torch           ok      1.798    0.001    0.7       193        30   411.4     1.00
 d640-n16k-k32   4096    32    640   16384   openai           ok      0.313    0.001    6.3      1109       172    76.6     5.74
 d640-n16k-k32   4096    32    640   16384   triton           ok      0.299    0.000    5.4      1162       180    74.1     6.01
 d640-n16k-k32   4096    32    640   16384     cuda           ok      0.444    0.000    1.0       782       121   106.8     4.05
```

`eff GB/s` counts every selected weight row as read from memory, and `min GB/s` counts each distinct
row once. The L2 cache serves repeated rows, so the bandwidth that memory delivers lies between the two. `counters`
measures it, but needs access to the GPU's performance counters, which ada does not give.

A result file holds the environment (GPU, driver, versions, git commit, SLURM job), the timing
protocol, the run's parameters, and one record per measurement.
