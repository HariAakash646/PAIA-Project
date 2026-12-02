# Usage

> How to install the package, run the tests, and reproduce every result of the report.

## Setup

```sh
uv sync
uv run fsae env
```

The CUDA backend compiles the first time it is called and needs `nvcc` from CUDA 12, which
`module load u22/cuda/12.6` provides on ada. Triton and `torch.compile` need a GPU of the Volta
generation or newer. The Gemma 3 models are gated on Hugging Face, so run `uv run hf auth login`
once before training on them. WikiText-103 downloads into the Hugging Face cache on first use.

The job scripts in `test/scripts/` run each command on ada with SLURM. Extra arguments go to the
command:

```sh
sbatch test/scripts/step.sbatch --shapes models --implementations compiled cuda --data trained
sbatch --constraint= --nodelist=gnode017 test/scripts/test.sbatch -q   # a GTX 1080 Ti node
```

## Tests

```sh
uv run pytest
uv run fsae validate cuda
```

`pytest` checks every kernel against a float64 reference with a rounding-error bound, and the
training step of every implementation against the dense `sae_lens` step. `fsae validate` runs the
second check for one implementation.

## Commands

Each benchmark writes one result file to `test/results/<command>/`.

| Command          | Measures                                                           |
| ---------------- | ------------------------------------------------------------------ |
| `fsae kernels`   | time and energy of `sparse_decode` on each backend                 |
| `fsae encoder`   | the fused encoder against the dense product and `torch.topk`       |
| `fsae backward`  | the fused backward kernels and their accumulation strategies       |
| `fsae step`      | time, energy and peak memory of a whole training step              |
| `fsae stages`    | kernel time of a step by stage, with the PyTorch profiler          |
| `fsae trace`     | launches and idle time of a step, with Nsight Systems              |
| `fsae counters`  | DRAM traffic, L2 hit rate and occupancy, with Nsight Compute       |
| `fsae cache`     | saves a base model's activations to the directory given by `--out` |
| `fsae train`     | trains an SAE, with the SAE in `scratch/train/`                    |
| `fsae evaluate`  | evaluates saved SAEs and adds the result to their result files     |
| `fsae summary`   | prints a comparison of the training runs of each base model        |
| `fsae seeds`     | prints the spread of the training quality over seeds               |
| `fsae components`| splits a stage result into parts, with each part's speedup         |
| `fsae plot`      | draws the figures into `docs/figures/`                             |
| `fsae intervals` | bootstrap intervals of the speedups and the spread between runs    |

Every command takes `--help`. `--shapes` takes a set name (`dev`, `auxk`, `models`) or shape names
such as `d1024-n32k-k32`, which give d_in, d_sae in units of 1024, and k. `--data trained` with
`--shapes models` runs a benchmark on the final weights, dead latents and last batch of the SAE that
`fsae train` saved for each base model, in place of random inputs. `--no-save` prints the table
without writing a result file.

`--implementations` and `--backends` take these names.

| Name              | Training step                                                |
| ----------------- | ------------------------------------------------------------ |
| `dense`           | `sae_lens` with dense tensors                                |
| `compiled`        | `dense` under `torch.compile` with CUDA graphs               |
| `torchsparse`     | `sae_lens` with sparse tensors, fails in the backward pass   |
| `sparsify`        | the step of EleutherAI's `sparsify` library                  |
| `torch`           | the sparse step with PyTorch gathers                         |
| `openai`          | the sparse step with the Triton kernels of Gao et al. (2024) |
| `triton`          | the sparse step with fused Triton kernels                    |
| `triton-separate` | the sparse step with one Triton kernel per gradient          |
| `cuda`            | the fused CUDA step                                          |
| `cuda-separate`   | the CUDA step with one kernel per gradient                   |
| `cuda-threshold`  | the fused CUDA step with the threshold encoder               |
| `cuda-tiled`      | the fused CUDA step with the shared-row decoder              |
| `cuda-chunk`      | the fused CUDA step with the chunk strategy                  |
| `cuda-atomic`     | the fused CUDA step with the atomic strategy                 |
| `cuda-range`      | the fused CUDA step with the range strategy                  |

## Reproduction

Every table and figure of the report comes from a file in `test/results/`. Each file holds the
environment of its run, with the GPU, the driver, the library versions, the git commit and the
SLURM job, then the timing protocol, the run's parameters and one record per measurement.

### Sparse Step

```sh
fsae kernels
fsae step --shapes dev models
fsae stages --shapes dev models --implementations dense sparsify torch openai triton
```

### Fused Encoder

```sh
fsae encoder --shapes models --backends cuda cuda-threshold --data trained
```

### Accumulation Strategies

```sh
fsae backward --shapes models --data trained
fsae backward --shapes models --data zipf
```

### Shared-Row Decoder

```sh
fsae kernels --shapes models --backends torch openai triton cuda cuda-tiled --data trained
```

The same command with `--data zipf` and `--data random` gives the other two inputs.

### Fused Step

```sh
fsae step --shapes models --data trained \
    --implementations compiled openai cuda-separate cuda cuda-threshold
fsae stages --shapes models --data trained \
    --implementations dense compiled cuda cuda-tiled
```

On a GTX 1080 Ti, the step benchmark runs with `dense` in place of `compiled`.

### Training

```sh
fsae train --model <model> --implementation <dense or cuda> --training-steps 5000 --no-wandb
fsae evaluate test/results/train/<run>.json
fsae summary
```

The dense runs of Gemma 3 1B and Qwen3 1.7B need two GPUs, and their CUDA runs need
`--store-batch-size 4 --buffer-batches 64` to fit on an 11 GB GPU. With two visible GPUs, `fsae
train` puts the base model on the second one.

### Seeds

```sh
fsae train --model <model> --implementation <dense or cuda> --seed <1, 2 or 3> \
    --training-steps 5000 --no-wandb
fsae evaluate test/results/train/<run>.json
fsae seeds
```

### Speedup of Each Part

```sh
fsae stages --shapes models --data trained --implementations dense openai cuda-separate cuda
fsae components test/results/stages/<run>.json
```

### Statistics

```sh
fsae intervals test/results/step/20261118T134837Z_rtx-2080-ti_job90749.json
```

You can run this command without a GPU. It prints the bootstrap intervals of the speedups in the given
step run and the spread of the compiled step between runs. It also prints the spread of the explained
variance in training.

### Figures

```sh
fsae plot --slides
fsae plot --report
```

To draw the two plots of the report at their printed size, add `--report`.
