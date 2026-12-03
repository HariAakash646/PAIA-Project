# Fused Kernels for Sparse Autoencoders

> CUDA kernels for the training step of TopK sparse autoencoders in `sae_lens`, which compute only
> the selected latents of each token.

A sparse autoencoder (SAE) represents each activation of a language model as a sparse combination
of the entries of a large learned dictionary. In a TopK SAE, only the k largest of the n latents of
each token are not zero. The dense training step of `sae_lens` keeps a table of all n scores for
each token, and five of its six matrix products multiply zeros.

In our training step, we compute only the selected latents. In the fused encoder, we compute the
encoder product and select the top k of each tile while the scores are still on the chip. So the
table of all scores is never in GPU memory. With two fused backward kernels, we compute the weight
gradients in one pass over the selected latents.

We trained SAEs of Gemma 3 270M, Qwen3 0.6B, Gemma 3 1B and Qwen3 1.7B. On an RTX 2080 Ti, our step
is 2.90 to 3.10 times faster than the dense step under `torch.compile`. On an L40S and an RTX 4090,
it is 2.45 to 2.84 times faster. For runs from the same seed, the explained variance of our SAEs is
within 0.0003 of the dense SAEs.

## Documents

- [docs/report/report.pdf](docs/report/report.pdf) contains the method, the experiments and the
  results.
- [docs/slides/final.pdf](docs/slides/final.pdf) contains the slides of the final presentation.
- [fsae/readme.md](fsae/readme.md) contains the commands to install the code, run the tests and
  reproduce each table and figure of the report.

## Library

The kernels are also available as a library, at
[gamemaker1/fused-kernels-sae](https://github.com/gamemaker1/fused-kernels-sae). The library
contains only the fused CUDA step, as the `sae_lens` architecture `fused_topk`. To train with it,
use `FusedTopKTrainingSAEConfig` in place of `TopKTrainingSAEConfig`.

## Repository

| Directory         | Contents                                                      |
| ----------------- | ------------------------------------------------------------- |
| `fsae/kernels`    | the CUDA and Triton kernels                                   |
| `fsae/sae`        | the training step and the top-k selection                     |
| `fsae/plugin.py`  | the `sae_lens` architecture `fused_topk`                      |
| `fsae/evaluation` | the benchmarks, the tables and the figures                    |
| `base/`           | the baselines: the OpenAI kernels, sparsify and a PyTorch backend |
| `test/`           | the tests, the job scripts and the result files               |
| `docs/`           | the report, the slides and the figures                        |

## License

MIT. The license text is in [license](license).
