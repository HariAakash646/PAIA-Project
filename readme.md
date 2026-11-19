# Fused Kernels for Sparse Autoencoders

> CUDA and Triton kernels that train top-k sparse autoencoders on the selected latents only, inside
> the training step of `sae_lens`.

A sparse autoencoder (SAE) rewrites each activation of a language model as a sparse combination of
the entries of a large learned dictionary. A top-k SAE keeps only the k largest of its latents for
each token, but the standard training step computes and stores every latent and multiplies the
zeros. This project rebuilds that step around kernels that work on the selected latents only. A
fused encoder computes the encoder product and selects the top k inside the kernel, so the full
table of scores never reaches GPU memory, and two fused backward kernels compute each layer's
gradients in one pass over the selected latents.

The fused step trains TopK SAEs on Gemma 3 and Qwen3 models about three times faster than the
dense step compiled with `torch.compile`, and the SAEs it trains match densely trained ones in
reconstruction quality.

The method, the experiments and the results are in the report,
[docs/report/report.pdf](docs/report/report.pdf). [fsae/readme.md](fsae/readme.md) explains how to
install the code, run the tests, and reproduce every table and figure.
