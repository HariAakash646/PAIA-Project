"""
The baselines that the sparse training step is compared with, and the external code they run.

B0 "dense", B1 "compiled" and B7 "torchsparse" run sae_lens's own TopKTrainingSAE, at the version
that uv.lock pins. The step benchmark sets their configs.

B2 "openai" is openai.py. It runs the Triton kernels of Gao et al. (2024) inside the sparse step.

B3 "sparsify" is sparsify.py. It runs the training step of EleutherAI's sparsify library.

B4 "torch" is gather.py. It writes the three operations of the sparse step with PyTorch gathers
and index_add_.

vendor/ holds the external code as the upstream repositories publish it, with each upstream
license. The code there is not edited, and ruff does not check it.
"""
