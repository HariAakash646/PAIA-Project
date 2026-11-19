"""
The baselines that the sparse training step is compared with, and the external code they run.

The "dense", "compiled" and "torchsparse" implementations run the TopKTrainingSAE of sae_lens at the
version that uv.lock pins, with configs that the step benchmark sets. The "openai" implementation in
openai.py runs the Triton kernels of Gao et al. (2024) inside the sparse step. The "sparsify"
implementation in sparsify.py runs the training step of EleutherAI's sparsify library. The "torch"
implementation in gather.py writes the three operations of the sparse step with PyTorch gathers and
index_add_. vendor/ holds the external code unchanged, with each upstream license.
"""
