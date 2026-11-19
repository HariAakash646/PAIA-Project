#!/bin/bash
# Trains one SAE. Extra arguments go to `fsae train`:
#   sbatch test/scripts/train.sbatch --model qwen-0.6b --implementation triton
#   sbatch --constraint=1080ti test/scripts/train.sbatch --model gemma-270m --implementation dense
# Options given to sbatch override the directives below, as the second example does for the GPU type.
# Gemma 3 is gated on Hugging Face, so `uv run hf auth login` must run once on the login node first.
# `uv run wandb login` must also run once, unless the job passes --no-wandb.
# The job writes the SAE, checkpoints and wandb logs under scratch/train/<implementation>/.
#
#SBATCH --job-name=train
#SBATCH --partition=u22
#SBATCH --constraint=2080ti
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=test/logs/%x-%j.out

source "$SLURM_SUBMIT_DIR/test/scripts/common.sh"

uv run fsae train "$@"
