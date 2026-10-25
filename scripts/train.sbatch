#!/bin/bash
# End-to-end SAE training (E4). Extra arguments go to `fsae train`:
#   sbatch scripts/train.sbatch --model qwen-0.6b --implementation triton
# Options given to sbatch override the directives below, so another GPU type is selected with
#   sbatch --constraint=1080ti scripts/train.sbatch --model gemma-270m --implementation dense
# Gemma 3 is gated on Hugging Face, so run `uv run hf auth login` once on the login node first.
# Also run `uv run wandb login`, unless the job passes --no-wandb.
# Writes the SAE, checkpoints and wandb logs under scratch/train/<implementation>/.
#
#SBATCH --job-name=train
#SBATCH --partition=u22
#SBATCH --constraint=2080ti
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=30G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out

source "$SLURM_SUBMIT_DIR/scripts/common.sh"

uv run fsae train "$@"
