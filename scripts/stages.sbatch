#!/bin/bash
# Stage breakdown of the training step. Extra arguments go to `fsae stages`:
#   sbatch scripts/stages.sbatch --shapes proposal --implementations dense sparsify openai triton
# Writes results/stages/<timestamp>_<gpu>_job<id>.json.
#
#SBATCH --job-name=stages
#SBATCH --partition=u22
#SBATCH --constraint=2080ti
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

source "$SLURM_SUBMIT_DIR/scripts/common.sh"

uv run fsae stages "$@"
