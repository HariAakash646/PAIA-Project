#!/bin/bash
# Measures the time of each stage of the training step. Extra arguments go to `fsae stages`:
#   sbatch test/scripts/stages.sbatch --shapes models --implementations dense sparsify openai triton
# The job writes test/results/stages/<timestamp>_<gpu>_job<id>.json.
#
#SBATCH --job-name=stages
#SBATCH --partition=u22
#SBATCH --constraint=2080ti
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=test/logs/%x-%j.out

source "$SLURM_SUBMIT_DIR/test/scripts/common.sh"

uv run fsae stages "$@"
