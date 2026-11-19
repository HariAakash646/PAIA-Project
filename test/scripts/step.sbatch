#!/bin/bash
# Runs the training step benchmark. Extra arguments go to `fsae step`:
#   sbatch test/scripts/step.sbatch --shapes models --implementations dense torch triton
# The job writes test/results/step/<timestamp>_<gpu>_job<id>.json.
#
#SBATCH --job-name=step
#SBATCH --partition=u22
#SBATCH --constraint=2080ti
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=test/logs/%x-%j.out

source "$SLURM_SUBMIT_DIR/test/scripts/common.sh"

uv run fsae step "$@"
