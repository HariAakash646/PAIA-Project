#!/bin/bash
# Runs the fused encoder benchmark. Extra arguments go to `fsae encoder`:
#   sbatch test/scripts/encoder.sbatch --shapes models --backends triton cuda
# The job writes test/results/encoder/<timestamp>_<gpu>_job<id>.json.
#
#SBATCH --job-name=encoder
#SBATCH --partition=u22
#SBATCH --constraint=2080ti
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=test/logs/%x-%j.out

source "$SLURM_SUBMIT_DIR/test/scripts/common.sh"

uv run fsae encoder "$@"
