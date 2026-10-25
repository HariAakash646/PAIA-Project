#!/bin/bash
# Nsight Systems trace of the training step. Extra arguments go to `fsae trace`:
#   sbatch scripts/trace.sbatch --shapes proposal --implementations dense torch triton
# Writes results/trace/<timestamp>_<gpu>_job<id>.json, and the Nsight Systems reports to scratch/trace/.
#
#SBATCH --job-name=trace
#SBATCH --partition=u22
#SBATCH --constraint=2080ti
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

source "$SLURM_SUBMIT_DIR/scripts/common.sh"

uv run fsae trace "$@"
