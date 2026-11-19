#!/bin/bash
# Records an Nsight Systems trace of the training step. Extra arguments go to `fsae trace`:
#   sbatch test/scripts/trace.sbatch --shapes models --implementations dense torch triton
# The job writes test/results/trace/<timestamp>_<gpu>_job<id>.json.
# The Nsight Systems reports go to scratch/trace/.
#
#SBATCH --job-name=trace
#SBATCH --partition=u22
#SBATCH --constraint=2080ti
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=test/logs/%x-%j.out

source "$SLURM_SUBMIT_DIR/test/scripts/common.sh"

uv run fsae trace "$@"
