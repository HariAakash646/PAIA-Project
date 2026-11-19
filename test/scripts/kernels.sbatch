#!/bin/bash
# Runs the kernel microbenchmarks. Extra arguments go to `fsae kernels`:
#   sbatch test/scripts/kernels.sbatch --shapes models --backends triton cuda --repetitions 100
# The job writes test/results/kernels/<timestamp>_<gpu>_job<id>.json.
#
#SBATCH --job-name=kernels
#SBATCH --partition=u22
#SBATCH --constraint=2080ti
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=test/logs/%x-%j.out

source "$SLURM_SUBMIT_DIR/test/scripts/common.sh"

uv run fsae kernels "$@"
