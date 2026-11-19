#!/bin/bash
# Runs the backward kernel benchmark. Extra arguments go to `fsae backward`:
#   sbatch test/scripts/backward.sbatch --shapes models --data zipf
# The job writes test/results/backward/<timestamp>_<gpu>_job<id>.json.
#
#SBATCH --job-name=backward
#SBATCH --partition=u22
#SBATCH --constraint=2080ti
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=test/logs/%x-%j.out

source "$SLURM_SUBMIT_DIR/test/scripts/common.sh"

uv run fsae backward "$@"
