#!/bin/bash
# Runs the sparse_dot benchmark. Extra arguments go to `python -m fsae.evaluation.dot`:
#   sbatch test/scripts/dot.sbatch --backends triton cuda --baseline triton --shapes dev auxk models --include-auxk
# The job writes test/results/sparse_dot/<timestamp>_<gpu>_job<id>.json.
#
#SBATCH --job-name=dot
#SBATCH --partition=u22
#SBATCH --constraint=2080ti
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=test/logs/%x-%j.out

source "$SLURM_SUBMIT_DIR/test/scripts/common.sh"

uv run python -m fsae.evaluation.dot "$@"
