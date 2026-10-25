#!/bin/bash
# Runs the test suite on one GPU. Extra arguments go to pytest:
#   sbatch scripts/test.sbatch -k sparse_decode -x
#
#SBATCH --job-name=test
#SBATCH --partition=u22
#SBATCH --constraint=2080ti
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out

source "$SLURM_SUBMIT_DIR/scripts/common.sh"

uv run pytest "$@"
