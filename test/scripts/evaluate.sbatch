#!/bin/bash
# Evaluates the saved SAEs of finished training runs. Extra arguments go to `fsae evaluate`:
#   sbatch test/scripts/evaluate.sbatch test/results/train/<run>.json test/results/train/<run>.json
# The job adds "saved_evaluation" to each result file.
#
#SBATCH --job-name=evaluate
#SBATCH --partition=u22
#SBATCH --constraint=2080ti
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=test/logs/%x-%j.out

source "$SLURM_SUBMIT_DIR/test/scripts/common.sh"

uv run fsae evaluate "$@"
