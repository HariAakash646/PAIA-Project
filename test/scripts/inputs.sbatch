#!/bin/bash
# Runs the selection, tile and offset statistics. Extra arguments go to `fsae inputs`:
#   sbatch test/scripts/inputs.sbatch --batches 20
# The job writes test/results/inputs/<timestamp>_<gpu>_job<id>.json.
#
#SBATCH --job-name=inputs
#SBATCH --partition=u22
#SBATCH --constraint=2080ti
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=test/logs/%x-%j.out

source "$SLURM_SUBMIT_DIR/test/scripts/common.sh"

uv run fsae inputs "$@"
