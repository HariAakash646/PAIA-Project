#!/usr/bin/env bash
# Trains every implementation on every base model on a machine without SLURM, such as the RTX 4090.
# Extra arguments go to every `fsae train` call:
#   scripts/train.sh --no-wandb
#   STORAGE=/mnt/hdd/fsae scripts/train.sh
#   MODELS="gemma-270m" IMPLEMENTATIONS="dense triton" TOKENS=2097152 scripts/train.sh
# STORAGE is a directory on a larger disk. If it is set, the base models, the finished SAEs and the
# wandb files go under it. Otherwise they go to scratch/ and to the usual Hugging Face cache.
#
# For each model, `fsae cache` saves the float32 activations of TOKENS tokens (default 1048576) to
# ACTIVATIONS (default scratch/activations/), every implementation trains on them, and then the
# cache is deleted. The base models stay in the Hugging Face cache. The caches hold layer 12, so
# --layer must not be passed. Each training step reads 4096 activations from the cache, which is
# 10.5 MB for Gemma 3 270M. The RTX 4090 runs the triton step of that model in 11.3 ms, so the cache
# needs about 930 MB/s and belongs on the SSD, not on a hard disk.
#
# With the defaults, the largest cache is 8.59 GB, for Qwen3 1.7B. STORAGE ends up holding 15.70 GB,
# which is the four base models (8.20 GB) and all 24 SAEs (7.50 GB). The log of each step is in
# logs/train/. Each training run saves its step times, energy and evaluations to results/train/, and
# the kernel counters go to results/counters/.
set -euo pipefail

cd "$(dirname -- "${BASH_SOURCE[0]}")/.."

export PYTHONUNBUFFERED=1

MODELS="${MODELS:-gemma-270m qwen-0.6b gemma-1b qwen-1.7b}"
IMPLEMENTATIONS="${IMPLEMENTATIONS:-dense compiled openai torch triton cuda}"
TOKENS="${TOKENS:-1048576}"

if [[ -n "${STORAGE:-}" ]]; then
    export FUSED_SAE_SCRATCH="$STORAGE/scratch"
    # Only the model cache moves. HF_HOME also holds the Hugging Face login, which Gemma needs.
    export HF_HUB_CACHE="$STORAGE/huggingface"
fi
scratch="${FUSED_SAE_SCRATCH:-$PWD/scratch}"
activations="${ACTIVATIONS:-$PWD/scratch/activations}"

# wandb copies every uploaded SAE into its staging and cache directories. Pointing both at a
# temporary directory lets the script delete the copies after each run. The wandb login is in
# ~/.netrc, which this does not touch.
wandb_temporary="$scratch/wandb-temporary"

mkdir -p logs/train
uv sync --frozen --quiet

failed=()
for model in $MODELS; do
    cache="$activations/$model-L12"
    # sae_lens refuses to write into a directory that is not empty.
    rm -rf "$cache"
    log="logs/train/$model-cache-$(date -u +%Y%m%dT%H%M%SZ).log"
    echo "caching $TOKENS tokens of $model, log in $log"
    if uv run --frozen fsae cache --model "$model" --tokens "$TOKENS" --out "$cache" \
        >"$log" 2>&1; then
        # The apparent size is the size of the files, which NFS reports before it allocates the blocks.
        du -sh --apparent-size "$cache"
        for implementation in $IMPLEMENTATIONS; do
            log="logs/train/$model-$implementation-$(date -u +%Y%m%dT%H%M%SZ).log"
            echo "training $implementation on $model, log in $log"
            export WANDB_CACHE_DIR="$wandb_temporary/cache"
            export WANDB_DATA_DIR="$wandb_temporary/data"
            # A failed run is recorded and the remaining runs continue.
            if ! uv run --frozen fsae train --model "$model" --implementation "$implementation" \
                --cache "$cache" "$@" >"$log" 2>&1; then
                echo "failed: $implementation on $model"
                failed+=("$model/$implementation")
            fi
            rm -rf "$wandb_temporary"
            df -h "$activations" "$scratch" | tail -n +2
        done
    else
        echo "failed: cache of $model"
        failed+=("$model/cache")
    fi

    rm -rf "$cache"
done

# Nsight Compute replays each kernel many times to read its hardware counters, so the counters are
# read in a separate benchmark after training. It needs ncu on PATH and permission to read counters.
if command -v ncu >/dev/null; then
    log="logs/train/counters-$(date -u +%Y%m%dT%H%M%SZ).log"
    echo "reading the kernel counters, log in $log"
    if ! uv run --frozen fsae counters --shapes proposal dev auxk >"$log" 2>&1; then
        echo "failed: counters"
        failed+=("counters")
    fi
else
    echo "ncu is not on PATH, so the kernel counters were not read"
fi

du -sh "$scratch"/train/* 2>/dev/null || true
echo "result files are in results/train/ and results/counters/"
if ((${#failed[@]} > 0)); then
    echo "failed runs: ${failed[*]}"
    exit 1
fi
