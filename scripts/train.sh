#!/usr/bin/env bash
# Trains every implementation on every base model on a machine without SLURM, such as the RTX 4090.
# Extra arguments go to every `fsae train` call:
#   scripts/train.sh --no-wandb
#   STORAGE=/mnt/hdd/fsae scripts/train.sh
#   MODELS="gemma-270m" IMPLEMENTATIONS="dense triton" TOKENS=2097152 scripts/train.sh
#   FSAE_NCU=/opt/nvidia/nsight-compute/2025.1.1/ncu scripts/train.sh
# The gather step, torch, is left out by default. With AuxK it builds a tensor of tokens x d_in / 2 x
# d_in floats, which is 34.36 GB for Qwen3 1.7B. Add it to IMPLEMENTATIONS to train it anyway.
# STORAGE is a directory on a larger disk. If it is set, the base models, WikiText, the finished
# SAEs, the wandb files and the finished activation caches go under it. Otherwise they go to scratch/
# and to the usual Hugging Face cache. The script deletes nothing, so a machine without a network
# connection can run it again from what is on disk. Set HF_HUB_OFFLINE=1 on such a machine, and pass
# --no-wandb.
#
# For each model, `fsae cache` saves the float32 activations of TOKENS tokens (default 1048576) to
# ACTIVATIONS (default scratch/activations/), and every implementation trains on them. Then the
# cache moves to <storage>/scratch/activations/, and a later run moves it back and uses it again
# instead of running `fsae cache`. The caches hold the middle layer of each model, so --layer must
# not be passed. Each training step reads 4096 activations from the cache, which is 10.5 MB for
# Gemma 3 270M. The RTX 4090 runs the triton step of that model in 11.3 ms, so the cache in use needs
# about 930 MB/s and belongs on the SSD, not on a hard disk.
#
# Files go to the SSD only if it keeps 1 GB free afterwards. If the cache does not fit, it stays on
# the larger disk and the runs read it from there. If STORAGE is set and the SSD has room after the
# cache, the model's files are copied to scratch/models/ for its training runs, and the copy is
# removed after them. The original stays in the Hugging Face cache on the larger disk.
#
# With the defaults, the cache in use is at most 8.59 GB, for Qwen3 1.7B. STORAGE ends up holding
# 35.19 GB, which is the four base models (8.20 GB), all 20 SAEs (6.25 GB), the four caches
# (20.42 GB) and WikiText (0.32 GB), plus wandb's copies of the SAEs if wandb is on. The log of each
# step is in logs/train/. Each training run saves its step times, energy and evaluations to
# results/train/, and the kernel counters go to results/counters/.
set -euo pipefail
# A failing command ends the script, so this names the line where it stopped.
trap 'echo "train.sh stopped at line $LINENO: $BASH_COMMAND" >&2' ERR

cd "$(dirname -- "${BASH_SOURCE[0]}")/.."

export PYTHONUNBUFFERED=1

MODELS="${MODELS:-gemma-270m qwen-0.6b gemma-1b qwen-1.7b}"
IMPLEMENTATIONS="${IMPLEMENTATIONS:-dense compiled openai triton cuda}"
TOKENS="${TOKENS:-1048576}"

if [[ -n "${STORAGE:-}" ]]; then
    export FUSED_SAE_SCRATCH="$STORAGE/scratch"
    # Only the model cache moves. HF_HOME also holds the Hugging Face login, which Gemma needs.
    export HF_HUB_CACHE="$STORAGE/huggingface"
fi
scratch="${FUSED_SAE_SCRATCH:-$PWD/scratch}"
activations="${ACTIVATIONS:-$PWD/scratch/activations}"

# wandb copies every uploaded SAE into its staging and cache directories, so both go to the larger
# disk. The wandb login is in ~/.netrc, which this does not move.
export WANDB_CACHE_DIR="$scratch/wandb/cache"
export WANDB_DATA_DIR="$scratch/wandb/data"

# These are the widths of the base models, from PROPOSAL_CONFIGS in source/configs.py, and their
# Hugging Face ids, from BASE_MODELS in source/train.py.
declare -A WIDTHS=([gemma-270m]=640 [qwen-0.6b]=1024 [gemma-1b]=1152 [qwen-1.7b]=2048)
declare -A HUGGING_FACE_IDS=(
    [gemma-270m]="google/gemma-3-270m"
    [qwen-0.6b]="Qwen/Qwen3-0.6B"
    [gemma-1b]="google/gemma-3-1b-pt"
    [qwen-1.7b]="Qwen/Qwen3-1.7B"
)
# Hugging Face resolves its cache directory in this order.
hub_cache="${HF_HUB_CACHE:-${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}/hub}"
models="$PWD/scratch/models"
# The SSD keeps this much free for logs, results and the torch compile caches.
margin=1000000000

# Prints the free bytes of the filesystem that holds a directory.
free_bytes() {
    df --output=avail -B1 "$1" | tail -n 1
}

mkdir -p logs/train "$activations" "$models"
uv sync --frozen --quiet

failed=()
for model in $MODELS; do
    if [[ -z "${WIDTHS[$model]:-}" ]]; then
        echo "unknown model $model" >&2
        exit 1
    fi
    # Each token holds d_in float32 values and a 4-byte token id.
    cache_bytes=$((TOKENS * (WIDTHS[$model] * 4 + 4)))
    cache="$activations/$model"
    stored="$scratch/activations/$model"
    # sae_lens writes state.json last, so a cache without it is incomplete.
    if [[ ! -e "$cache" && -f "$stored/state.json" && "$stored" != "$cache" ]]; then
        if (($(free_bytes "$activations") >= cache_bytes + margin)); then
            echo "moving the cache of $model from $stored to $cache"
            mv "$stored" "$cache"
        else
            echo "the SSD has no room for the cache of $model, so the runs read it from $stored"
            cache="$stored"
        fi
    elif [[ ! -f "$cache/state.json" ]] && (($(free_bytes "$activations") < cache_bytes + margin)); then
        echo "the SSD has no room for the cache of $model, so it is written to $stored"
        cache="$stored"
        mkdir -p "$scratch/activations"
    fi
    if [[ -f "$cache/state.json" ]]; then
        echo "using the existing cache in $cache"
    else
        # sae_lens refuses to write into a directory that is not empty, so an incomplete cache is
        # moved aside and kept.
        if [[ -e "$cache" ]]; then
            mv "$cache" "$cache-incomplete-$(date -u +%Y%m%dT%H%M%SZ)"
        fi
        log="logs/train/$model-cache-$(date -u +%Y%m%dT%H%M%SZ).log"
        echo "caching $TOKENS tokens of $model, log in $log"
        if ! uv run --frozen fsae cache --model "$model" --tokens "$TOKENS" --out "$cache" >"$log" 2>&1; then
            echo "failed: cache of $model"
            failed+=("$model/cache")
            continue
        fi
    fi
    # The apparent size is the size of the files, which NFS reports before it allocates the blocks.
    du -sh --apparent-size "$cache"

    # If `fsae cache` ran, it downloaded the model into the Hugging Face cache. If the cache was reused,
    # the model may be missing there, and find fails, so `|| true` keeps the script running. The runs
    # then download the model by its Hugging Face id. The copy follows the cache's symbolic links, so
    # it holds the files themselves.
    model_options=()
    snapshot=$(find "$hub_cache/models--${HUGGING_FACE_IDS[$model]//\//--}/snapshots" -mindepth 1 \
        -maxdepth 1 -type d 2>/dev/null | head -n 1 || true)
    if [[ -z "$snapshot" ]]; then
        echo "$model is not in $hub_cache, so the first run downloads it"
    fi
    if [[ -n "${STORAGE:-}" && -n "$snapshot" ]]; then
        # A copy left by a run that stopped early duplicates the Hugging Face cache too.
        if [[ -e "$models/$model" ]]; then
            rm -r "$models/$model"
        fi
        model_bytes=$(du -sbL "$snapshot" | cut -f 1)
        if (($(free_bytes "$models") >= model_bytes + margin)); then
            echo "copying $model to $models/$model"
            cp -rL "$snapshot" "$models/$model"
            model_options=(--model-path "$models/$model")
        else
            echo "the SSD has no room for $model, so the runs load it from $snapshot"
        fi
    fi

    for implementation in $IMPLEMENTATIONS; do
        log="logs/train/$model-$implementation-$(date -u +%Y%m%dT%H%M%SZ).log"
        echo "training $implementation on $model, log in $log"
        # A failed run is recorded and the remaining runs continue.
        if ! uv run --frozen fsae train --model "$model" --implementation "$implementation" \
            --cache "$cache" "${model_options[@]}" "$@" >"$log" 2>&1; then
            echo "failed: $implementation on $model"
            failed+=("$model/$implementation")
        fi
        df -h "$activations" "$scratch" | tail -n +2
    done

    # The copy duplicates files that stay in the Hugging Face cache, so removing it loses nothing.
    if ((${#model_options[@]} > 0)); then
        rm -r "$models/$model"
    fi

    # The next model's cache needs the space on the SSD, so this one moves to the larger disk.
    if [[ "$cache" != "$stored" ]]; then
        echo "moving the cache of $model to $stored"
        mkdir -p "$scratch/activations"
        # mv would put the cache inside an existing directory, so an older cache there is renamed.
        if [[ -e "$stored" ]]; then
            mv "$stored" "$stored-older-$(date -u +%Y%m%dT%H%M%SZ)"
        fi
        mv "$cache" "$stored"
    fi
done

# Nsight Compute replays each kernel many times to read its hardware counters, so the counters are
# read in a separate benchmark after training. It needs permission to read counters, and the ncu of
# Nsight Compute in FSAE_NCU or on PATH. Another program called ncu can come first on PATH, such as
# the npm-check-updates package of Node.js, so FSAE_NCU names the binary to use.
export FSAE_NCU="${FSAE_NCU:-$(command -v ncu || true)}"
if [[ -x "$FSAE_NCU" ]]; then
    log="logs/train/counters-$(date -u +%Y%m%dT%H%M%SZ).log"
    echo "reading the kernel counters, log in $log"
    if ! uv run --frozen fsae counters --shapes proposal dev auxk >"$log" 2>&1; then
        echo "failed: counters"
        failed+=("counters")
    fi
else
    echo "ncu is not on PATH and FSAE_NCU is not set, so the kernel counters were not read"
fi

du -sh "$scratch"/train/* 2>/dev/null || true
echo "result files are in results/train/ and results/counters/"
if ((${#failed[@]} > 0)); then
    echo "failed runs: ${failed[*]}"
    exit 1
fi
