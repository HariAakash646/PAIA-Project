#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

start_log benchmark
prepare_gpu
uv run --frozen python -m source.evaluation.sparse_dot \
    --backends triton cuda --baseline triton \
    --shapes dev auxk proposal --include-auxk \
    --warmup 10 --repetitions 50 "$@"
