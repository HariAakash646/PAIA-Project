#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

start_log correctness
prepare_gpu
uv run --frozen pytest \
    tests/test_sparse_dot_reference.py \
    tests/test_sparse_dot.py \
    tests/test_sparse_decode.py \
    -v "$@"

# A small timing run also exercises benchmark input generation and JSON output.
uv run --frozen python -m source.evaluation.sparse_dot \
    --backends cuda --baseline cuda --shapes d640-n16k-k64 \
    --batch-size 32 --warmup 3 --repetitions 10
