#!/usr/bin/env bash
# These runners are independent of SLURM and the cluster's module system.
set -euo pipefail

SPARSE_DOT_REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$SPARSE_DOT_REPO_ROOT"

export PYTHONUNBUFFERED=1
# Compiling torch headers in several translation units can otherwise exhaust host RAM.
export MAX_JOBS="${MAX_JOBS:-2}"

start_log() {
    mkdir -p logs/sparse_dot
    local log_path="logs/sparse_dot/$1-$(date -u +%Y%m%dT%H%M%SZ).log"
    exec > >(tee "$log_path") 2>&1
    echo "Log: $log_path"
}

prepare_gpu() {
    uv sync --frozen
    uv run --frozen python scripts/sparse_dot/check_environment.py
}
