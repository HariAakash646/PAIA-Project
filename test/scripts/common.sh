# Setup shared by every job in test/scripts/. The job scripts source this file. It is not run on its own.
#
# Submit jobs from the repository root with `sbatch test/scripts/<job>.sbatch`. SLURM runs a copy of the
# job script from its spool directory, so $SLURM_SUBMIT_DIR is the only way to find the repository.

set -euo pipefail

if [[ ! -f "${SLURM_SUBMIT_DIR:-}/pyproject.toml" ]]; then
    echo "submit from the repository root: sbatch test/scripts/<job>.sbatch" >&2
    exit 1
fi
cd "$SLURM_SUBMIT_DIR"

# The CUDA extension needs nvcc. torch is built against CUDA 12.6, and the major versions must match.
if ! command -v module >/dev/null; then
    source /etc/profile.d/modules.sh
fi
# The module scripts read unset variables, so the unset-variable check is off while they run.
set +u
module load u22/cuda/12.6
set -u

# uv is installed in ~/.local/bin.
export PATH="$HOME/.local/bin:$PATH"
# uv installs exactly what uv.lock lists and never resolves dependencies again on a compute node.
export UV_FROZEN=1
# Python writes output immediately, so the job log shows progress as it happens.
export PYTHONUNBUFFERED=1
# nvcc writes its intermediate files to $TMPDIR, and /tmp on some compute nodes is full. Each job gets
# a directory under scratch/, which it removes when it exits.
export TMPDIR="$SLURM_SUBMIT_DIR/scratch/tmp/$SLURM_JOB_ID"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT

if commit=$(git rev-parse --short HEAD 2>/dev/null); then
    git diff --quiet HEAD || commit+=" (modified)"
else
    commit="none (not a git checkout)"
fi

echo "job      ${SLURM_JOB_ID} (${SLURM_JOB_NAME}) on $(hostname)"
echo "gpu      $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
echo "commit   ${commit}"
echo "started  $(date --iso-8601=seconds)"
echo

uv sync --quiet
