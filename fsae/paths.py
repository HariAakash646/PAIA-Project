"""
Directories that the package reads from and writes to.

Benchmark and training results go to test/results/, which is committed. Everything else a run
produces, such as CUDA builds and trained SAEs, goes to scratch/, which git ignores. Figures go to
docs/figures/.
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRATCH_DIR = Path(os.environ.get("FUSED_SAE_SCRATCH", REPO_ROOT / "scratch"))
RESULTS_DIR = REPO_ROOT / "test" / "results"
FIGURES_DIR = REPO_ROOT / "docs" / "figures"
