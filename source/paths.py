"""
Directories that the package reads from and writes to.

Benchmark results go to results/ and everything else a run produces, such as CUDA builds and trained
SAEs, goes to scratch/. Git ignores both. Report figures go to docs/figures/, next to the report that
includes them, and are committed.
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRATCH_DIR = Path(os.environ.get("FUSED_SAE_SCRATCH", REPO_ROOT / "scratch"))
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = REPO_ROOT / "docs" / "figures"
