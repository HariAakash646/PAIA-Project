"""
Tests the sparse training step against sae_lens's dense TopKTrainingSAE, as Section 5.8 of the
proposal requires.
"""

import pytest
from sae_lens import TopKTrainingSAEConfig

from source.sae.validation import compare_with_sae_lens
from support import backends


@pytest.mark.gpu
@pytest.mark.parametrize("implementation", backends("torch", "openai", "triton"))
@pytest.mark.parametrize("dead_fraction", [0.0, 0.3], ids=["no-auxk", "auxk"])
def test_step_matches_sae_lens(implementation, dead_fraction):
    config = TopKTrainingSAEConfig(d_in=640, d_sae=4096, k=64, dtype="float32", device="cuda")
    comparison = compare_with_sae_lens(implementation, config, dead_fraction=dead_fraction)
    for name, (dense, sparse) in comparison.losses.items():
        assert sparse == pytest.approx(dense, rel=1e-5, abs=1e-7), name
    assert comparison.passed, str(comparison)
