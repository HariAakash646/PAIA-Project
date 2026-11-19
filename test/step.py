"""Tests the sparse training step against sae_lens's dense TopKTrainingSAE."""

import pytest
from sae_lens import TopKTrainingSAEConfig

from fsae.checks.step import compare_with_sae_lens
from support import backends


@pytest.mark.gpu
@pytest.mark.parametrize(
    "implementation",
    backends(
        "torch",
        "openai",
        "triton",
        "cuda",
        "triton-separate",
        "cuda-separate",
        "cuda-chunk",
        "cuda-atomic",
        "cuda-range",
    ),
)
@pytest.mark.parametrize("dead_fraction", [0.0, 0.3], ids=["no-auxk", "auxk"])
def test_step_matches_sae_lens(implementation, dead_fraction):
    config = TopKTrainingSAEConfig(d_in=640, d_sae=4096, k=64, dtype="float32", device="cuda")
    comparison = compare_with_sae_lens(implementation, config, dead_fraction=dead_fraction)
    # The fused backends must run the fused encoder, and the separate ones must not.
    fused = ("triton", "cuda", "cuda-chunk", "cuda-atomic", "cuda-range")
    assert comparison.fused == (implementation in fused)
    if comparison.fused:
        assert comparison.fallback < 256
    for name, (dense, sparse) in comparison.losses.items():
        assert sparse == pytest.approx(dense, rel=1e-5, abs=1e-7), name
    assert comparison.passed, str(comparison)
