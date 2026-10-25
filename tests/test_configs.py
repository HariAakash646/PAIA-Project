"""Tests the cost model of Section 3.2 of the proposal against its Table 2."""

import pytest

from source.configs import PROPOSAL_CONFIGS, SHAPE_SETS, SAEShape, resolve_shapes

MIB = 2**20

# Each row of Table 2 lists d, R, n, k, and the size in MiB of the float32 latent tensor at a batch of
# 4096 tokens. Table 2 calls the rows C1 to C4, and the first column holds the name of each shape here.
TABLE_2 = [
    ("d640-n20k-k32", 640, 32, 20_480, 32, 320),
    ("d1024-n32k-k32", 1024, 32, 32_768, 32, 512),
    ("d1152-n36k-k32", 1152, 32, 36_864, 32, 576),
    ("d2048-n32k-k64", 2048, 16, 32_768, 64, 512),
]


@pytest.mark.parametrize(("name", "d", "R", "n", "k", "latent_mib"), TABLE_2)
def test_proposal_configs_match_table_2(name, d, R, n, k, latent_mib):
    shape = next(shape for shape in PROPOSAL_CONFIGS if shape.name == name)
    assert (shape.d_in, shape.d_sae, shape.k) == (d, n, k)
    assert shape.expansion_factor == R
    assert shape.latent_tensor_bytes() == latent_mib * MIB


@pytest.mark.parametrize(("n", "k", "expected"), [(20_480, 32, 5.95), (32_768, 32, 5.97), (32_768, 64, 5.94)])
def test_ideal_speedup(n, k, expected):
    shape = SAEShape("test", d_in=640, d_sae=n, k=k)
    assert round(shape.ideal_speedup, 2) == expected


def test_ideal_speedup_stays_near_six_for_every_config():
    assert all(5.9 < shape.ideal_speedup < 6.0 for shape in PROPOSAL_CONFIGS)


def test_resolve_shapes_expands_sets_and_names_in_order():
    shapes = resolve_shapes(["d1024-n32k-k32", "dev"])
    expected = ["d1024-n32k-k32"] + [shape.name for shape in SHAPE_SETS["dev"]]
    assert [shape.name for shape in shapes] == expected


def test_resolve_shapes_rejects_unknown_names():
    with pytest.raises(ValueError, match="unknown shape"):
        resolve_shapes(["d640-n8k-k32"])
