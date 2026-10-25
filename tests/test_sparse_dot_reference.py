"""CPU checks for the reference and non-finite handling used to judge GPU kernels."""

import pytest
import torch

from source.evaluation.correctness import IncorrectOutput
from source.evaluation.sparse_dot_correctness import check_sparse_dot, sparse_dot_reference


def test_reference_has_known_selected_results():
    inputs = torch.tensor([[1.0, -2.0], [3.0, 4.0]])
    weights = torch.tensor([[2.0, 1.0], [-1.0, 3.0], [0.0, -2.0]])
    indices = torch.tensor([[2, 0, 2], [1, 2, 0]])
    reference = sparse_dot_reference(inputs, weights, indices)
    expected = torch.tensor([[4.0, 0.0, 4.0], [9.0, -8.0, 10.0]], dtype=torch.float64)
    assert torch.equal(reference.value, expected)
    check_sparse_dot(expected.float(), reference, "known results")


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_output_fails(value):
    reference = sparse_dot_reference(torch.ones(1, 2), torch.ones(1, 2), torch.zeros(1, 1).long())
    with pytest.raises(IncorrectOutput, match="non-finite"):
        check_sparse_dot(torch.tensor([[value]]), reference, "invalid output")


def test_reference_bound_depends_on_width_not_selected_count():
    inputs = torch.ones(1, 13)
    weights = torch.ones(1, 13)
    one = sparse_dot_reference(inputs, weights, torch.zeros(1, 1).long())
    many = sparse_dot_reference(inputs, weights, torch.zeros(1, 7).long())
    assert torch.equal(many.bound, one.bound.expand(1, 7))
