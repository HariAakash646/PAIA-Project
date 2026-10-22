"""Helpers that the test modules share for running a test on more than one backend."""

import pytest

from source.backends import unavailable_reason


def requires(name: str) -> pytest.MarkDecorator:
    """Returns a mark that skips the test where the backend cannot run on this machine's GPU."""
    reason = unavailable_reason(name)
    return pytest.mark.skipif(reason is not None, reason=reason or "")


def backends(*names: str) -> list:
    """Returns one pytest parameter per backend, each skipped where that backend cannot run."""
    return [pytest.param(name, marks=requires(name)) for name in names]
