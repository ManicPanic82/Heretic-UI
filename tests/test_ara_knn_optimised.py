"""Tests for the optimizer-level improvements in ara_optimized.py."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ara_optimized import (  # noqa: E402
    _REFERENCE_NORM_CACHE,
    _reference_norms_sq,
    mean_distances_to_knn_optimised,
)


def _reference(a: torch.Tensor, b: torch.Tensor, k: int) -> torch.Tensor:
    dist = torch.cdist(a, b)
    return torch.topk(dist, k, dim=1, largest=False).values.mean(dim=1)


@pytest.mark.parametrize("chunk_size", [None, 1, 7, 64])
def test_chunked_knn_matches_cdist(chunk_size):
    torch.manual_seed(7)
    a = torch.randn(33, 16)
    b = torch.randn(21, 16)

    result = mean_distances_to_knn_optimised(a, b, 5, chunk_size=chunk_size)

    assert torch.allclose(result, _reference(a, b, 5), atol=1e-5)


def test_knn_handles_empty_query_set():
    result = mean_distances_to_knn_optimised(
        torch.zeros(0, 4), torch.randn(3, 4), 2, chunk_size=2
    )

    assert result.shape == (0,)


def test_reference_norms_are_cached_by_tensor_identity():
    _REFERENCE_NORM_CACHE.clear()
    b = torch.randn(10, 8)

    first = _reference_norms_sq(b)
    second = _reference_norms_sq(b)

    assert first is second
    assert len(_REFERENCE_NORM_CACHE) == 1

    other = torch.randn(10, 8)
    assert _reference_norms_sq(other) is not first
    assert len(_REFERENCE_NORM_CACHE) == 2


def test_reference_norms_match_direct_computation():
    torch.manual_seed(11)
    b = torch.randn(9, 5)

    expected = (b * b).sum(dim=1, keepdim=True)

    assert torch.allclose(_reference_norms_sq(b), expected)
