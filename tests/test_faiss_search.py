import numpy as np
import pytest

from recsys.retrieval.ann_index import ANNIndex
from recsys.retrieval.search import search_unseen


VECTORS = np.array([[1, 0], [.98, .2], [.8, .6], [0, 1], [-1, 0]], dtype=np.float32)
IDS = np.array([10, 20, 30, 40, 50])
QUERY = np.array([1, 0], dtype=np.float32)


def test_flat_search_refills_and_returns_only_unseen():
    index = ANNIndex(2, index_type="FlatIP").build(VECTORS, IDS)
    result = search_unseen(index, QUERY, {10, 20, 30}, k=2)
    assert result.items.tolist() == [40, 50]
    assert result.search_calls == 2
    assert result.scores[0] > result.scores[1]


@pytest.mark.parametrize("kind", ["FlatIP", "IVFFlat"])
def test_search_has_no_sentinel_results_and_allows_exhaustion(kind):
    options = {"nlist": 2, "nprobe": 1} if kind == "IVFFlat" else {}
    index = ANNIndex(2, index_type=kind, **options).build(VECTORS, IDS)
    result = search_unseen(index, QUERY, set(IDS[:-1]), k=5)
    assert result.items.tolist() == [50]
    assert np.isfinite(result.scores).all()
    assert search_unseen(index, QUERY, set(IDS), k=1).items.size == 0
    if kind == "IVFFlat":
        assert result.final_nprobe == 2
        assert index.nprobe == 1
        assert index.index.nprobe == 1


def test_exact_matches_dot_product_after_seen_filter():
    index = ANNIndex(2, index_type="FlatIP").build(VECTORS, IDS)
    unit = VECTORS / np.linalg.norm(VECTORS, axis=1, keepdims=True)
    mask = np.isin(IDS, [20, 40], invert=True)
    order = np.argsort(-(unit[mask] @ QUERY))
    result = search_unseen(index, QUERY, {20, 40}, k=3)
    np.testing.assert_array_equal(result.items, IDS[mask][order])
    np.testing.assert_allclose(result.scores, (unit[mask] @ QUERY)[order], atol=1e-6)


def test_invalid_query_and_probe_override():
    index = ANNIndex(2, nlist=2, nprobe=1).build(VECTORS, IDS)
    with pytest.raises(ValueError):
        search_unseen(index, QUERY[None, :], set(), k=1)
    with pytest.raises(ValueError):
        search_unseen(index, QUERY, set(), k=0)
    with pytest.raises(ValueError):
        index.search(QUERY[None, :], nprobe=3)
