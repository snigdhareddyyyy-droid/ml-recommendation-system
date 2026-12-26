"""Seen-positive-aware candidate search shared by evaluation and serving."""

from dataclasses import dataclass

import numpy as np

from recsys.retrieval.ann_index import ANNIndex, positive_int


@dataclass(frozen=True)
class SearchResult:
    items: np.ndarray
    scores: np.ndarray
    search_calls: int
    final_nprobe: int | None


def search_unseen(index: ANNIndex, query: np.ndarray, seen: set[int], k: int) -> SearchResult:
    """Retrieve up to k unseen items, expanding depth and IVF probes if necessary.

    Per-query IVF parameters leave the persisted index setting and concurrent
    searches unaffected. A short result is possible if fewer than k items remain.
    """
    k = positive_int(k, "k")
    if query.ndim != 1:
        raise ValueError("Expected a single query vector")
    if index.item_ids is None:
        raise RuntimeError("Index must be built or loaded before searching")
    count = len(index.item_ids)
    depth = min(count, k + min(k, len(seen)))
    probes, nlist = index.nprobe, index.nlist
    calls = 0
    blocked = np.fromiter(seen, dtype=np.int64, count=len(seen))
    while True:
        scores, items = index.search(query[None, :], depth, nprobe=probes)
        calls += 1
        scores, items = scores[0], items[0]
        valid = (items >= 0) & np.isfinite(scores)
        eligible = valid & ~np.isin(items, blocked)
        if eligible.sum() >= k:
            break
        if valid.sum() == depth and depth < count:
            depth = min(count, 2 * depth)
        elif probes is not None and nlist is not None and probes < nlist:
            probes = min(nlist, 2 * probes)
        else:
            break
    return SearchResult(items[eligible][:k], scores[eligible][:k], calls, probes)
