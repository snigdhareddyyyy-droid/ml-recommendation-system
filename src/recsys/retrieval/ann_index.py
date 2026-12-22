"""FAISS approximate-nearest-neighbor index over item embeddings.

Inner-product search on L2-normalized vectors is equivalent to cosine
similarity, matching the two-tower training objective. An IVF index keeps p99
retrieval latency low enough to hit the serving SLA even with millions of items.
"""

from __future__ import annotations

from pathlib import Path

import faiss
import numpy as np


class ANNIndex:
    def __init__(self, dim: int, nlist: int = 4096, nprobe: int = 64):
        self.dim = dim
        self.nlist = nlist
        self.nprobe = nprobe
        self.index: faiss.Index | None = None
        self.item_ids: np.ndarray | None = None

    def build(self, embeddings: np.ndarray, item_ids: np.ndarray) -> "ANNIndex":
        embeddings = np.ascontiguousarray(embeddings.astype(np.float32))
        faiss.normalize_L2(embeddings)
        quantizer = faiss.IndexFlatIP(self.dim)
        index = faiss.IndexIVFFlat(quantizer, self.dim, self.nlist, faiss.METRIC_INNER_PRODUCT)
        index.train(embeddings)
        index.add(embeddings)
        index.nprobe = self.nprobe
        self.index = index
        self.item_ids = item_ids
        return self

    def search(
    self,
    queries: np.ndarray,
    top_k: int = 200
) -> tuple[np.ndarray, np.ndarray]:

        assert self.index is not None
        assert self.item_ids is not None

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        queries = np.ascontiguousarray(
            queries.astype(np.float32)
        )

        faiss.normalize_L2(queries)

        scores, idx = self.index.search(
            queries, top_k
        )

        valid = (
            (idx >= 0)
            & (idx < len(self.item_ids))
        )

        mapped_ids = np.full(
            idx.shape,
            -1,
            dtype=np.int64,
        )

        mapped_ids[valid] = self.item_ids[idx[valid]]

        scores[~valid] = -np.inf

        return scores, mapped_ids

    def save(self, index_path: str | Path, ids_path: str | Path) -> None:
        assert self.index is not None
        faiss.write_index(self.index, str(index_path))
        np.save(str(ids_path), self.item_ids)

    @classmethod
    def load(cls, index_path: str | Path, ids_path: str | Path, nprobe: int = 64) -> "ANNIndex":
        index = faiss.read_index(str(index_path))
        index.nprobe = nprobe
        obj = cls(index.d, nprobe=nprobe)
        obj.index = index
        obj.item_ids = np.load(str(ids_path))
        return obj
