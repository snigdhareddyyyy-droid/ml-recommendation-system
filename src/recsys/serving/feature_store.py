"""Online feature-store client for low-latency re-ranking features.

At serving time the ranker needs the same user/item features computed offline by
Spark. In production these are served from a key-value store (Redis/DynamoDB);
this module provides a thin interface plus an in-memory implementation backed by
the offline Parquet tables for local development and tests.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from recsys.data.ranking_features import FEATURE_COLUMNS, join_ranking_features


class FeatureStore(Protocol):
    def user(self, user_id: int) -> dict[str, float]: ...
    def items(self, item_ids: np.ndarray) -> pd.DataFrame: ...


class ParquetFeatureStore:
    """In-memory store loaded from the offline feature tables."""

    def __init__(self, features_dir: str | Path):
        d = Path(features_dir)
        self._users = pd.read_parquet(d / "user_features").set_index("userId", verify_integrity=True)
        self._items = pd.read_parquet(d / "item_features").set_index("movieId", verify_integrity=True)

    def user(self, user_id: int) -> dict[str, float]:
        if user_id not in self._users.index:
            return {}
        return self._users.loc[user_id].to_dict()

    def items(self, item_ids: np.ndarray) -> pd.DataFrame:
        return self._items.reindex(item_ids).fillna(0.0)

    def popularity(self, item_ids: np.ndarray) -> np.ndarray:
        scores = self._items["item_popularity"].reindex(item_ids).to_numpy(dtype=np.float32)
        if not np.isfinite(scores).all() or (scores < 0).any():
            raise ValueError("Catalog popularity features are missing or invalid")
        return scores

    def assemble(self, user_id: int, item_ids: np.ndarray, retrieval_scores: np.ndarray) -> np.ndarray:
        """Build the ranker feature matrix for a batch of candidates."""
        if len(item_ids) != len(retrieval_scores):
            raise ValueError("Item IDs and retrieval scores must have equal length")
        candidates = pd.DataFrame({
            "userId": user_id, "movieId": item_ids, "retrieval_score": retrieval_scores,
        })
        users = self._users.loc[self._users.index.intersection([user_id])].reset_index()
        items = self._items.loc[self._items.index.intersection(item_ids)].reset_index()
        frame = join_ranking_features(candidates, users, items, require_match=False)
        return frame[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
