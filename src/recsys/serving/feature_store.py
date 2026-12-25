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

from recsys.data.ranking_features import FEATURE_COLUMNS, ITEM_FEATURE_COLUMNS, USER_FEATURE_COLUMNS


class FeatureStore(Protocol):
    def user(self, user_id: int) -> dict[str, float]: ...
    def items(self, item_ids: np.ndarray) -> pd.DataFrame: ...


class ParquetFeatureStore:
    """In-memory store loaded from the offline feature tables."""

    def __init__(self, features_dir: str | Path):
        d = Path(features_dir)
        self._users = pd.read_parquet(d / "user_features").set_index("userId", verify_integrity=True)
        self._items = pd.read_parquet(d / "item_features").set_index("movieId", verify_integrity=True)
        self._user_values = self._users[USER_FEATURE_COLUMNS].fillna(0).to_numpy(dtype=np.float32)
        self._item_values = self._items[ITEM_FEATURE_COLUMNS].fillna(0).to_numpy(dtype=np.float32)
        if not np.isfinite(self._user_values).all() or not np.isfinite(self._item_values).all():
            raise ValueError("Feature snapshot must contain finite ranker inputs")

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
        if item_ids.ndim != 1 or retrieval_scores.shape != item_ids.shape:
            raise ValueError("Item IDs and retrieval scores must be aligned vectors")
        values = np.zeros((len(item_ids), len(FEATURE_COLUMNS)), dtype=np.float32)
        user_columns = len(USER_FEATURE_COLUMNS)
        user_position = self._users.index.get_indexer([user_id])[0]
        if user_position >= 0:
            values[:, :user_columns] = self._user_values[user_position]
        item_positions = self._items.index.get_indexer(item_ids)
        present = item_positions >= 0
        values[present, user_columns:-1] = self._item_values[item_positions[present]]
        values[:, -1] = retrieval_scores
        if not np.isfinite(values[:, -1]).all():
            raise ValueError("Expected finite retrieval scores")
        return values
