"""PyTorch datasets for retrieval training."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class InteractionDataset(Dataset):
    """Yields (user_idx, item_idx) positive pairs for in-batch softmax."""

    def __init__(self, parquet_path: str):
        frame = pd.read_parquet(parquet_path, columns=["userId_idx", "movieId_idx"])
        self.users = frame.userId_idx.to_numpy(dtype=np.int64)
        self.items = frame.movieId_idx.to_numpy(dtype=np.int64)

    def __len__(self) -> int:
        return len(self.users)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.tensor(self.users[idx], dtype=torch.long),
            torch.tensor(self.items[idx], dtype=torch.long),
        )


class BPRDataset(Dataset):
    """Triplet sampler (user, positive, negative) for the MF baseline."""

    def __init__(self, parquet_path: str, num_items: int, seed: int = 42):
        frame = pd.read_parquet(parquet_path, columns=["userId_idx", "movieId_idx"])
        self.users = frame.userId_idx.to_numpy(dtype=np.int64)
        self.items = frame.movieId_idx.to_numpy(dtype=np.int64)
        self.num_items = num_items
        self._rng = np.random.default_rng(seed)
        self._seen = frame.groupby("userId_idx").movieId_idx.agg(set).to_dict()
        if num_items <= 0:
            raise ValueError("num_items must be positive")

        eligible_users = {
            user
            for user, seen_items in self._seen.items()
            if len(seen_items) < num_items
        }

        mask = np.isin(
            self.users, list(eligible_users)
        )

        self.users = self.users[mask]
        self.items = self.items[mask]

        if len(self.users) == 0:
            raise ValueError("No valid BPR triplets available")

    def __len__(self) -> int:
        return len(self.users)

    def __getitem__(self, idx: int):
        u = int(self.users[idx])
        pos = int(self.items[idx])
        neg = int(self._rng.integers(self.num_items))
        while neg in self._seen.get(u, ()):  # rejection sampling
            neg = int(self._rng.integers(self.num_items))
        return (
            torch.tensor(u, dtype=torch.long),
            torch.tensor(pos, dtype=torch.long),
            torch.tensor(neg, dtype=torch.long),
        )
