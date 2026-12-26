"""Validated NumPy serving state for static ID-only towers and seen histories."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from recsys.retrieval.embedding_archive import FINGERPRINT_FIELDS, validate_vectors


@dataclass(frozen=True)
class ServingState:
    user_vectors: np.ndarray
    history_offsets: np.ndarray
    history_items: np.ndarray
    num_items: int
    fingerprints: dict[str, str]

    @property
    def num_users(self) -> int:
        return len(self.user_vectors)

    def validate(self):
        if self.user_vectors.ndim != 2 or self.num_users <= 0 or self.num_items <= 0:
            raise ValueError("Invalid serving entity counts or vector shape")
        validate_vectors(self.user_vectors, self.num_users, self.user_vectors.shape[1], "user_vectors")
        offsets, items = self.history_offsets, self.history_items
        if (offsets.shape != (self.num_users + 1,) or not np.issubdtype(offsets.dtype, np.integer)
                or offsets[0] != 0 or offsets[-1] != len(items) or (offsets[1:] < offsets[:-1]).any()):
            raise ValueError("Invalid serving history offsets")
        if (items.ndim != 1 or not np.issubdtype(items.dtype, np.integer)
                or (items < 0).any() or (items >= self.num_items).any()):
            raise ValueError("Invalid serving history item IDs")
        if set(self.fingerprints) != set(FINGERPRINT_FIELDS):
            raise ValueError("Required serving source fingerprints missing")

    def seen(self, mapped_user: int) -> set[int]:
        if not 0 <= mapped_user < self.num_users:
            raise ValueError("Mapped user ID is out of range")
        start, end = self.history_offsets[mapped_user:mapped_user + 2]
        return set(self.history_items[start:end].tolist())

    def save(self, path: Path):
        self.validate()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as output:
            np.savez(output, version=1, user_vectors=self.user_vectors,
                     history_offsets=self.history_offsets, history_items=self.history_items,
                     num_items=self.num_items, **self.fingerprints)

    @classmethod
    def load(cls, path: Path):
        with np.load(path, allow_pickle=False) as data:
            if data["version"].item() != 1:
                raise ValueError("Unsupported serving-state version")
            state = cls(data["user_vectors"], data["history_offsets"], data["history_items"],
                        int(data["num_items"].item()),
                        {name: str(data[name].item()) for name in FINGERPRINT_FIELDS})
        state.validate()
        return state
