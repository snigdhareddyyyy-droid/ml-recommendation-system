"""Portable, NumPy-only interface between model inference and ANN indexing."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np


FINGERPRINT_FIELDS = ("checkpoint", "user_map", "item_map", "train", "val")


def fingerprint(path: Path) -> str:
    digest = sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_ids(ids: np.ndarray, name: str, upper_bound: int | None = None) -> None:
    if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer) or not len(ids):
        raise ValueError(f"{name} must be a nonempty one-dimensional integer array")
    if (ids < 0).any() or (upper_bound is not None and (ids >= upper_bound).any()):
        raise ValueError(f"{name} contains an out-of-range ID")
    if len(np.unique(ids)) != len(ids):
        raise ValueError(f"{name} contains duplicate IDs")


def validate_vectors(vectors: np.ndarray, rows: int, dim: int, name: str) -> None:
    if vectors.dtype != np.float32 or vectors.shape != (rows, dim) or dim <= 0:
        raise ValueError(f"{name} must have shape ({rows}, {dim}) and dtype float32")
    if not np.isfinite(vectors).all():
        raise ValueError(f"{name} contains nonfinite values")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5, rtol=0):
        raise ValueError(f"{name} must contain unit-normalized vectors")


@dataclass(frozen=True)
class EmbeddingArchive:
    item_ids: np.ndarray
    item_vectors: np.ndarray
    user_ids: np.ndarray
    user_vectors: np.ndarray
    num_users: int
    fingerprints: dict[str, str]

    @property
    def dim(self) -> int:
        return self.item_vectors.shape[1]

    def validate(self) -> None:
        if self.num_users <= 0:
            raise ValueError("num_users must be positive")
        validate_ids(self.item_ids, "item_ids", len(self.item_ids))
        validate_ids(self.user_ids, "user_ids", self.num_users)
        if self.item_vectors.ndim != 2:
            raise ValueError("item_vectors must be two-dimensional")
        validate_vectors(self.item_vectors, len(self.item_ids), self.dim, "item_vectors")
        validate_vectors(self.user_vectors, len(self.user_ids), self.dim, "user_vectors")
        if set(self.fingerprints) != set(FINGERPRINT_FIELDS):
            raise ValueError("Required artifact fingerprints are missing")
        for value in self.fingerprints.values():
            if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError("Invalid SHA-256 fingerprint")

    def save(self, path: Path) -> None:
        self.validate()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as output:
            np.savez(
                output,
                version=np.int64(1),
                item_ids=self.item_ids,
                item_vectors=self.item_vectors,
                user_ids=self.user_ids,
                user_vectors=self.user_vectors,
                num_users=np.int64(self.num_users),
                **{f"{key}_sha256": value for key, value in self.fingerprints.items()},
            )

    @classmethod
    def load(cls, path: Path) -> "EmbeddingArchive":
        with np.load(path, allow_pickle=False) as data:
            if data["version"].item() != 1:
                raise ValueError("Unsupported embedding archive version")
            archive = cls(
                item_ids=data["item_ids"],
                item_vectors=data["item_vectors"],
                user_ids=data["user_ids"],
                user_vectors=data["user_vectors"],
                num_users=int(data["num_users"].item()),
                fingerprints={
                    key: str(data[f"{key}_sha256"].item()) for key in FINGERPRINT_FIELDS
                },
            )
        archive.validate()
        return archive
