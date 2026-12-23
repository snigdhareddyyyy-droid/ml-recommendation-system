"""Export catalog and eligible validation embeddings without importing FAISS."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from recsys.evaluation.evaluate_two_tower import encode_items, load_two_tower_model
from recsys.evaluation.protocol import build_eval_sets
from recsys.retrieval.embedding_archive import EmbeddingArchive, fingerprint, validate_ids
from recsys.utils.config import load_config


def load_mapping(path: Path, expected_count: int) -> pd.Series:
    frame = pd.read_parquet(path)
    if list(frame.columns) != ["idx"] or len(frame) != expected_count:
        raise ValueError(f"Mapping does not match checkpoint: {path}")
    validate_ids(frame.index.to_numpy(), "original IDs")
    validate_ids(frame.idx.to_numpy(), "mapped IDs", expected_count)
    return frame.idx


def load_validation_sets(processed: Path, num_users: int, num_items: int):
    columns = ["userId_idx", "movieId_idx"]
    train = pd.read_parquet(processed / "train.parquet", columns=columns)
    val = pd.read_parquet(processed / "val.parquet", columns=columns)
    for frame in (train, val):
        for name, count in zip(columns, (num_users, num_items)):
            ids = frame[name].to_numpy()
            if not np.issubdtype(ids.dtype, np.integer) or (ids < 0).any() or (ids >= count).any():
                raise ValueError(f"Invalid interaction IDs: {name}")
    history = train[train.userId_idx.isin(val.userId_idx.unique())]
    seen, truth = build_eval_sets(history, val)
    if not truth:
        raise ValueError("No eligible validation users")
    return seen, truth


@torch.no_grad()
def export_embeddings(checkpoint: Path, processed: Path, output: Path, batch_size: int = 1024):
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    model = load_two_tower_model(checkpoint)
    num_users = model.user_tower.embedding.num_embeddings
    num_items = model.item_tower.embedding.num_embeddings
    paths = {
        "checkpoint": checkpoint,
        "user_map": processed / "user_map.parquet",
        "item_map": processed / "item_map.parquet",
        "train": processed / "train.parquet",
        "val": processed / "val.parquet",
    }
    load_mapping(paths["user_map"], num_users)
    load_mapping(paths["item_map"], num_items)
    _, truth = load_validation_sets(processed, num_users, num_items)
    users = np.array(sorted(truth), dtype=np.int64)
    user_vectors = torch.cat([
        model.user_embedding(batch) for batch in torch.from_numpy(users).split(batch_size)
    ]).numpy()
    archive = EmbeddingArchive(
        item_ids=np.arange(num_items, dtype=np.int64),
        item_vectors=encode_items(model, batch_size).numpy(),
        user_ids=users,
        user_vectors=user_vectors,
        num_users=num_users,
        fingerprints={name: fingerprint(path) for name, path in paths.items()},
    )
    archive.save(output)
    return archive


def main() -> None:
    cfg = load_config()
    artifacts = Path(cfg.paths.artifacts_dir)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=artifacts / "two_tower.pt")
    parser.add_argument("--processed-dir", type=Path, default=Path(cfg.paths.processed_dir))
    parser.add_argument("--output", type=Path, default=artifacts / "embeddings.npz")
    parser.add_argument("--batch-size", type=int, default=1024)
    args = parser.parse_args()
    archive = export_embeddings(args.checkpoint, args.processed_dir, args.output, args.batch_size)
    print(f"Exported {len(archive.item_ids)} items and {len(archive.user_ids)} validation users "
          f"with dimension {archive.dim} to {args.output}")


if __name__ == "__main__":
    main()
