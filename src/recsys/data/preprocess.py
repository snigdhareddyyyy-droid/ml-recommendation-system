"""Preprocess raw MovieLens ratings into model-ready interactions.

Steps:
  1. Binarize ratings into implicit positives using ``rating_threshold``.
  2. Filter sparse users/items (k-core style) to stabilize embeddings.
  3. Contiguously re-index user/item ids (required for embedding tables).
  4. Temporal train/val/test split using the most recent interactions as test.

Outputs Parquet partitions under ``data/processed`` plus the id-mapping tables.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from recsys.utils.config import load_config
from recsys.utils.logging import get_logger

log = get_logger(__name__)


def _kcore_filter(df: pd.DataFrame, min_user: int, min_item: int) -> pd.DataFrame:
    prev = -1
    while len(df) != prev:
        prev = len(df)
        uc = df.groupby("userId").size()
        df = df[df.userId.isin(uc[uc >= min_user].index)]
        ic = df.groupby("movieId").size()
        df = df[df.movieId.isin(ic[ic >= min_item].index)]
    return df


def _reindex(df: pd.DataFrame, col: str) -> tuple[pd.DataFrame, dict[int, int]]:
    uniques = np.sort(df[col].unique())
    mapping = {int(v): i for i, v in enumerate(uniques)}
    df[f"{col}_idx"] = df[col].map(mapping).astype(np.int64)
    return df, mapping


def temporal_split(df: pd.DataFrame, holdout_days: int) -> dict[str, pd.DataFrame]:
    cutoff = df.timestamp.max() - holdout_days * 86400
    test = df[df.timestamp > cutoff]
    train_full = df[df.timestamp <= cutoff]
    val_cut = train_full.timestamp.max() - holdout_days * 86400
    val = train_full[train_full.timestamp > val_cut]
    train = train_full[train_full.timestamp <= val_cut]
    return {"train": train, "val": val, "test": test}

def prepare_interactions(
    ratings: pd.DataFrame,
    rating_threshold: float,
    min_user: int,
    min_item: int,
    holdout_days: int,
):
    # 1. Keep positive interactions
    ratings = ratings[
        ratings.rating >= rating_threshold
    ].copy()

    # 2. Split chronologically
    splits = temporal_split(
        ratings, holdout_days
    )

    # 3. Apply k-core filtering only to training
    train = _kcore_filter(
        splits["train"], min_user, min_item
    ).copy()

    if train.empty:
        raise ValueError(
            "No training interactions remain after filtering"
        )

    # 4. Learn ID mappings only from training
    train, user_map = _reindex(train, "userId")
    train, item_map = _reindex(train, "movieId")

    splits["train"] = train

    # 5. Transform validation and test using
    #    the existing training mappings
    for name in ("val", "test"):
        frame = splits[name]
        original_count = len(frame)

        frame = frame[
            frame.userId.isin(user_map)
            & frame.movieId.isin(item_map)
        ].copy()

        frame["userId_idx"] = (
            frame.userId.map(user_map).astype(np.int64)
        )

        frame["movieId_idx"] = (
            frame.movieId.map(item_map).astype(np.int64)
        )

        log.info(
            "%s: retained %d/%d interactions; excluded %d",
            name,
            len(frame),
            original_count,
            original_count - len(frame),
        )

        splits[name] = frame

    return splits, user_map, item_map


def main() -> None:
    cfg = load_config()
    raw = Path(cfg.paths.raw_dir) / "ml-25m"
    out = Path(cfg.paths.processed_dir)
    out.mkdir(parents=True, exist_ok=True)

    log.info("Loading ratings")
    ratings = pd.read_csv(raw / "ratings.csv")

    splits, user_map, item_map = prepare_interactions(
        ratings,
        rating_threshold=cfg.data.rating_threshold,
        min_user=cfg.data.min_user_interactions,
        min_item=cfg.data.min_item_interactions,
        holdout_days=cfg.data.test_holdout_days,
    )

    splits = temporal_split(ratings, cfg.data.test_holdout_days)
    for name, frame in splits.items():
        frame.to_parquet(out / f"{name}.parquet", index=False)
        log.info("%s: %d rows", name, len(frame))

    pd.Series(user_map).to_frame("idx").to_parquet(out / "user_map.parquet")
    pd.Series(item_map).to_frame("idx").to_parquet(out / "item_map.parquet")
    log.info("Wrote processed splits and id maps to %s", out)


if __name__ == "__main__":
    main()
