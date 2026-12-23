from pathlib import Path

import numpy as np
import pandas as pd


def group_interactions(
    frame: pd.DataFrame
) -> dict[int, set[int]]:

    return {
        int(user): set(map(int, items))
        for user, items in frame.groupby(
            "userId_idx"
        ).movieId_idx
    }


def build_eval_sets(
    history: pd.DataFrame,
    target: pd.DataFrame,
):
    seen = group_interactions(history)

    truth = group_interactions(target)

    # Remove previously observed positives
    truth = {
        user: items - seen.get(user, set())
        for user, items in truth.items()
    }

    # Keep users with at least one eligible target
    truth = {
        user: items
        for user, items in truth.items()
        if items
    }

    return seen, truth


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
