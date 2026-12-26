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



def load_eval_sets(processed: Path, num_users: int, num_items: int, split: str):
    if split not in {"val", "test"}:
        raise ValueError("Evaluation split must be val or test")
    columns = ["userId_idx", "movieId_idx"]
    target = pd.read_parquet(processed / f"{split}.parquet", columns=columns)
    history = [pd.read_parquet(processed / "train.parquet", columns=columns)]
    if split == "test":
        history.append(pd.read_parquet(processed / "val.parquet", columns=columns))
    for frame in [*history, target]:
        for name, count in zip(columns, (num_users, num_items), strict=True):
            ids = frame[name].to_numpy()
            if not np.issubdtype(ids.dtype, np.integer) or (ids < 0).any() or (ids >= count).any():
                raise ValueError(f"Invalid interaction IDs: {name}")
    target_users = target.userId_idx.unique()
    relevant_history = pd.concat(
        [frame[frame.userId_idx.isin(target_users)] for frame in history], ignore_index=True)
    seen, truth = build_eval_sets(relevant_history, target)
    if not truth:
        raise ValueError("No eligible evaluation users")
    return seen, truth


def load_validation_sets(processed: Path, num_users: int, num_items: int):
    return load_eval_sets(processed, num_users, num_items, "val")
