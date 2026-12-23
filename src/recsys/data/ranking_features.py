"""Single feature contract for offline candidate joins and online scoring."""

import numpy as np
import pandas as pd


USER_FEATURE_COLUMNS = [
    "user_activity_count", "user_mean_rating", "user_rating_std", "user_recency_days",
]
ITEM_FEATURE_COLUMNS = [
    "item_popularity", "item_mean_rating", "item_rating_count", "genre_count",
]
FEATURE_COLUMNS = USER_FEATURE_COLUMNS + ITEM_FEATURE_COLUMNS + ["retrieval_score"]


def join_ranking_features(candidates: pd.DataFrame, users: pd.DataFrame, items: pd.DataFrame,
                          *, require_match: bool = True) -> pd.DataFrame:
    """Join original MovieLens IDs without dropping or multiplying candidates."""
    frame = candidates.merge(
        users[["userId"] + USER_FEATURE_COLUMNS], on="userId", how="left",
        validate="many_to_one", sort=False, indicator="_user_match",
    ).merge(
        items[["movieId"] + ITEM_FEATURE_COLUMNS], on="movieId", how="left",
        validate="many_to_one", sort=False, indicator="_item_match",
    )
    if require_match and ((frame._user_match != "both").any() or (frame._item_match != "both").any()):
        raise ValueError("Candidate IDs are missing from historical feature tables")
    frame = frame.drop(columns=["_user_match", "_item_match"])
    frame[USER_FEATURE_COLUMNS + ITEM_FEATURE_COLUMNS] = frame[
        USER_FEATURE_COLUMNS + ITEM_FEATURE_COLUMNS
    ].fillna(0.0)
    matrix = frame[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    if not np.isfinite(matrix).all():
        raise ValueError("Ranker features must be finite")
    return frame
