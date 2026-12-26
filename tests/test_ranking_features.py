import numpy as np
import pandas as pd
import pytest

from recsys.data.ranking_features import FEATURE_COLUMNS, join_ranking_features
from recsys.serving.feature_store import ParquetFeatureStore


def test_feature_join_and_online_parity(tmp_path):
    users = pd.DataFrame({
        "userId": [100], "user_activity_count": [3], "user_mean_rating": [4.5],
        "user_rating_std": [np.nan], "user_recency_days": [2.0],
    })
    items = pd.DataFrame({
        "movieId": [501, 502], "item_popularity": [4, 8], "item_mean_rating": [3.5, 4.0],
        "item_rating_count": [4, 8], "genre_count": [2, 1],
    })
    candidates = pd.DataFrame({
        "userId": [100, 100], "movieId": [502, 501], "retrieval_score": [.8, .7], "label": [0, 1],
    })
    users.to_parquet(tmp_path / "user_features")
    items.to_parquet(tmp_path / "item_features")
    offline = join_ranking_features(candidates, users, items)
    assert offline.movieId.tolist() == [502, 501]
    assert offline.label.tolist() == [0, 1]
    assert offline.user_rating_std.tolist() == [0, 0]
    online = ParquetFeatureStore(tmp_path).assemble(
        100, candidates.movieId.to_numpy(), candidates.retrieval_score.to_numpy())
    np.testing.assert_array_equal(online, offline[FEATURE_COLUMNS].to_numpy(np.float32))
    missing = ParquetFeatureStore(tmp_path).assemble(999, np.array([9999, 502]), np.array([.8, .7]))
    np.testing.assert_array_equal(missing[:, :4], np.zeros((2, 4), dtype=np.float32))
    np.testing.assert_array_equal(missing[0, 4:-1], np.zeros(4, dtype=np.float32))
    with pytest.raises(ValueError, match="missing"):
        join_ranking_features(candidates.assign(userId=0), users, items)
    with pytest.raises(pd.errors.MergeError):
        join_ranking_features(candidates, pd.concat([users, users]), items)
