from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest

from recsys.retrieval.ann_index import ANNIndex
from recsys.retrieval.embedding_archive import FINGERPRINT_FIELDS
from recsys.serving.feature_store import ParquetFeatureStore
from recsys.serving.recommender import Recommender
from recsys.serving.state import ServingState
from recsys.utils.config import DotDict


@pytest.fixture
def recommender(tmp_path):
    cfg = DotDict({"model": {"retrieval": {"top_k": 3}}})
    vectors = np.array([[1., 0.], [.8, .6], [0., 1.]], dtype=np.float32)
    state = ServingState(
        vectors[:1], np.array([0, 1]), np.array([0]), 3,
        {name: "a" * 64 for name in FINGERPRINT_FIELDS})
    state.validate()
    rec = Recommender(cfg)
    rec.state = state
    rec.user_map = {457: 0}
    rec.original_items = np.array([100, 200, 300])
    rec.index = ANNIndex(2, index_type="FlatIP").build(vectors, np.arange(3))
    rec.popular_items = np.array([300, 100, 200])
    rec.popular_scores = np.array([10., 8., 4.])
    pd.DataFrame({
        "userId": [457], "user_activity_count": [3], "user_mean_rating": [4.0],
        "user_rating_std": [1.], "user_recency_days": [2.],
    }).to_parquet(tmp_path / "user_features")
    pd.DataFrame({
        "movieId": [100, 200, 300], "item_popularity": [8, 4, 10],
        "item_mean_rating": [4., 3., 4.], "item_rating_count": [8, 4, 10],
        "genre_count": [2, 1, 2],
    }).to_parquet(tmp_path / "item_features")
    rec.features = ParquetFeatureStore(tmp_path)

    class Ranker:
        def predict(self, features):
            assert features[0, 0] == 3  # online user feature is populated
            return features[:, 4]  # item popularity

    rec.ranker = Ranker()
    return rec


def test_original_ids_seen_filter_and_ranker(recommender):
    assert recommender.known_user(457)
    assert not recommender.known_user(0)
    assert [item for item, _ in recommender.recommend(457, 2, "control")] == [200, 300]
    assert [item for item, _ in recommender.recommend(457, 2, "treatment")] == [300, 200]
    assert [item for item, _ in recommender.recommend(457, 2, "control", False)] == [100, 200]
    assert [item for item, _ in recommender.recommend(999, 2, "cold_start")] == [300, 100]
    assert [item for item, _ in recommender.recommend(999, 2, "treatment")] == [300, 100]


def test_serving_bounds_and_invalid_state(recommender, tmp_path):
    for user, k in [(-1, 1), (457, 0), (457, 4)]:
        with pytest.raises(ValueError):
            recommender.recommend(user, k, "control")
    with pytest.raises(ValueError):
        recommender.recommend(457, 1, "invalid")
    state = recommender.state
    path = tmp_path / "state.npz"
    state.save(path)
    assert ServingState.load(path).seen(0) == {0}
    with pytest.raises(ValueError):
        ServingState.load(path).seen(1)
    with pytest.raises(ValueError):
        replace(state, history_items=np.array([3])).validate()
    with pytest.raises(ValueError):
        replace(state, history_offsets=np.array([1, 1])).validate()
    with pytest.raises(FileExistsError):
        state.save(path)

def test_manifest_fingerprint_mismatch(tmp_path, monkeypatch):
    state = tmp_path / "state.npz"
    state.write_bytes(b"corrupt")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "version": 1, "paths": {"state": state.name},
        "state_sha256": "0" * 64, "history": "train+val",
    }))
    monkeypatch.setenv("RECSYS_SERVING_MANIFEST", str(manifest))
    cfg = DotDict({"model": {"retrieval": {"top_k": 3}}, "serving": {"manifest": str(manifest)}})
    with pytest.raises(ValueError, match="fingerprint"):
        Recommender(cfg).load()
