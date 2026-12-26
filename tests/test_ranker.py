import numpy as np
import pandas as pd
import pytest
import xgboost as xgb
from recsys.data.ranking_features import FEATURE_COLUMNS
from recsys.models.ranker import RankerConfig, XGBRanker, grouped_matrix
from recsys.training.train_ranker import grouped_frame, ranked_recommendations, split_query_groups


def test_group_disjoint_split_and_group_matrix_alignment():
    frame = pd.DataFrame({
        "userId_idx": np.repeat(np.arange(20), 2),
        "movieId_idx": np.tile([1, 2], 20),
        "retrieval_rank": np.tile([1, 2], 20),
        "label": np.tile([1, 0], 20),
    })
    for col in FEATURE_COLUMNS:
        frame[col] = frame.retrieval_rank
    shuffled = frame.sample(frac=1, random_state=3)
    splits = split_query_groups(shuffled, 42)
    assert splits == split_query_groups(frame, 42)
    sets = [set(users) for users in splits.values()]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert set.union(*sets) == set(range(20))
    ordered, features, y, sizes = grouped_frame(shuffled)
    assert sizes == [2] * 20
    np.testing.assert_array_equal(features[:, 0], np.tile([1, 2], 20))
    np.testing.assert_array_equal(y, np.tile([1, 0], 20))
    recs = ranked_recommendations(ordered, np.tile([0., 1.], 20))
    assert recs[0] == [2, 1]


@pytest.mark.parametrize("objective", ["rank:pairwise", "rank:ndcg"])
def test_best_iteration_prediction_and_roundtrip(tmp_path, objective):
    features = np.array([[0., 1.], [1., 0.], [0., 1.], [1., 0.]], dtype=np.float32)
    y = np.array([0, 1, 0, 1])
    model = XGBRanker(RankerConfig(objective=objective, num_boost_round=8,
                                  early_stopping_rounds=2, nthread=1)).fit(features, y, [2, 2], features, y, [2, 2])
    end = model.booster.best_iteration + 1
    expected = model.booster.predict(xgb.DMatrix(features), iteration_range=(0, end))
    np.testing.assert_array_equal(model.predict(features), expected)
    path = tmp_path / "ranker.json"
    model.save(path)
    np.testing.assert_array_equal(XGBRanker().load(path).predict(features), expected)
    with pytest.raises(FileExistsError):
        model.save(path)


def test_group_sizes_labels_and_objective_validation():
    features = np.ones((3, 2))
    y = np.array([1, 0, 1])
    with pytest.raises(ValueError, match="Group sizes"):
        grouped_matrix(features, y, [2])
    with pytest.raises(ValueError, match="binary"):
        grouped_matrix(features, np.array([0, 1, 2]), [3])
    with pytest.raises(ValueError, match="objective"):
        RankerConfig(objective="reg:squarederror").params()
