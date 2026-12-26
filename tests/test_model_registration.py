import numpy as np
import xgboost as xgb
from recsys.models.ranker import RankerConfig, XGBRanker
from recsys.serving.register_models import inference_booster


def test_registry_booster_matches_best_iteration():
    features = np.array([[0.], [1.], [0.], [1.]], dtype=np.float32)
    y = np.array([0, 1, 0, 1])
    ranker = XGBRanker(RankerConfig(num_boost_round=8, early_stopping_rounds=2, nthread=1))
    ranker.fit(features, y, [2, 2], features, y, [2, 2])
    model = inference_booster(ranker.booster)
    assert model.num_boosted_rounds() == ranker.booster.best_iteration + 1
    np.testing.assert_allclose(model.predict(xgb.DMatrix(features, nthread=1)), ranker.predict(features))
