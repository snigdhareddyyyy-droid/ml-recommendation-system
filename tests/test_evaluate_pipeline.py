import pandas as pd
import pytest

from recsys.evaluation.evaluate import compare_recommendations
from recsys.evaluation.protocol import load_eval_sets


def test_identical_cohorts_and_seen_item_validation():
    truth = {0: {2, 3}, 1: {1}}
    seen = {0: {0}, 1: {2}}
    valid = {0: [2, 1], 1: [1, 0]}
    result = compare_recommendations({"mf": valid, "ranker": valid}, seen, truth, [1], 4)
    assert result["mf"] == result["ranker"]
    assert result["mf"]["recall@1"] == .75
    with pytest.raises(ValueError, match="cohort"):
        compare_recommendations({"mf": {0: [2]}}, seen, truth, [1], 4)
    for invalid in ([0, 1], [2, 2], [-1, 2], [4, 2]):
        with pytest.raises(ValueError, match="invalid recommendations"):
            compare_recommendations({"mf": {0: invalid, 1: [1]}}, seen, truth, [1], 4)


def test_test_protocol_excludes_training_and_validation_history(tmp_path):
    columns = ["userId_idx", "movieId_idx"]
    pd.DataFrame([(0, 0), (1, 1)], columns=columns).to_parquet(tmp_path / "train.parquet")
    pd.DataFrame([(0, 1), (1, 1)], columns=columns).to_parquet(tmp_path / "val.parquet")
    pd.DataFrame([(0, 0), (0, 1), (0, 2), (1, 1)], columns=columns).to_parquet(tmp_path / "test.parquet")
    seen, truth = load_eval_sets(tmp_path, 2, 3, "val")
    assert truth == {0: {1}}
    assert seen[0] == {0}
    seen, truth = load_eval_sets(tmp_path, 2, 3, "test")
    assert truth == {0: {2}}
    assert seen[0] == {0, 1}
