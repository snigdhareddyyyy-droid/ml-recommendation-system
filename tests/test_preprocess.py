import pandas as pd

from recsys.data.preprocess import prepare_interactions


def test_preprocessing_uses_only_training_entities():
    day = 86400

    ratings = pd.DataFrame(
        [
            # Training interactions
            (10, 100, 5.0, 1 * day),
            (10, 200, 5.0, 2 * day),
            (20, 200, 5.0, 3 * day),
            (20, 300, 5.0, 4 * day),
            (30, 300, 5.0, 5 * day),
            (30, 100, 5.0, 6 * day),

            # Sparse training user and item
            (40, 100, 5.0, 7 * day),
            (10, 400, 5.0, 8 * day),

            # Validation interactions
            (10, 300, 5.0, 80 * day),
            (40, 200, 5.0, 80 * day),
            (20, 400, 5.0, 80 * day),

            # Test interactions
            (20, 100, 5.0, 100 * day),
            (30, 400, 5.0, 100 * day),
            (50, 100, 5.0, 100 * day),
        ],
        columns=[
            "userId",
            "movieId",
            "rating",
            "timestamp"
        ]
    )

    splits, user_map, item_map = prepare_interactions(
        ratings,
        rating_threshold=4.0,
        min_user=2,
        min_item=2,
        holdout_days=20,
    )

    assert user_map == {
        10: 0,
        20: 1,
        30: 2
    }

    assert item_map == {
        100: 0,
        200: 1,
        300: 2
    }

    assert len(splits["train"]) == 6
    assert len(splits["val"]) == 1
    assert len(splits["test"]) == 1