import pandas as pd
import pytest
from pyspark.sql import SparkSession
from recsys.data.spark_features import (
    historical_ratings,
    interaction_features,
    item_features,
    training_cutoff,
    user_features,
)
from recsys.utils.config import load_config


@pytest.fixture(scope="module")
def spark():
    session = (SparkSession.builder.master("local[2]").appName("features-test")
               .config("spark.ui.enabled", "false").config("spark.sql.shuffle.partitions", "2")
               .getOrCreate())
    yield session
    session.stop()


def test_historical_features_exclude_future_and_use_cutoff(spark):
    ratings = spark.createDataFrame(
        [(100, 501, 4.0, 86400), (100, 502, 2.0, 172800), (100, 501, 5.0, 300000),
         (200, 502, 5.0, 100000), (300, 503, 5.0, 300001)],
        ["userId", "movieId", "rating", "timestamp"])
    movies = spark.createDataFrame([(501, "A|B"), (502, "A"), (503, "B")], ["movieId", "genres"])
    history = historical_ratings(ratings, 259200)
    schema = load_config().features
    user_snapshot = user_features(history, 259200)
    assert set(user_snapshot.columns) == {"userId", *schema.user_features}
    users = {row.userId: row for row in user_snapshot.collect()}
    assert set(users) == {100, 200}
    assert users[100].user_activity_count == 2
    assert users[100].user_mean_rating == 3.0
    assert users[100].user_recency_days == 1.0
    item_snapshot = item_features(history, movies)
    assert set(item_snapshot.columns) == {"movieId", *schema.item_features}
    items = {row.movieId: row for row in item_snapshot.collect()}
    assert set(items) == {501, 502}
    assert items[501].item_popularity == 1
    assert items[501].genre_count == 2
    interaction_snapshot = interaction_features(history)
    assert set(interaction_snapshot.columns) == {"userId", "movieId", *schema.interaction_features}
    rows = interaction_snapshot.collect()
    assert len(rows) == 3
    assert max(row.timestamp for row in rows) == 172800
    assert next(row for row in rows if row.timestamp == 172800).days_since_last_interaction == 1.0


def test_training_cutoff_requires_temporal_separation(tmp_path):
    pd.DataFrame({"timestamp": [10, 20]}).to_parquet(tmp_path / "train.parquet")
    pd.DataFrame({"timestamp": [21, 30]}).to_parquet(tmp_path / "val.parquet")
    assert training_cutoff(tmp_path) == 20
    pd.DataFrame({"timestamp": [20]}).to_parquet(tmp_path / "val.parquet")
    with pytest.raises(ValueError, match="strictly"):
        training_cutoff(tmp_path)
