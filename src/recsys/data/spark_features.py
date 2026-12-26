"""Compute leakage-safe MovieLens feature snapshots using Spark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as sf
from pyspark.sql.window import Window

from recsys.retrieval.embedding_archive import fingerprint
from recsys.utils.config import load_config
from recsys.utils.logging import get_logger

log = get_logger(__name__)


def build_spark(cfg, master=None, shuffle_partitions=None) -> SparkSession:
    sc = cfg.features.spark
    return (
        SparkSession.builder.appName("recsys-feature-engineering")
        .master(master or sc["master"])
        .config("spark.sql.shuffle.partitions", shuffle_partitions or sc["shuffle_partitions"])
        .config("spark.executor.memory", sc["executor_memory"])
        .config("spark.driver.memory", sc["driver_memory"])
        .getOrCreate()
    )


def training_cutoff(processed: Path) -> int:
    """Use the final known training timestamp and verify validation is later."""
    import pyarrow.compute as pc

    train = pq.read_table(processed / "train.parquet", columns=["timestamp"])["timestamp"]
    val = pq.read_table(processed / "val.parquet", columns=["timestamp"])["timestamp"]
    cutoff = pc.max(train).as_py()
    first_label = pc.min(val).as_py()
    if cutoff is None or first_label is None or cutoff >= first_label:
        raise ValueError("Training timestamps must strictly precede validation")
    return int(cutoff)


def historical_ratings(ratings: DataFrame, cutoff: int) -> DataFrame:
    if not isinstance(cutoff, int) or cutoff <= 0:
        raise ValueError("cutoff must be a positive Unix timestamp")
    return ratings.filter(sf.col("timestamp") <= cutoff)


def user_features(history: DataFrame, cutoff: int) -> DataFrame:
    return history.groupBy("userId").agg(
        sf.count("*").alias("user_activity_count"),
        sf.avg("rating").alias("user_mean_rating"),
        sf.stddev("rating").alias("user_rating_std"),
        ((sf.lit(cutoff) - sf.max("timestamp")) / 86400).alias("user_recency_days"),
        sf.approx_count_distinct("movieId").alias("user_unique_items"),
    )


def item_features(history: DataFrame, movies: DataFrame) -> DataFrame:
    stats = history.groupBy("movieId").agg(
        sf.count("*").alias("item_popularity"),
        sf.avg("rating").alias("item_mean_rating"),
        sf.count("rating").alias("item_rating_count"),
    )
    genres = movies.withColumn("genre_count", sf.size(sf.split("genres", "\\|")))
    return stats.join(genres.select("movieId", "genre_count"), "movieId", "left")


def interaction_features(history: DataFrame) -> DataFrame:
    window = Window.partitionBy("userId").orderBy("timestamp", "movieId")
    return history.withColumn(
        "days_since_last_interaction",
        (sf.col("timestamp") - sf.lag("timestamp").over(window)) / 86400,
    ).na.fill({"days_since_last_interaction": 0.0})


def main() -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=Path(cfg.paths.processed_dir))
    parser.add_argument("--raw-dir", type=Path, default=Path(cfg.paths.raw_dir) / "ml-25m")
    parser.add_argument("--output-dir", type=Path, default=Path(cfg.paths.features_dir))
    parser.add_argument("--master")
    parser.add_argument("--shuffle-partitions", type=int)
    args = parser.parse_args()
    cutoff = training_cutoff(args.processed_dir)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    spark = build_spark(cfg, args.master, args.shuffle_partitions)
    try:
        ratings_path = args.raw_dir / "ratings.csv"
        movies_path = args.raw_dir / "movies.csv"
        ratings = spark.read.csv(
            str(ratings_path), header=True, mode="FAILFAST",
            schema="userId LONG, movieId LONG, rating DOUBLE, timestamp LONG",
        )
        movies = spark.read.csv(
            str(movies_path), header=True, mode="FAILFAST",
            schema="movieId LONG, title STRING, genres STRING",
        )
        history = historical_ratings(ratings, cutoff).cache()
        historical_count = history.count()
        if not historical_count:
            raise ValueError("No historical raw ratings at training cutoff")
        user_features(history, cutoff).write.mode("errorifexists").parquet(
            str(args.output_dir / "user_features"))
        item_features(history, movies).write.mode("errorifexists").parquet(
            str(args.output_dir / "item_features"))
        interaction_features(history).write.mode("errorifexists").parquet(
            str(args.output_dir / "interaction_features"))
        metadata = {
            "version": 1,
            "history_cutoff": cutoff,
            "historical_ratings": historical_count,
            "source_fingerprints": {
                **{name: fingerprint(args.processed_dir / f"{name}.parquet")
                   for name in ("train", "val", "user_map", "item_map")},
                "ratings": fingerprint(ratings_path),
                "movies": fingerprint(movies_path),
            },
        }
        with (args.output_dir / "metadata.json").open("x") as output:
            json.dump(metadata, output, indent=2)
        log.info("Historical feature snapshot written to %s", args.output_dir)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
