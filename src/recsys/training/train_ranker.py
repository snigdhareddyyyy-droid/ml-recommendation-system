"""Train the XGBoost re-ranker on retrieved candidates + Spark features.

For each (user, candidate) pair we assemble a feature vector from the user and
item feature tables produced by the Spark job, label positives from the held-out
interactions, and fit a grouped pairwise ranker optimizing NDCG@10.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from recsys.data.ranking_features import FEATURE_COLUMNS, join_ranking_features
from recsys.models.ranker import RankerConfig, XGBRanker
from recsys.training.mlflow_utils import log_metrics, log_params, mlflow_run, register_model
from recsys.utils.config import load_config
from recsys.utils.logging import get_logger
from recsys.utils.seed import set_seed

log = get_logger(__name__)

def _load_training_frame(cfg) -> pd.DataFrame:
    """Join candidate pairs with user/item features.

    ``candidates.parquet`` is produced by ``recsys.retrieval.generate_candidates``
    and holds (userId, movieId, retrieval_score, label, group) rows.
    """
    feat = Path(cfg.paths.features_dir)
    cand = pd.read_parquet(Path(cfg.paths.processed_dir) / "candidates.parquet")
    uf = pd.read_parquet(feat / "user_features")
    itf = pd.read_parquet(feat / "item_features")
    return join_ranking_features(cand, uf, itf).sort_values("userId")


def _grouped(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[int]]:
    X = df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y = df["label"].to_numpy(dtype=np.int32)
    group = df.groupby("userId").size().tolist()
    return X, y, group


def train() -> None:
    cfg = load_config()
    set_seed(cfg.seed)
    rc = cfg.model["ranker"]

    df = _load_training_frame(cfg)
    split = int(len(df) * 0.9)
    train_df, val_df = df.iloc[:split], df.iloc[split:]
    Xtr, ytr, gtr = _grouped(train_df)
    Xva, yva, gva = _grouped(val_df)

    config = RankerConfig(
        objective=rc["objective"], eval_metric=rc["eval_metric"], max_depth=rc["max_depth"],
        eta=rc["eta"], subsample=rc["subsample"], colsample_bytree=rc["colsample_bytree"],
        num_boost_round=rc["num_boost_round"], early_stopping_rounds=rc["early_stopping_rounds"],
    )
    ranker = XGBRanker(config)

    artifacts = Path(cfg.paths.artifacts_dir)
    artifacts.mkdir(parents=True, exist_ok=True)
    model_path = artifacts / "xgb_ranker.json"

    with mlflow_run(cfg.mlflow.tracking_uri, cfg.mlflow.experiment, "xgb_ranker"):
        log_params(config.params())
        ranker.fit(Xtr, ytr, gtr, Xva, yva, gva)
        best = ranker.booster.best_score if ranker.booster else 0.0
        log.info("Best validation %s = %.4f", rc["eval_metric"], best)
        log_metrics({"val_ndcg@10": float(best)})
        ranker.save(model_path)
        register_model(str(model_path), "xgb_ranker", cfg.mlflow.registered_ranker_model)
    log.info("Saved ranker to %s", model_path)


if __name__ == "__main__":
    train()
