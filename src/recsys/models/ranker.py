"""Grouped learning-to-rank wrapper for reproducible XGBoost inference."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import xgboost as xgb


@dataclass
class RankerConfig:
    objective: str = "rank:pairwise"
    eval_metric: str = "ndcg@10-"
    max_depth: int = 8
    eta: float = 0.1
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    num_boost_round: int = 400
    early_stopping_rounds: int = 30
    seed: int = 42
    nthread: int = 4
    extra: dict = field(default_factory=dict)

    def params(self) -> dict:
        if self.objective not in {"rank:pairwise", "rank:ndcg"}:
            raise ValueError("Unsupported ranking objective")
        if self.num_boost_round <= 0 or self.early_stopping_rounds < 0 or self.nthread <= 0:
            raise ValueError("Invalid boosting rounds, early stopping rounds or thread count")
        return {
            **self.extra,
            "objective": self.objective,
            "eval_metric": self.eval_metric,
            "max_depth": self.max_depth,
            "eta": self.eta,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "tree_method": "hist",
            "seed": self.seed,
            "nthread": self.nthread,
        }


def grouped_matrix(X: np.ndarray, y: np.ndarray, group: list[int], nthread: int = 4) -> xgb.DMatrix:
    if X.ndim != 2 or not len(X) or not np.isfinite(X).all():
        raise ValueError("Training features must be a nonempty finite matrix")
    if y.shape != (len(X),) or not np.isin(y, [0, 1]).all():
        raise ValueError("Ranking labels must be binary and align with features")
    sizes = np.asarray(group)
    if (sizes.ndim != 1 or not np.issubdtype(sizes.dtype, np.integer)
            or (sizes <= 0).any() or sizes.sum() != len(X)):
        raise ValueError("Group sizes must be positive integers summing to the number of rows")
    matrix = xgb.DMatrix(X, label=y, nthread=nthread)
    matrix.set_group(sizes)
    return matrix


class XGBRanker:
    def __init__(self, config: RankerConfig | None = None):
        self.config = config or RankerConfig()
        self.booster: xgb.Booster | None = None

    def fit(self, X, y, group, X_val=None, y_val=None, group_val=None) -> "XGBRanker":
        params = self.config.params()
        dtrain = grouped_matrix(X, y, group, self.config.nthread)
        evals = [(dtrain, "train")]
        supplied = [value is not None for value in (X_val, y_val, group_val)]
        if any(supplied):
            if not all(supplied):
                raise ValueError("Validation features, labels and groups must be provided together")
            if X_val.shape[1] != X.shape[1]:
                raise ValueError("Training and validation feature counts differ")
            evals.append((grouped_matrix(X_val, y_val, group_val, self.config.nthread), "val"))
        self.booster = xgb.train(
            params, dtrain, num_boost_round=self.config.num_boost_round, evals=evals,
            early_stopping_rounds=(self.config.early_stopping_rounds or None) if all(supplied) else None,
            verbose_eval=False,
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.booster is None:
            raise RuntimeError("Ranker is not trained")
        if X.ndim != 2 or X.shape[1] != self.booster.num_features() or not np.isfinite(X).all():
            raise ValueError("Invalid ranker prediction features")
        if not len(X):
            return np.empty(0, dtype=np.float32)
        best = self.booster.attr("best_iteration")
        end = int(best) + 1 if best is not None else self.booster.num_boosted_rounds()
        return self.booster.predict(xgb.DMatrix(X, nthread=self.config.nthread), iteration_range=(0, end))

    def save(self, path: str | Path) -> None:
        if self.booster is None:
            raise RuntimeError("Ranker is not trained")
        with Path(path).open("xb") as output:
            output.write(self.booster.save_raw(raw_format="json"))

    def load(self, path: str | Path) -> "XGBRanker":
        self.booster = xgb.Booster()
        self.booster.load_model(str(path))
        self.booster.set_param({"nthread": self.config.nthread})
        return self
