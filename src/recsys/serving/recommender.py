"""Two-stage online recommender: ANN retrieval -> XGBoost re-ranking.

Loaded once at service startup. The ``control`` arm returns the retrieval order
directly; the ``treatment`` arm applies the XGBoost ranker on top, which is the
arm under offline/online A/B evaluation.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from recsys.models.ranker import XGBRanker
from recsys.models.two_tower import TwoTower
from recsys.retrieval.ann_index import ANNIndex
from recsys.training.train_ranker import FEATURE_COLUMNS
from recsys.utils.logging import get_logger

log = get_logger(__name__)


class Recommender:
    def __init__(self, cfg):
        self.cfg = cfg
        self.model: TwoTower | None = None
        self.index: ANNIndex | None = None
        self.ranker: XGBRanker | None = None
        self.top_k = cfg.model["retrieval"]["top_k"]

    # ------------------------------------------------------------------ load
    def load(self) -> "Recommender":
        artifacts = Path(self.cfg.paths.artifacts_dir)
        ckpt = torch.load(artifacts / "two_tower.pt", map_location="cpu")
        tt = ckpt["config"]
        self.model = TwoTower(
            ckpt["num_users"], ckpt["num_items"], embedding_dim=tt["embedding_dim"],
            user_hidden=tt["user_hidden"], item_hidden=tt["item_hidden"],
            dropout=tt["dropout"], temperature=tt["temperature"],
        )
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.index = ANNIndex.load(
            self.cfg.paths.index_path, self.cfg.paths.item_map_path,
            nprobe=self.cfg.model["retrieval"]["nprobe"],
        )
        ranker_path = artifacts / "xgb_ranker.json"
        if ranker_path.exists():
            self.ranker = XGBRanker().load(ranker_path)
        log.info("Recommender loaded (ranker=%s)", self.ranker is not None)
        return self

    # --------------------------------------------------------------- predict
    def retrieve(self, user_id: int) -> tuple[np.ndarray, np.ndarray]:
        assert self.model is not None and self.index is not None
        with torch.no_grad():
            uemb = self.model.user_embedding(torch.tensor([user_id])).numpy()
        scores, items = self.index.search(
            uemb, top_k=self.top_k
        )

        valid = items[0] >= 0

        return items[0][valid], scores[0][valid]

    def _rank_features(self, items: np.ndarray, retrieval_scores: np.ndarray) -> np.ndarray:
        """Assemble a minimal feature matrix for online re-ranking.

        In production these are read from a low-latency feature store; here we
        fall back to retrieval score + zero-filled columns so the pipeline runs
        end to end without the offline feature tables.
        """
        n = len(items)
        feats = np.zeros((n, len(FEATURE_COLUMNS)), dtype=np.float32)
        feats[:, FEATURE_COLUMNS.index("retrieval_score")] = retrieval_scores
        return feats

    def recommend(self, user_id: int, k: int, variant: str) -> list[tuple[int, float]]:
        items, scores = self.retrieve(user_id)
        if variant == "treatment" and self.ranker is not None:
            feats = self._rank_features(items, scores)
            scores = self.ranker.predict(feats)
        order = np.argsort(-scores)[:k]
        return [(int(items[i]), float(scores[i])) for i in order]
