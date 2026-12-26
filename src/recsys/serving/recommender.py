"""Two-stage recommender on verified, static inference artifacts."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from recsys.data.id_mapping import load_mapping, original_ids_by_index
from recsys.models.ranker import RankerConfig, XGBRanker
from recsys.models.ranker_artifacts import verify_ranker_bundle
from recsys.retrieval.ann_index import ANNIndex, positive_int
from recsys.retrieval.embedding_archive import fingerprint
from recsys.retrieval.search import search_unseen
from recsys.serving.feature_store import ParquetFeatureStore
from recsys.serving.state import ServingState
from recsys.utils.logging import get_logger

log = get_logger(__name__)


class Recommender:
    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.state: ServingState | None = None
        self.index: ANNIndex | None = None
        self.ranker: XGBRanker | None = None
        self.features: ParquetFeatureStore | None = None
        self.top_k = positive_int(cfg.model["retrieval"]["top_k"], "top_k")

    def load(self, manifest_path: Path | None = None) -> Recommender:
        manifest_path = manifest_path or Path(os.getenv("RECSYS_SERVING_MANIFEST", self.cfg.serving.manifest))
        manifest = json.loads(manifest_path.read_text())
        if manifest["version"] != 1 or manifest["history"] != "train+val":
            raise ValueError("Unsupported serving manifest")
        paths = {name: manifest_path.parent / path for name, path in manifest["paths"].items()}
        if fingerprint(paths["state"]) != manifest["state_sha256"]:
            raise ValueError("Serving state fingerprint mismatch")
        state = ServingState.load(paths["state"])
        sources = {"checkpoint": paths["checkpoint"]}
        sources.update({name: paths["processed"] / f"{name}.parquet"
                        for name in ("user_map", "item_map", "train", "val")})
        for name, path in sources.items():
            if fingerprint(path) != state.fingerprints[name]:
                raise ValueError(f"Serving source fingerprint mismatch: {name}")
        user_map = load_mapping(sources["user_map"], state.num_users)
        original_items = original_ids_by_index(load_mapping(sources["item_map"], state.num_items))
        index = ANNIndex.load(paths["index"], paths["ids"], expected_fingerprints=state.fingerprints)
        if (index.item_ids is None or index.dim != state.user_vectors.shape[1] or len(index.item_ids) != state.num_items
                or not np.array_equal(np.sort(index.item_ids), np.arange(state.num_items))):
            raise ValueError("Serving state and index dimensions or IDs differ")
        verify_ranker_bundle(paths["ranker"], paths["features"], state.fingerprints, paths["index"])
        features = ParquetFeatureStore(paths["features"])
        ranker = XGBRanker(RankerConfig(nthread=1)).load(paths["ranker"] / "xgb_ranker.json")
        from recsys.data.ranking_features import FEATURE_COLUMNS
        assert ranker.booster is not None
        if ranker.booster.num_features() != len(FEATURE_COLUMNS):
            raise ValueError("Ranker feature dimension does not match serving schema")
        popularity = features.popularity(original_items)
        order = np.lexsort((original_items, -popularity))
        self.state, self.index, self.ranker, self.features = state, index, ranker, features
        self.user_map = user_map.to_dict()
        self.original_items = original_items
        self.popular_items = original_items[order]
        self.popular_scores = popularity[order]
        log.info("Recommender loaded: %d users, %d items", state.num_users, state.num_items)
        return self

    def known_user(self, user_id: int) -> bool:
        if self.state is None:
            raise RuntimeError("Recommender is not loaded")
        if isinstance(user_id, bool) or not isinstance(user_id, int | np.integer) or user_id < 0:
            raise ValueError("user_id must be a nonnegative original MovieLens ID")
        return user_id in self.user_map

    def retrieve(self, user_id: int, exclude_seen: bool = True) -> tuple[np.ndarray, np.ndarray]:
        if not self.known_user(user_id):
            return self.popular_items[:self.top_k], self.popular_scores[:self.top_k]
        assert self.state is not None and self.index is not None
        mapped = self.user_map[user_id]
        seen = self.state.seen(mapped) if exclude_seen else set()
        result = search_unseen(self.index, self.state.user_vectors[mapped], seen, self.top_k)
        return self.original_items[result.items], result.scores

    def recommend(self, user_id: int, k: int, variant: str,
                  exclude_seen: bool = True) -> list[tuple[int, float]]:
        k = positive_int(k, "k")
        if k > self.top_k:
            raise ValueError("k exceeds configured retrieval candidate count")
        if variant not in {"control", "treatment", "cold_start"}:
            raise ValueError("Unknown recommendation variant")
        known = self.known_user(user_id)
        if known and variant == "cold_start":
            raise ValueError("Cold-start variant requires an unknown user")
        items, scores = self.retrieve(user_id, exclude_seen)
        if known and variant == "treatment" and len(items):
            assert self.ranker is not None and self.features is not None
            scores = self.ranker.predict(self.features.assemble(user_id, items, scores))
        order = np.argsort(-scores, kind="stable")[:k]
        return [(int(items[i]), float(scores[i])) for i in order]
