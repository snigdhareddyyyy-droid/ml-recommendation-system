"""Generate ranker training candidates from the retrieval model.

For every user in the training split we retrieve the top-N items from the ANN
index, label the held-out positives as relevant, and persist the
(user, item, retrieval_score, label) rows that the XGBoost ranker consumes. This
is the bridge between the retrieval and ranking stages.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from recsys.retrieval.ann_index import ANNIndex
from recsys.evaluation.evaluate_two_tower import load_two_tower_model
from recsys.utils.config import load_config
from recsys.utils.logging import get_logger

log = get_logger(__name__)


def main() -> None:
    cfg = load_config()
    processed = Path(cfg.paths.processed_dir)
    artifacts = Path(cfg.paths.artifacts_dir)
    n = cfg.model["ranker"]["candidates_per_user"]

    model = load_two_tower_model(artifacts / "two_tower.pt")
    index = ANNIndex.load(cfg.paths.index_path, cfg.paths.item_map_path,
                          nprobe=cfg.model["retrieval"]["nprobe"])

    val = pd.read_parquet(processed / "val.parquet", columns=["userId_idx", "movieId_idx", "userId", "movieId"])
    positives = val.groupby("userId_idx").movieId_idx.agg(set).to_dict()
    users = np.array(sorted(positives), dtype=np.int64)

    with torch.no_grad():
        uemb = model.user_embedding(torch.tensor(users)).numpy()
    scores, cand_items = index.search(
    uemb, top_k=n
)

    rows = []
    for row, (u, items, scs) in enumerate(
    zip(users, cand_items, scores)
):
        pos = positives.get(int(u), set())

        for item, score in zip(items, scs):

            if item < 0:
                continue

            rows.append((
                int(u),
                int(item),
                float(score),
                int(item in pos),
            ))
    df = pd.DataFrame(rows, columns=["userId", "movieId", "retrieval_score", "label"])
    df.to_parquet(processed / "candidates.parquet", index=False)
    log.info("Wrote %d candidate rows for %d users", len(df), len(users))


if __name__ == "__main__":
    main()
