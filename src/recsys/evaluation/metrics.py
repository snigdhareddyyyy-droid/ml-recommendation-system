"""Ranking and retrieval metrics: Recall@K, Precision@K, NDCG@K, MAP@K."""

from __future__ import annotations

import numpy as np


def recall_at_k(
    recommended: list[int],
    relevant: set[int],
    k: int
) -> float:

    if not relevant or k <= 0:
        return 0.0

    hits = sum(
        1 for item in recommended[:k]
        if item in relevant
    )

    return hits / len(relevant)


def precision_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    if k == 0:
        return 0.0
    hits = sum(1 for item in recommended[:k] if item in relevant)
    return hits / k


def ndcg_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    dcg = 0.0
    for rank, item in enumerate(recommended[:k], start=1):
        if item in relevant:
            dcg += 1.0 / np.log2(rank + 1)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / np.log2(r + 1) for r in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def average_precision_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    if not relevant:
        return 0.0
    score, hits = 0.0, 0
    for rank, item in enumerate(recommended[:k], start=1):
        if item in relevant:
            hits += 1
            score += hits / rank
    return score / min(len(relevant), k)


def evaluate_recommendations(
    recs: dict[int, list[int]], ground_truth: dict[int, set[int]], ks: list[int]
) -> dict[str, float]:
    """Aggregate metrics across all users for each cutoff K."""
    out: dict[str, float] = {}
    for k in ks:
        recall = np.mean([recall_at_k(recs[u], ground_truth[u], k) for u in recs])
        ndcg = np.mean([ndcg_at_k(recs[u], ground_truth[u], k) for u in recs])
        mapk = np.mean([average_precision_at_k(recs[u], ground_truth[u], k) for u in recs])
        out[f"recall@{k}"] = float(recall)
        out[f"ndcg@{k}"] = float(ndcg)
        out[f"map@{k}"] = float(mapk)
    return out
