"""Ranking and retrieval metrics: Recall@K, Precision@K, NDCG@K, MAP@K."""

from __future__ import annotations

import numpy as np


def _relevance_at_k(
    recommended: list[int],
    relevant: set[int],
    k: int
) -> list[int]:

    if k <= 0:
        return []

    seen = set()
    relevance = []

    for item in recommended[:k]:
        is_relevant = item in relevant and item not in seen

        relevance.append(int(is_relevant))
        seen.add(item)

    return relevance


def recall_at_k(recommended, relevant, k):
    if not relevant or k <= 0:
        return 0.0

    hits = sum(_relevance_at_k(
        recommended, relevant, k
    ))

    return hits / len(relevant)

def precision_at_k(recommended, relevant, k):
    if k <= 0:
        return 0.0

    hits = sum(_relevance_at_k(
        recommended, relevant, k
    ))

    return hits / k


def ndcg_at_k(recommended, relevant, k):
    if not relevant or k <= 0:
        return 0.0

    relevance = _relevance_at_k(
        recommended, relevant, k
    )

    dcg = sum(
        rel / np.log2(rank + 1)
        for rank, rel in enumerate(relevance, start=1)
    )

    ideal_hits = min(len(relevant), k)

    idcg = sum(
        1.0 / np.log2(rank + 1)
        for rank in range(1, ideal_hits + 1)
    )

    return float(dcg / idcg)


def average_precision_at_k(recommended, relevant, k):
    if not relevant or k <= 0:
        return 0.0

    relevance = _relevance_at_k(
        recommended, relevant, k
    )

    score, hits = 0.0, 0

    for rank, rel in enumerate(relevance, start=1):
        if rel:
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
        precision = np.mean([
        precision_at_k(recs[u], ground_truth[u], k)
        for u in recs
    ])
        out[f"precision@{k}"] = float(precision)
        out[f"recall@{k}"] = float(recall)
        out[f"ndcg@{k}"] = float(ndcg)
        out[f"map@{k}"] = float(mapk)
    return out

