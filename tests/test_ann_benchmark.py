import pytest

from recsys.evaluation.benchmark_ann import neighbor_recall, select_configuration


def test_neighbor_recall_uses_exact_denominator_for_short_results():
    reference = {0: [1, 2, 3], 1: [4]}
    recommendations = {0: [1, 5], 1: [4]}
    assert neighbor_recall(recommendations, reference, 3) == pytest.approx((1/3 + 1)/2)


def test_selection_requires_accuracy_and_full_fill():
    def row(kind, latency, neighbor, recall, ndcg, fill=1.0):
        return {
            "index_type": kind,
            "latency_ms": {"p95": latency, "p99": latency},
            "neighbor_recall": {"recall@200": neighbor},
            "recommendation_metrics": {"recall@200": recall, "ndcg@10": ndcg},
            "candidate_fill": fill,
        }
    exact = row("FlatIP", 2, 1, .2, .1)
    accurate = row("IVFFlat", 1, .99, .199, .0995)
    low_recall = row("IVFFlat", .5, .95, .2, .1)
    low_ndcg = row("IVFFlat", .25, 1, .2, .09)
    low_fill = row("IVFFlat", .2, 1, .2, .1, .99)
    assert select_configuration([exact, low_recall, low_ndcg, low_fill, accurate], 200) == accurate
    assert select_configuration([exact, low_recall], 200) == exact
