from recsys.evaluation.metrics import (
    average_precision_at_k,
    evaluate_recommendations,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
import pytest


def test_recall_perfect():
    assert recall_at_k([1, 2, 3], {1, 2, 3}, 3) == 1.0


def test_recall_partial():
    assert recall_at_k([1, 9, 8], {1, 2}, 3) == 0.5


def test_precision_at_k():
    assert precision_at_k([1, 9, 8], {1, 8}, 3) == 2 / 3


def test_ndcg_monotonic_in_rank():
    top = ndcg_at_k([1, 9, 9], {1}, 3)
    bottom = ndcg_at_k([9, 9, 1], {1}, 3)
    assert top > bottom
    assert top == 1.0


def test_map_rewards_early_hits():
    early = average_precision_at_k([1, 9, 9], {1}, 3)
    late = average_precision_at_k([9, 9, 1], {1}, 3)
    assert early > late


def test_evaluate_aggregates_all_ks():
    recs = {0: [1, 2, 3], 1: [4, 5, 6]}
    truth = {0: {1}, 1: {6}}
    out = evaluate_recommendations(recs, truth, [1, 3])
    assert set(out) == {
    "recall@1", "precision@1", "ndcg@1", "map@1",
    "recall@3", "precision@3", "ndcg@3", "map@3"
}
    assert out["precision@1"] == 0.5
    assert out["precision@3"] == pytest.approx(1 / 3)

def test_recall_when_relevant_exceeds_k():
    relevant = set(range(20))

    recommended = [
        0, 1, 2, 3, 4, 5, 6, 7, 100, 101
    ]

    assert recall_at_k(
        recommended, relevant, 10
    ) == 0.4

def test_metrics_handle_duplicate_recommendations():
    recommended = [10, 10, 10]
    relevant = {10, 20}

    assert recall_at_k(recommended, relevant, 3) == 0.5

    assert precision_at_k(
        recommended, relevant, 3
    ) == pytest.approx(1 / 3)

    assert ndcg_at_k(
        recommended, relevant, 3
    ) == pytest.approx(1 / 1.63092975)

    assert average_precision_at_k(
        recommended, relevant, 3
    ) == 0.5

def test_duplicates_preserve_rank():
    recommended = [10, 10, 20]
    relevant = {10, 20}

    assert average_precision_at_k(
        recommended, relevant, 3
    ) == pytest.approx(5 / 6)

@pytest.mark.parametrize("k", [0, -1])
def test_metrics_with_nonpositive_k(k):
    recommended = [1, 2, 3]
    relevant = {1, 2}

    assert recall_at_k(recommended, relevant, k) == 0.0
    assert precision_at_k(recommended, relevant, k) == 0.0
    assert ndcg_at_k(recommended, relevant, k) == 0.0
    assert average_precision_at_k(
        recommended, relevant, k
    ) == 0.0
