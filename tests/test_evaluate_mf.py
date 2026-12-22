import pandas as pd
import torch

from recsys.models.matrix_factorization import MatrixFactorization
from recsys.evaluation.evaluate_mf import recommend_mf
from recsys.evaluation.protocol import build_eval_sets


def test_mf_recommendation_scores_and_masking():

    model = MatrixFactorization(
        num_users=2,
        num_items=3,
        dim=1,
    )

    with torch.no_grad():

        model.user_emb.weight.copy_(
            torch.tensor([[1.0], [1.0]])
        )

        model.item_emb.weight.copy_(
            torch.tensor([[3.0], [2.0], [1.0]])
        )

        model.item_bias.weight.copy_(
            torch.tensor([[0.0], [2.0], [0.0]])
        )

    recs = recommend_mf(
        model,
        users=[0],
        seen={},
        k=3,
    )

    assert recs[0] == [1, 0, 2]

    recs = recommend_mf(
        model,
        users=[0, 1],
        seen={
            0: {1},
            1: {0, 1, 2},
        },
        k=3,
    )

    assert recs[0] == [0, 2]
    assert recs[1] == []

def test_eval_sets_exclude_seen_positives():

    history = pd.DataFrame({
        "userId_idx": [0, 0, 1],
        "movieId_idx": [1, 2, 1],
    })

    target = pd.DataFrame({
        "userId_idx": [0, 0, 1],
        "movieId_idx": [2, 3, 1],
    })

    seen, truth = build_eval_sets(
        history, target
    )

    assert seen == {
        0: {1, 2},
        1: {1},
    }

    assert truth == {
        0: {3},
    }