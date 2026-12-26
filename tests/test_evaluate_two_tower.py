import torch
from torch import nn

from recsys.models.two_tower import TwoTower
from recsys.evaluation.evaluate_two_tower import (
    encode_items,
    recommend_two_tower,
)


def make_test_model():

    model = TwoTower(
        num_users=1,
        num_items=3,
        embedding_dim=2,
        user_hidden=[2],
        item_hidden=[2],
        dropout=0.0,
    )

    with torch.no_grad():

        model.user_tower.embedding.weight.copy_(
            torch.tensor([[1.0, 0.0]])
        )

        model.item_tower.embedding.weight.copy_(
            torch.tensor([
                [1.0, 0.0],
                [0.8, 0.6],
                [0.0, 1.0],
            ])
        )

        # Make the MLP transformations identities
        for tower in [
            model.user_tower,
            model.item_tower,
        ]:

            for layer in tower.mlp:

                if isinstance(layer, nn.Linear):

                    layer.weight.copy_(
                        torch.eye(2)
                    )

                    layer.bias.zero_()

    model.eval()

    return model

def test_encode_items_in_batches():

    model = make_test_model()

    embeddings = encode_items(
        model,
        batch_size=2,
    )

    expected = torch.tensor([
        [1.0, 0.0],
        [0.8, 0.6],
        [0.0, 1.0],
    ])

    assert embeddings.shape == (3, 2)

    assert torch.allclose(
        embeddings, expected
    )

def test_two_tower_exact_recommendation():

    model = make_test_model()

    recs = recommend_two_tower(
        model,
        users=[0],
        seen={},
        k=3,
    )

    assert recs[0] == [0, 1, 2]

    recs = recommend_two_tower(
        model,
        users=[0],
        seen={0: {0}},
        k=3,
    )

    assert recs[0] == [1, 2]

    recs = recommend_two_tower(
        model,
        users=[0],
        seen={0: {0, 1, 2}},
        k=3,
    )

    assert recs[0] == []