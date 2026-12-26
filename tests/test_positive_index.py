
import torch
from recsys.models.two_tower import TwoTower
from recsys.training.positive_index import (
    TrainingPositiveIndex,
)
from torch.nn import functional


def test_training_positive_index():

    users = torch.tensor([0, 0, 0, 1, 2])
    items = torch.tensor([1, 2, 9, 2, 9])

    index = TrainingPositiveIndex(
        users,
        items,
        num_users=3,
        num_items=10,
    )

    mask = index.batch_mask(
        torch.tensor([0, 1, 2]),
        torch.tensor([1, 2, 9]),
    )

    expected = torch.tensor([
        [True, True, True],
        [False, True, False],
        [False, False, True],
    ])

    assert torch.equal(mask, expected)


def test_masked_infonce():

    model = TwoTower(
        num_users=2,
        num_items=2,
        embedding_dim=4,
        dropout=0.0,
    )

    users = torch.tensor([0, 0])
    items = torch.tensor([0, 1])

    # Both movies are positive for user 0
    positive_mask = torch.tensor([
        [True, True],
        [True, True],
    ])

    loss = model.info_nce_loss(
        users,
        items,
        positive_mask=positive_mask,
    )

    assert torch.isfinite(loss)

    # All off-diagonal entries are excluded
    assert torch.allclose(
        loss,
        torch.tensor(0.0),
        atol=1e-6,
    )

    loss.backward()


def test_unmasked_loss_preserves_baseline():

    model = TwoTower(
        num_users=3,
        num_items=3,
        embedding_dim=4,
        dropout=0.0,
    )

    users = torch.tensor([0, 1, 2])
    items = torch.tensor([0, 1, 2])

    model.eval()

    u, i = model(users, items)

    expected = functional.cross_entropy(
        (u @ i.T) / model.temperature,
        torch.arange(3),
    )

    actual = model.info_nce_loss(users, items)

    assert torch.allclose(actual, expected)
