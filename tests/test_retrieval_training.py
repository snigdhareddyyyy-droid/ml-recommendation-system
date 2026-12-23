
import math

import torch

from recsys.models.two_tower import TwoTower
from recsys.training.train_retrieval import (
    select_device,
    train_one_epoch,
)


def test_cpu_device_selection():

    assert select_device("cpu") == "cpu"


def test_two_tower_training_epoch():

    torch.manual_seed(42)

    model = TwoTower(
        num_users=4,
        num_items=5,
        embedding_dim=8,
        user_hidden=[16],
        item_hidden=[16],
        dropout=0.0,
    )

    users = torch.tensor([0, 1, 2, 3, 0])
    items = torch.tensor([0, 1, 2, 3, 4])

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
    )

    before = [
        p.detach().clone()
        for p in model.parameters()
    ]

    loss, samples, steps = train_one_epoch(
        model,
        users,
        items,
        optimizer,
        batch_size=2,
        generator=torch.Generator().manual_seed(42),
    )

    assert math.isfinite(loss)
    assert samples == 4
    assert steps == 2

    # Verify actual parameter updates
    assert any(
        not torch.equal(old, new)
        for old, new in zip(before, model.parameters())
    )


def test_limited_training_steps():

    model = TwoTower(
        num_users=4,
        num_items=4,
        embedding_dim=8,
        user_hidden=[16],
        item_hidden=[16],
        dropout=0.0,
    )

    users = torch.tensor([0, 1, 2, 3])
    items = torch.tensor([0, 1, 2, 3])

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
    )

    loss, samples, steps = train_one_epoch(
        model,
        users,
        items,
        optimizer,
        batch_size=2,
        generator=torch.Generator().manual_seed(42),
        max_steps=1,
    )

    assert math.isfinite(loss)
    assert samples == 2
    assert steps == 1

from recsys.training.train_retrieval import (
    initialize_zero_bias,
)


def test_zero_bias_initialization():

    model = TwoTower(
        num_users=4,
        num_items=5,
        embedding_dim=8,
        user_hidden=[16],
        item_hidden=[16],
    )

    layers = [
        layer
        for layer in model.modules()
        if isinstance(layer, torch.nn.Linear)
    ]

    original_weights = [
        layer.weight.detach().clone()
        for layer in layers
    ]

    initialize_zero_bias(model)

    for layer, original in zip(
        layers, original_weights
    ):

        assert torch.count_nonzero(layer.bias) == 0

        # Weights should remain unchanged
        assert torch.equal(
            layer.weight,
            original,
        )

        # Biases must remain trainable
        assert layer.bias.requires_grad

def test_frozen_zero_bias():

    model = TwoTower(
        num_users=4,
        num_items=4,
        embedding_dim=8,
        user_hidden=[16],
        item_hidden=[16],
        dropout=0.0,
    )

    initialize_zero_bias(model, freeze=True)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
    )

    users = torch.tensor([0, 1, 2, 3])
    items = torch.tensor([0, 1, 2, 3])

    optimizer.zero_grad()

    loss = model.info_nce_loss(users, items)

    loss.backward()
    optimizer.step()

    for layer in model.modules():

        if isinstance(layer, torch.nn.Linear):

            assert not layer.bias.requires_grad

            assert layer.bias.grad is None

            assert torch.count_nonzero(layer.bias) == 0