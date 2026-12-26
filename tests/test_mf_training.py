import pandas as pd
import torch

from recsys.models.dataset import BPRDataset
from recsys.training.train_mf import fit_mf


def test_bpr_sampler_excludes_saturated_users(tmp_path):

    frame = pd.DataFrame({
        "userId_idx": [0, 0, 0, 1],
        "movieId_idx": [0, 1, 2, 0],
    })

    path = tmp_path / "train.parquet"
    frame.to_parquet(path, index=False)

    dataset = BPRDataset(
        str(path),
        num_items=3,
        seed=42,
    )

    assert len(dataset) == 1

    user, pos, neg = dataset[0]

    assert user.item() == 1
    assert pos.item() == 0
    assert neg.item() in {1, 2}

def test_mf_learns_positive_preferences(tmp_path):

    frame = pd.DataFrame({
        "userId_idx": [0, 1],
        "movieId_idx": [0, 1],
    })

    path = tmp_path / "train.parquet"
    frame.to_parquet(path, index=False)

    dataset = BPRDataset(
        str(path),
        num_items=2,
        seed=42,
    )

    config = {
        "embedding_dim": 8,
        "learning_rate": 0.05,
        "weight_decay": 0.0,
        "batch_size": 2,
        "epochs": 30,
    }

    model, history = fit_mf(
        dataset,
        num_users=2,
        num_items=2,
        model_cfg=config,
        seed=42,
        device="cpu",
    )

    assert len(history) == 30
    assert history[-1] < history[0]

    with torch.no_grad():

        users = torch.tensor([0, 1])
        positives = torch.tensor([0, 1])
        negatives = torch.tensor([1, 0])

        pos_scores = model.score(users, positives)
        neg_scores = model.score(users, negatives)

        assert torch.all(pos_scores > neg_scores)