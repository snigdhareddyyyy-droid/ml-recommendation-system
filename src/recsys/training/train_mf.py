"""Train the matrix factorization baseline using BPR."""

from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from recsys.models.dataset import BPRDataset
from recsys.models.matrix_factorization import MatrixFactorization
from recsys.utils.config import load_config
from recsys.utils.logging import get_logger
from recsys.utils.seed import set_seed


log = get_logger(__name__)

def train_one_epoch(model, loader, optimizer, device):

    model.train()

    total_loss = 0.0
    num_samples = 0

    for users, pos, neg in loader:

        users = users.to(device)
        pos = pos.to(device)
        neg = neg.to(device)

        optimizer.zero_grad()

        loss = model.bpr_loss(users, pos, neg)

        loss.backward()

        optimizer.step()

        batch_size = users.size(0)

        total_loss += loss.item() * batch_size
        num_samples += batch_size

    if num_samples == 0:
        raise ValueError("No training samples processed")

    return total_loss / num_samples

def fit_mf(
    dataset,
    num_users,
    num_items,
    model_cfg,
    seed=42,
    device="cpu",
):
    set_seed(seed)

    loader = DataLoader(
        dataset,
        batch_size=model_cfg["batch_size"],
        shuffle=True,
        drop_last=False,
        num_workers=0,
        generator=torch.Generator().manual_seed(seed),
    )

    model = MatrixFactorization(
        num_users=num_users,
        num_items=num_items,
        dim=model_cfg["embedding_dim"],
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=model_cfg["learning_rate"],
        weight_decay=model_cfg["weight_decay"],
    )

    history = []

    for epoch in range(model_cfg["epochs"]):

        loss = train_one_epoch(
            model, loader, optimizer, device
        )

        history.append(loss)

        log.info(
            "Epoch %d/%d | BPR loss = %.6f",
            epoch + 1,
            model_cfg["epochs"],
            loss,
        )

    model.eval()

    return model, history

def train():

    cfg = load_config()

    mf_cfg = cfg.model["matrix_factorization"]

    processed = Path(cfg.paths.processed_dir)

    artifacts = Path(cfg.paths.artifacts_dir)
    artifacts.mkdir(parents=True, exist_ok=True)

    users = pd.read_parquet(
        processed / "user_map.parquet"
    )

    items = pd.read_parquet(
        processed / "item_map.parquet"
    )

    num_users = len(users)
    num_items = len(items)

    dataset = BPRDataset(
        parquet_path=str(processed / "train.parquet"),
        num_items=num_items,
        seed=cfg.seed,
    )

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    log.info(
        "Training MF: users=%d, items=%d, samples=%d, device=%s",
        num_users,
        num_items,
        len(dataset),
        device,
    )

    model, history = fit_mf(
        dataset,
        num_users,
        num_items,
        mf_cfg,
        seed=cfg.seed,
        device=device,
    )

    checkpoint = {
        "model_type": "matrix_factorization",
        "state_dict": model.state_dict(),
        "num_users": num_users,
        "num_items": num_items,
        "config": dict(mf_cfg),
        "seed": cfg.seed,
        "train_loss": history,
    }

    path = artifacts / "mf_baseline.pt"

    torch.save(checkpoint, path)

    log.info("Saved MF checkpoint to %s", path)


if __name__ == "__main__":
    train()