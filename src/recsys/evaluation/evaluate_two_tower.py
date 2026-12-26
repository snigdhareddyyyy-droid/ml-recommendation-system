import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from recsys.evaluation.metrics import evaluate_recommendations
from recsys.evaluation.protocol import build_eval_sets
from recsys.models.two_tower import TwoTower
from recsys.utils.config import load_config


def load_two_tower_model(path, device="cpu"):

    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=True,
    )

    config = checkpoint["config"]

    model = TwoTower(
        num_users=checkpoint["num_users"],
        num_items=checkpoint["num_items"],
        embedding_dim=config["embedding_dim"],
        user_hidden=config["user_hidden"],
        item_hidden=config["item_hidden"],
        dropout=config["dropout"],
        temperature=config["temperature"],
    )

    model.load_state_dict(
        checkpoint["state_dict"]
    )

    model.to(device)
    model.eval()

    return model

@torch.no_grad()
def encode_items(model, batch_size=1024):

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    device = next(model.parameters()).device

    num_items = (
        model.item_tower.embedding.num_embeddings
    )

    embeddings = []

    model.eval()

    for start in range(0, num_items, batch_size):

        ids = torch.arange(
            start,
            min(start + batch_size, num_items),
            device=device,
        )

        batch_embeddings = model.item_embeddings(ids)

        embeddings.append(batch_embeddings)

    return torch.cat(embeddings, dim=0)

@torch.no_grad()
def recommend_two_tower(
    model,
    users,
    seen,
    k,
    batch_size=128,
):
    if k <= 0 or batch_size <= 0:
        raise ValueError(
            "k and batch_size must be positive"
        )

    model.eval()

    device = next(model.parameters()).device

    item_embeddings = encode_items(model)

    num_items = item_embeddings.shape[0]

    recommendations = {}

    for start in range(0, len(users), batch_size):

        batch = users[start:start + batch_size]

        user_ids = torch.tensor(
            batch,
            dtype=torch.long,
            device=device,
        )

        user_embeddings = model.user_embedding(
            user_ids
        )

        scores = (
            user_embeddings @ item_embeddings.T
        )

        # Exclude previously observed positives
        for row, user in enumerate(batch):

            seen_items = list(
                seen.get(user, set())
            )

            if seen_items:
                scores[row, seen_items] = float("-inf")

        values, indices = torch.topk(
            scores,
            k=min(k, num_items),
            dim=1,
        )

        for user, vals, ids in zip(
            batch, values, indices,
            strict=True,
        ):

            valid = torch.isfinite(vals)

            recommendations[user] = (
                ids[valid].cpu().tolist()
            )

    return recommendations

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="val",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
    )

    args = parser.parse_args()

    cfg = load_config()

    processed = Path(cfg.paths.processed_dir)
    artifacts = Path(cfg.paths.artifacts_dir)

    columns = ["userId_idx", "movieId_idx"]

    train = pd.read_parquet(
        processed / "train.parquet",
        columns=columns,
    )

    if args.split == "test":

        val = pd.read_parquet(
            processed / "val.parquet",
            columns=columns,
        )

        history = pd.concat(
            [train, val],
            ignore_index=True,
        )

    else:
        history = train

    target = pd.read_parquet(
        processed / f"{args.split}.parquet",
        columns=columns,
    )

    seen, truth = build_eval_sets(
        history, target
    )

    if not truth:
        raise ValueError(
            "No eligible evaluation users"
        )

    model = load_two_tower_model(
        artifacts / "two_tower.pt"
    )

    ks = sorted(set(
        cfg.model["two_tower"]["eval_k"]
        + [cfg.model["retrieval"]["top_k"]]
    ))

    users = sorted(truth)

    recs = recommend_two_tower(
        model,
        users,
        seen,
        k=max(ks),
        batch_size=args.batch_size,
    )

    metrics = evaluate_recommendations(
        recs, truth, ks
    )

    for name, value in sorted(metrics.items()):
        print(f"{name}: {value:.6f}")

    report = {
        "model": "two_tower",
        "split": args.split,
        "target_users": int(
            target.userId_idx.nunique()
        ),
        "evaluated_users": len(users),
        "eligible_relevant_items": sum(
            len(items) for items in truth.values()
        ),
        "candidate_search": "exact",
        "exclude_seen_positives": True,
        "metrics": metrics,
    }

    path = artifacts / f"two_tower_eval_{args.split}.json"

    path.write_text(
        json.dumps(report, indent=2)
    )

    print(f"Results saved to {path}")


if __name__ == "__main__":
    main()