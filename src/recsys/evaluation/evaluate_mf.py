import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from recsys.evaluation.metrics import evaluate_recommendations
from recsys.evaluation.protocol import build_eval_sets
from recsys.models.matrix_factorization import MatrixFactorization
from recsys.utils.config import load_config


def load_mf_model(path, device="cpu"):

    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=True,
    )

    model = MatrixFactorization(
        num_users=checkpoint["num_users"],
        num_items=checkpoint["num_items"],
        dim=checkpoint["config"]["embedding_dim"],
    )

    model.load_state_dict(
        checkpoint["state_dict"]
    )

    model.to(device)
    model.eval()

    return model

@torch.no_grad()
def recommend_mf(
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

    device = model.user_emb.weight.device

    item_embeddings = model.item_emb.weight

    item_bias = model.item_bias.weight.squeeze(-1)

    num_items = item_embeddings.shape[0]

    recommendations = {}

    for start in range(0, len(users), batch_size):

        batch = users[start:start + batch_size]

        user_ids = torch.tensor(
            batch,
            dtype=torch.long,
            device=device,
        )

        user_embeddings = model.user_emb(user_ids)

        scores = (
            user_embeddings @ item_embeddings.T
            + item_bias
        )

        # Mask previously observed movies
        for row, user in enumerate(batch):

            seen_items = list(
                seen.get(user, set())
            )

            if seen_items:

                scores[row, seen_items] = float("-inf")

        # Retrieve top-k candidates
        values, indices = torch.topk(
            scores,
            k=min(k, num_items),
            dim=1,
        )

        # Remove masked items if fewer than k
        # eligible movies are available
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

    train = pd.read_parquet(
        processed / "train.parquet"
    )

    if args.split == "test":

        val = pd.read_parquet(
            processed / "val.parquet"
        )

        history = pd.concat(
            [train, val],
            ignore_index=True,
        )

    else:
        history = train

    target = pd.read_parquet(
        processed / f"{args.split}.parquet"
    )

    seen, truth = build_eval_sets(
        history, target
    )

    if not truth:
        raise ValueError(
            "No eligible evaluation users"
        )

    model = load_mf_model(
        artifacts / "mf_baseline.pt"
    )

    ks = cfg.model["two_tower"]["eval_k"]

    users = sorted(truth)

    recs = recommend_mf(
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
        "model": "matrix_factorization",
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

    path = artifacts / f"mf_eval_{args.split}.json"

    path.write_text(
        json.dumps(report, indent=2)
    )

    print(f"Results saved to {path}")


if __name__ == "__main__":
    main()