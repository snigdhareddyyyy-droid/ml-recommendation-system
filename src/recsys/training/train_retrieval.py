
"""Train the two-tower retrieval model with validation checkpointing."""

import argparse
import json
import time
from contextlib import nullcontext
from pathlib import Path

import pandas as pd
import torch

from recsys.models.two_tower import TwoTower
from recsys.evaluation.evaluate_two_tower import (
    recommend_two_tower,
)
from recsys.training.positive_index import (
    TrainingPositiveIndex,
)
from recsys.evaluation.protocol import build_eval_sets
from recsys.evaluation.metrics import evaluate_recommendations
from recsys.utils.config import load_config
from recsys.utils.logging import get_logger
from recsys.utils.seed import set_seed


log = get_logger(__name__)


def select_device(requested="auto"):

    available = {
        "cpu": True,
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
    }

    if requested == "auto":
        for device in ["cuda", "mps", "cpu"]:
            if available[device]:
                return device

    if not available.get(requested, False):
        raise ValueError(
            f"Device {requested} is unavailable"
        )

    return requested

@torch.no_grad()
def initialize_zero_bias(model, freeze=False):

    for layer in model.modules():

        if isinstance(layer, torch.nn.Linear):

            if layer.bias is not None:

                layer.bias.zero_()

                if freeze:
                    layer.bias.requires_grad_(False)


def train_one_epoch(
    model,
    users,
    items,
    optimizer,
    batch_size,
    generator,
    max_steps=None,
    positive_index=None,
):

    if batch_size < 2:
        raise ValueError("Batch size must be at least 2")

    model.train()
    device = next(model.parameters()).device

    # Shuffle interaction indices
    permutation = torch.randperm(
        len(users),
        generator=generator,
    )

    total_loss = 0.0
    num_samples = 0
    steps = 0

    started = time.perf_counter()

    for indices in permutation.split(batch_size):

        # A singleton has no in-batch negatives
        if len(indices) < 2:
            continue

        if max_steps is not None and steps >= max_steps:
            break

        batch_users = users[indices]
        batch_items = items[indices]

        positive_mask = None

        if positive_index is not None:

            positive_mask = positive_index.batch_mask(
                batch_users,
                batch_items,
            ).to(device)

        batch_users = batch_users.to(device)
        batch_items = batch_items.to(device)

        optimizer.zero_grad(set_to_none=True)

        loss = model.info_nce_loss(
            batch_users,
            batch_items,
            positive_mask=positive_mask,
        )

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(indices)
        num_samples += len(indices)
        steps += 1

        if steps % 50 == 0:
            log.info(
                "Step %d | samples=%d | loss=%.6f | elapsed=%.1fs",
                steps,
                num_samples,
                total_loss / num_samples,
                time.perf_counter() - started,
            )

    if num_samples == 0:
        raise ValueError("No training samples processed")

    return total_loss / num_samples, num_samples, steps


def train():

    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--output-dir", type=Path)

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda", "mps"],
        default="auto",
    )

    parser.add_argument(
        "--mlflow",
        action="store_true",
    )

    parser.add_argument(
        "--zero-bias-init",
        action="store_true",
    )

    parser.add_argument(
        "--freeze-bias",
        action="store_true",
    )

    parser.add_argument(
        "--mask-known-positives",
        action="store_true",
    )

    args = parser.parse_args()

    if args.freeze_bias and not args.zero_bias_init:

        parser.error(
            "--freeze-bias requires --zero-bias-init"
        )

    cfg = load_config()
    set_seed(cfg.seed)

    tt = dict(cfg.model["two_tower"])
    tt["zero_bias_init"] = args.zero_bias_init
    tt["freeze_bias"] = args.freeze_bias
    tt["mask_known_positives"] = args.mask_known_positives

    if args.epochs is not None:
        tt["epochs"] = args.epochs

    if args.batch_size is not None:
        tt["batch_size"] = args.batch_size

    if tt["epochs"] <= 0 or tt["batch_size"] < 2:
        raise ValueError("Invalid training configuration")

    if args.max_steps is not None:
        if args.max_steps <= 0:
            raise ValueError("max_steps must be positive")

        if args.output_dir is None:
            raise ValueError(
                "Use --output-dir for limited-step runs"
            )

    device = select_device(args.device)

    processed = Path(cfg.paths.processed_dir)

    artifacts = (
        args.output_dir or Path(cfg.paths.artifacts_dir)
    )
    artifacts.mkdir(parents=True, exist_ok=True)

    num_users = len(pd.read_parquet(
        processed / "user_map.parquet"
    ))

    num_items = len(pd.read_parquet(
        processed / "item_map.parquet"
    ))

    columns = ["userId_idx", "movieId_idx"]

    train_frame = pd.read_parquet(
        processed / "train.parquet",
        columns=columns,
    )

    val_frame = pd.read_parquet(
        processed / "val.parquet",
        columns=columns,
    )

    # Only histories of validation users are needed
    val_history = train_frame[
        train_frame.userId_idx.isin(
            val_frame.userId_idx.unique()
        )
    ]

    seen, truth = build_eval_sets(
        val_history,
        val_frame,
    )

    if not truth:
        raise ValueError("No eligible validation users")

    # Create tensors once instead of per interaction
    users = torch.tensor(
        train_frame.userId_idx.to_numpy(),
        dtype=torch.long,
    )

    items = torch.tensor(
        train_frame.movieId_idx.to_numpy(),
        dtype=torch.long,
    )

    del train_frame, val_history, val_frame

    positive_index = None

    if args.mask_known_positives:

        positive_index = TrainingPositiveIndex(
            users=users,
            items=items,
            num_users=num_users,
            num_items=num_items,
        )

        log.info(
            "Enabled training-positive masking"
        )

    log.info(
        "Training on %d interactions | device=%s | batch_size=%d",
        len(users),
        device,
        tt["batch_size"],
    )

    model = TwoTower(
        num_users=num_users,
        num_items=num_items,
        embedding_dim=tt["embedding_dim"],
        user_hidden=tt["user_hidden"],
        item_hidden=tt["item_hidden"],
        dropout=tt["dropout"],
        temperature=tt["temperature"],
    ).to(device)

    # ADD CHANGE 4 HERE
    if args.zero_bias_init:

        initialize_zero_bias(
            model,
            freeze=args.freeze_bias,
        )

        log.info(
            "Zero-bias initialization | frozen=%s",
            args.freeze_bias,
        )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=tt["learning_rate"],
        weight_decay=tt["weight_decay"],
    )

    generator = torch.Generator().manual_seed(cfg.seed)

    retrieval_k = cfg.model["retrieval"]["top_k"]

    ks = sorted(set(
        tt["eval_k"] + [retrieval_k]
    ))

    selection_metric = f"recall@{retrieval_k}"

    best_score = float("-inf")
    best_epoch = None
    history = []

    checkpoint_path = artifacts / "two_tower.pt"

    # MLflow is optional
    if args.mlflow:
        import mlflow

        from recsys.training.mlflow_utils import mlflow_run

        context = mlflow_run(
            cfg.mlflow.tracking_uri,
            cfg.mlflow.experiment,
            "two_tower",
        )
    else:
        context = nullcontext()

    with context:

        if args.mlflow:
            mlflow.log_params({
                **tt,
                "device": device,
                "seed": cfg.seed,
                "max_steps": args.max_steps,
            })

        for epoch in range(1, tt["epochs"] + 1):

            started = time.perf_counter()

            loss, samples, steps = train_one_epoch(
                                    model,
                                    users,
                                    items,
                                    optimizer,
                                    batch_size=tt["batch_size"],
                                    generator=generator,
                                    max_steps=args.max_steps,
                                    positive_index=positive_index,
                                )

            train_seconds = time.perf_counter() - started

            # Exact validation retrieval
            started = time.perf_counter()

            recs = recommend_two_tower(
                model,
                users=sorted(truth),
                seen=seen,
                k=max(ks),
            )

            metrics = evaluate_recommendations(
                recs,
                truth,
                ks,
            )

            eval_seconds = time.perf_counter() - started

            result = {
                "epoch": epoch,
                "train_loss": loss,
                "samples": samples,
                "steps": steps,
                "train_seconds": train_seconds,
                "eval_seconds": eval_seconds,
                **metrics,
            }

            history.append(result)

            log.info(
                "Epoch %d/%d | loss=%.6f | recall@10=%.6f "
                "| recall@%d=%.6f | train=%.1fs | eval=%.1fs",
                epoch,
                tt["epochs"],
                loss,
                metrics["recall@10"],
                retrieval_k,
                metrics[selection_metric],
                train_seconds,
                eval_seconds,
            )

            if metrics[selection_metric] > best_score:

                best_score = metrics[selection_metric]
                best_epoch = epoch

                torch.save({
                    "state_dict": {
                        name: value.detach().cpu()
                        for name, value in model.state_dict().items()
                    },
                    "num_users": num_users,
                    "num_items": num_items,
                    "config": tt,
                    "seed": cfg.seed,
                    "max_steps": args.max_steps,
                    "best_epoch": best_epoch,
                    "validation_metrics": metrics,
                }, checkpoint_path)

                log.info(
                    "Saved best checkpoint at epoch %d",
                    epoch,
                )

            if args.mlflow:
                mlflow.log_metrics({
                    "train_loss": loss,
                    **metrics,
                }, step=epoch)

            report = {
                "device": device,
                "seed": cfg.seed,
                "config": tt,
                "max_steps": args.max_steps,
                "training_interactions": len(users),
                "validation_users": len(truth),
                "selection_metric": selection_metric,
                "best_epoch": best_epoch,
                "best_score": best_score,
                "history": history,
            }

            report_path = artifacts / "two_tower_training.json"

            report_path.write_text(
                json.dumps(report, indent=2)
            )

        if args.mlflow:
            mlflow.log_artifact(str(checkpoint_path))
            mlflow.log_artifact(str(report_path))

    log.info(
        "Best epoch=%d | %s=%.6f",
        best_epoch,
        selection_metric,
        best_score,
    )


if __name__ == "__main__":
    train()
