"""Compare learning-to-rank objectives using disjoint validation-query groups."""

from __future__ import annotations

import argparse
import json
import time
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from recsys.data.ranking_features import (
    FEATURE_COLUMNS,
    join_ranking_features,
    snapshot_fingerprints,
)
from recsys.evaluation.metrics import evaluate_recommendations
from recsys.evaluation.protocol import load_validation_sets
from recsys.models.ranker import RankerConfig, XGBRanker
from recsys.retrieval.embedding_archive import fingerprint
from recsys.utils.config import load_config


def load_training_frame(candidates: Path, features: Path, processed: Path):
    candidate_meta_path = candidates.with_suffix(candidates.suffix + ".json")
    candidate_meta = json.loads(candidate_meta_path.read_text())
    feature_meta = json.loads((features / "metadata.json").read_text())
    if candidate_meta["label_split"] != "val":
        raise ValueError("Ranker training requires validation candidates")
    if candidate_meta["candidate_sha256"] != fingerprint(candidates):
        raise ValueError("Candidate artifact fingerprint mismatch")
    if feature_meta["history_cutoff"] != candidate_meta["history_cutoff"]:
        raise ValueError("Candidate and feature snapshot cutoffs differ")
    for name in ("train", "val", "user_map", "item_map"):
        actual = fingerprint(processed / f"{name}.parquet")
        if (actual != feature_meta["source_fingerprints"][name]
                or actual != candidate_meta["source_fingerprints"][name]):
            raise ValueError(f"Incompatible candidate/feature source: {name}")
    cand = pd.read_parquet(candidates)
    if (len(cand) != candidate_meta["rows"]
            or not cand.history_cutoff.eq(candidate_meta["history_cutoff"]).all()):
        raise ValueError("Candidate table does not match its metadata")
    uf = pd.read_parquet(features / "user_features")
    itf = pd.read_parquet(features / "item_features")
    frame = join_ranking_features(cand, uf, itf)
    return frame, candidate_meta


def split_query_groups(frame: pd.DataFrame, seed: int) -> dict[str, list[int]]:
    """Reserve a third user cohort for end-to-end evaluation after selection."""
    users = np.sort(frame.userId_idx.unique())
    if len(users) < 7:
        raise ValueError("Need at least seven distinct query groups")
    rng = np.random.default_rng(seed)
    users = rng.permutation(users)
    train_end = int(len(users) * .70)
    selection_end = train_end + max(1, int(len(users) * .15))
    return {
        "train": sorted(users[:train_end].tolist()),
        "selection": sorted(users[train_end:selection_end].tolist()),
        "holdout": sorted(users[selection_end:].tolist()),
    }


def grouped_frame(frame: pd.DataFrame):
    """Sort by query and retrieval rank so group sizes align with matrix rows."""
    frame = frame.sort_values(["userId_idx", "retrieval_rank"], ignore_index=True)
    if frame.duplicated(["userId_idx", "movieId_idx"]).any():
        raise ValueError("Duplicate candidates within a query group")
    features = frame[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    if not frame["label"].isin([0, 1]).all():
        raise ValueError("Candidate labels must be binary")
    y = frame["label"].to_numpy(dtype=np.int32)
    groups = frame.groupby("userId_idx", sort=False).size().tolist()
    return frame, features, y, groups


def ranked_recommendations(frame: pd.DataFrame, scores: np.ndarray) -> dict[int, list[int]]:
    if scores.shape != (len(frame),) or not np.isfinite(scores).all():
        raise ValueError("Ranking scores must be finite and align with candidates")
    ordered = frame.assign(rank_score=scores).sort_values(
        ["userId_idx", "rank_score", "retrieval_rank"], ascending=[True, False, True])
    return {int(user): group.movieId_idx.tolist() for user, group in ordered.groupby("userId_idx")}


def main() -> None:
    cfg = load_config()
    artifact_dir = Path(cfg.paths.artifacts_dir)
    processed = Path(cfg.paths.processed_dir)
    rc = cfg.model["ranker"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, default=processed / "candidates.parquet")
    parser.add_argument("--features-dir", type=Path, default=Path(cfg.paths.features_dir))
    parser.add_argument("--processed-dir", type=Path, default=processed)
    parser.add_argument("--output-dir", type=Path, default=artifact_dir / "ranker_experiment")
    parser.add_argument("--objectives", nargs="+", choices=["rank:pairwise", "rank:ndcg"],
                        default=["rank:pairwise", "rank:ndcg"])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--mlflow", action="store_true")
    args = parser.parse_args()
    frame, candidate_meta = load_training_frame(args.candidates, args.features_dir, args.processed_dir)
    num_users = len(pd.read_parquet(args.processed_dir / "user_map.parquet"))
    num_items = len(pd.read_parquet(args.processed_dir / "item_map.parquet"))
    _, truth = load_validation_sets(args.processed_dir, num_users, num_items)
    if set(frame.userId_idx.unique()) != set(truth):
        raise ValueError("Candidates are missing eligible validation groups")
    splits = split_query_groups(frame, cfg.seed)
    train, train_features, ytr, gtr = grouped_frame(frame[frame.userId_idx.isin(splits["train"])])
    selection, selection_features, yva, gva = grouped_frame(
        frame[frame.userId_idx.isin(splits["selection"])]
    )
    selection_truth = {user: truth[user] for user in splits["selection"]}
    ks = sorted(set(cfg.model["two_tower"]["eval_k"] + [10, rc["candidates_per_user"]]))
    retrieval = ranked_recommendations(selection, selection.retrieval_score.to_numpy())
    reference = evaluate_recommendations(retrieval, selection_truth, ks)

    args.output_dir.mkdir(parents=True, exist_ok=False)
    with (args.output_dir / "query_splits.json").open("x") as output:
        json.dump({"seed": cfg.seed, "splits": splits}, output, indent=2)
    context: AbstractContextManager[str | None]
    if args.mlflow:
        import mlflow

        from recsys.training.mlflow_utils import mlflow_run
        context = mlflow_run(cfg.mlflow.tracking_uri, cfg.mlflow.experiment, "ranker_comparison")
    else:
        context = nullcontext()

    results = []
    with context:
        for objective in dict.fromkeys(args.objectives):
            config = RankerConfig(
                objective=objective, eval_metric=rc["eval_metric"], max_depth=rc["max_depth"],
                eta=rc["eta"], subsample=rc["subsample"], colsample_bytree=rc["colsample_bytree"],
                num_boost_round=rc["num_boost_round"], early_stopping_rounds=rc["early_stopping_rounds"],
                seed=cfg.seed, nthread=args.threads,
            )
            started = time.perf_counter()
            ranker = XGBRanker(config).fit(train_features, ytr, gtr, selection_features, yva, gva)
            seconds = time.perf_counter() - started
            predictions = ranked_recommendations(selection, ranker.predict(selection_features))
            metrics = evaluate_recommendations(predictions, selection_truth, ks)
            model_path = args.output_dir / f"{objective.replace(':', '_')}.json"
            ranker.save(model_path)
            assert ranker.booster is not None
            result = {
                "objective": objective, "params": config.params(),
                "num_boost_round": config.num_boost_round,
                "early_stopping_rounds": config.early_stopping_rounds,
                "best_iteration": ranker.booster.best_iteration,
                "candidate_ndcg_at_best": float(ranker.booster.best_score),
                "train_seconds": seconds, "selection_metrics": metrics,
                "model": model_path.name,
            }
            results.append(result)
            print(json.dumps(result), flush=True)
            if args.mlflow:
                mlflow.log_metrics({f"{objective.replace(':', '_')}_{key}": value
                                    for key, value in metrics.items()})
                mlflow.log_artifact(str(model_path))
        selected = max(results, key=lambda r: (r["selection_metrics"]["ndcg@10"],
                                               r["selection_metrics"]["recall@10"]))
        selected_model = XGBRanker().load(args.output_dir / selected["model"])
        final_model = args.output_dir / "xgb_ranker.json"
        selected_model.save(final_model)
        report = {
            "version": 1,
            "seed": cfg.seed,
            "xgboost_version": xgb.__version__,
            "feature_columns": FEATURE_COLUMNS,
            "feature_fingerprints": snapshot_fingerprints(args.features_dir),
            "candidate_sha256": candidate_meta["candidate_sha256"],
            "candidate_metadata_sha256": fingerprint(args.candidates.with_suffix(args.candidates.suffix + ".json")),
            "source_fingerprints": candidate_meta["source_fingerprints"],
            "index_sha256": candidate_meta["index_sha256"],
            "history_cutoff": candidate_meta["history_cutoff"],
            "query_splits_sha256": fingerprint(args.output_dir / "query_splits.json"),
            "group_counts": {name: len(users) for name, users in splits.items()},
            "train_rows": len(train), "selection_rows": len(selection),
            "train_positive_rows": int(ytr.sum()), "selection_positive_rows": int(yva.sum()),
            "retrieval_selection_metrics": reference,
            "selection_rule": "highest full-truth selection NDCG@10, then Recall@10",
            "results": results, "selected": selected,
            "ranker_sha256": fingerprint(final_model),
        }
        report_path = args.output_dir / "ranker_report.json"
        with report_path.open("x") as output:
            json.dump(report, output, indent=2)
        if args.mlflow:
            mlflow.log_artifact(str(final_model))
            mlflow.log_artifact(str(report_path))
            mlflow.log_artifact(str(args.output_dir / "query_splits.json"))
    print("Selected:", selected["objective"], flush=True)


if __name__ == "__main__":
    main()
