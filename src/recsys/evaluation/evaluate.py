"""Compare exact MF, FAISS retrieval and reranking on one eligible cohort."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from recsys.data.id_mapping import load_mapping, original_ids_by_index
from recsys.data.ranking_features import FEATURE_COLUMNS, join_ranking_features
from recsys.evaluation.metrics import evaluate_recommendations
from recsys.evaluation.protocol import load_eval_sets
from recsys.models.ranker import XGBRanker
from recsys.models.ranker_artifacts import verify_ranker_bundle
from recsys.retrieval.ann_index import ANNIndex
from recsys.retrieval.embedding_archive import EmbeddingArchive, fingerprint, validate_vectors
from recsys.retrieval.generate_candidates import candidate_frame_from_queries
from recsys.training.train_ranker import ranked_recommendations
from recsys.utils.config import load_config


def compare_recommendations(models, seen, truth, ks, num_items):
    """Require exactly the same eligible users and unseen, unique recommendations."""
    metrics = {}
    for name, recs in models.items():
        if set(recs) != set(truth):
            raise ValueError(f"{name} has a different evaluation cohort")
        for user, items in recs.items():
            if (len(items) != len(set(items)) or set(items) & seen.get(user, set())
                    or any(item < 0 or item >= num_items for item in items)):
                raise ValueError(f"{name} returned invalid recommendations for user {user}")
        metrics[name] = evaluate_recommendations(recs, truth, ks)
    return metrics


def torch_reference(args, archive, users, seen, k):
    """Isolate PyTorch from FAISS's native runtime."""
    with tempfile.TemporaryDirectory(prefix="recsys-eval-") as temp:
        directory = Path(temp)
        request = {
            "checkpoint": str(args.checkpoint), "mf_checkpoint": str(args.mf_checkpoint),
            "users": users, "seen": {user: sorted(seen.get(user, set())) for user in users},
            "num_users": archive.num_users, "num_items": len(archive.item_ids), "k": k,
        }
        path = directory / "request.json"
        path.write_text(json.dumps(request))
        subprocess.run([sys.executable, "-B", "-m", "recsys.evaluation.torch_reference",
                        str(path), str(directory)], check=True)
        vectors = np.load(directory / "query_vectors.npy", allow_pickle=False)
        recs = {int(user): items for user, items in
                json.loads((directory / "mf_recommendations.json").read_text()).items()}
    validate_vectors(vectors, len(users), archive.dim, "evaluation query vectors")
    return vectors, recs


def main():
    cfg = load_config()
    artifacts = Path(cfg.paths.artifacts_dir)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--processed-dir", type=Path, default=Path(cfg.paths.processed_dir))
    parser.add_argument("--embeddings", type=Path, default=artifacts / "embeddings.npz")
    parser.add_argument("--checkpoint", type=Path, default=artifacts / "two_tower.pt")
    parser.add_argument("--mf-checkpoint", type=Path, default=artifacts / "mf_baseline.pt")
    parser.add_argument("--index-path", type=Path, default=Path(cfg.paths.index_path))
    parser.add_argument("--ids-path", type=Path, default=Path(cfg.paths.item_map_path))
    parser.add_argument("--ranker-dir", type=Path, default=artifacts / "ranker_experiment")
    parser.add_argument("--features-dir", type=Path, default=Path(cfg.paths.features_dir))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.absolute()
    if args.output.exists():
        raise FileExistsError(args.output)
    archive = EmbeddingArchive.load(args.embeddings)
    sources = {"checkpoint": args.checkpoint}
    sources.update({name: args.processed_dir / f"{name}.parquet"
                    for name in ("train", "val", "user_map", "item_map")})
    for name, path in sources.items():
        if archive.fingerprints[name] != fingerprint(path):
            raise ValueError(f"Source fingerprint mismatch: {name}")
    report = verify_ranker_bundle(args.ranker_dir, args.features_dir, archive.fingerprints, args.index_path)
    splits_path = args.ranker_dir / "query_splits.json"
    if report["query_splits_sha256"] != fingerprint(splits_path):
        raise ValueError("Ranker query splits fingerprint mismatch")
    splits = json.loads(splits_path.read_text())["splits"]
    index = ANNIndex.load(args.index_path, args.ids_path, expected_fingerprints=archive.fingerprints)
    if not np.array_equal(index.item_ids, archive.item_ids):
        raise ValueError("Index catalog IDs do not match the archive")
    if args.split == "test":
        import pyarrow.compute as pc
        import pyarrow.parquet as pq

        val_end = pc.max(pq.read_table(args.processed_dir / "val.parquet", columns=["timestamp"])["timestamp"]).as_py()
        test_start = pc.min(pq.read_table(args.processed_dir / "test.parquet", columns=["timestamp"])["timestamp"]).as_py()
        if val_end is None or test_start is None or test_start <= val_end:
            raise ValueError("Final test labels must strictly follow validation history")
    seen, truth = load_eval_sets(args.processed_dir, archive.num_users, len(archive.item_ids), args.split)
    if args.split == "val":
        if set(splits["holdout"]) & (set(splits["train"]) | set(splits["selection"])):
            raise ValueError("Ranker holdout overlaps fitting or selection users")
        truth = {user: truth[user] for user in splits["holdout"]}
    users = sorted(truth)
    k = cfg.model["retrieval"]["top_k"]
    ks = sorted(set(cfg.model["two_tower"]["eval_k"] + [k]))
    if max(ks) > k:
        raise ValueError("Evaluation cutoff exceeds retrieval candidate count")
    vectors, mf = torch_reference(args, archive, users, seen, k)
    original_users = original_ids_by_index(load_mapping(sources["user_map"], archive.num_users))
    original_items = original_ids_by_index(load_mapping(sources["item_map"], len(archive.item_ids)))
    candidates = candidate_frame_from_queries(
        index, users, vectors, seen, truth, original_users, original_items, k, report["history_cutoff"])
    retrieval = ranked_recommendations(candidates, candidates.retrieval_score.to_numpy())
    frame = join_ranking_features(candidates, pd.read_parquet(args.features_dir / "user_features"),
                                  pd.read_parquet(args.features_dir / "item_features"))
    ranker = XGBRanker().load(args.ranker_dir / "xgb_ranker.json")
    ranked = ranked_recommendations(frame, ranker.predict(frame[FEATURE_COLUMNS].to_numpy(np.float32)))
    metrics = compare_recommendations({"mf": mf, "retrieval": retrieval, "retrieval_ranker": ranked},
                                       seen, truth, ks, len(archive.item_ids))
    result = {
        "split": args.split, "cohort": "ranker_holdout" if args.split == "val" else "all_eligible_test",
        "users": len(users), "eligible_relevant_items": sum(map(len, truth.values())),
        "history": "train" if args.split == "val" else "train+val",
        "feature_cutoff": report["history_cutoff"], "k": k,
        "candidate_rows": len(candidates), "ranker_objective": report["selected"]["objective"],
        "mf_checkpoint_sha256": fingerprint(args.mf_checkpoint),
        "source_fingerprints": archive.fingerprints,
        "index_sha256": report["index_sha256"], "ranker_sha256": report["ranker_sha256"],
        "metrics": metrics,
    }
    if args.split == "test":
        result["test_sha256"] = fingerprint(args.processed_dir / "test.parquet")
    print(json.dumps(result, indent=2))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        json.dump(result, output, indent=2)


if __name__ == "__main__":
    main()
