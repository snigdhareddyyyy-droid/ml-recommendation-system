"""Build grouped, temporally separated ranker candidates from validation queries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from recsys.data.id_mapping import load_mapping, original_ids_by_index
from recsys.evaluation.evaluate_faiss import validation_sets
from recsys.retrieval.ann_index import ANNIndex
from recsys.retrieval.embedding_archive import EmbeddingArchive, fingerprint
from recsys.retrieval.search import search_unseen
from recsys.utils.config import load_config

CANDIDATE_COLUMNS = [
    "userId", "movieId", "userId_idx", "movieId_idx", "retrieval_rank",
    "retrieval_score", "label", "history_cutoff",
]


def validate_temporal_history(processed: Path, users: np.ndarray, items: np.ndarray):
    """Validate mapped/original pairs and find the train-only feature cutoff."""
    limits: dict[str, tuple[int, int]] = {}
    columns = ["userId", "userId_idx", "movieId", "movieId_idx", "timestamp"]
    for split in ("train", "val"):
        earliest: int | None = None
        latest: int | None = None
        source = pq.ParquetFile(processed / f"{split}.parquet")
        for batch in source.iter_batches(batch_size=1_000_000, columns=columns):
            frame = batch.to_pandas()
            for name, inverse in (("userId", users), ("movieId", items)):
                ids = frame[f"{name}_idx"].to_numpy()
                if (not np.issubdtype(ids.dtype, np.integer) or (ids < 0).any()
                        or (ids >= len(inverse)).any()
                        or not np.array_equal(inverse[ids], frame[name].to_numpy())):
                    raise ValueError(f"{split} contains inconsistent {name} mapping")
            timestamps = frame.timestamp.to_numpy()
            if not np.issubdtype(timestamps.dtype, np.integer):
                raise ValueError(f"{split} contains invalid timestamps")
            if len(timestamps):
                batch_min, batch_max = int(timestamps.min()), int(timestamps.max())
                earliest = batch_min if earliest is None else min(earliest, batch_min)
                latest = batch_max if latest is None else max(latest, batch_max)
        if earliest is None or latest is None:
            raise ValueError(f"{split} is empty")
        limits[split] = (earliest, latest)
    if limits["train"][1] >= limits["val"][0]:
        raise ValueError("Training history must strictly precede validation labels")
    return limits["train"][1], limits["val"]


def generate_candidate_frame(archive, index, seen, truth, original_users, original_items,
                             k: int, history_cutoff: int) -> pd.DataFrame:
    if index.fingerprints != archive.fingerprints or not np.array_equal(index.item_ids, archive.item_ids):
        raise ValueError("Index does not match embedding archive")
    if len(original_users) != archive.num_users or len(original_items) != len(archive.item_ids):
        raise ValueError("Mapping cardinality does not match embedding archive")
    return candidate_frame_from_queries(index, archive.user_ids, archive.user_vectors, seen, truth,
                                        original_users, original_items, k, history_cutoff)


def candidate_frame_from_queries(index, query_ids, query_vectors, seen, truth,
                                 original_users, original_items, k, history_cutoff):
    if set(query_ids) != set(truth) or len(query_ids) != len(query_vectors):
        raise ValueError("Embedding queries and eligible label cohort differ")
    rows = []
    for user, vector in zip(query_ids, query_vectors, strict=True):
        user = int(user)
        if not truth[user] or truth[user] & seen.get(user, set()):
            raise ValueError("Candidate labels must be unseen eligible positives")
        result = search_unseen(index, vector, seen.get(user, set()), k)
        if not len(result.items):
            raise ValueError(f"No unseen candidates for eligible user {user}")
        for rank, (item, score) in enumerate(zip(result.items, result.scores, strict=True), 1):
            item = int(item)
            rows.append((int(original_users[user]), int(original_items[item]), user, item, rank,
                         float(score), int(item in truth[user]), history_cutoff))
    return pd.DataFrame(rows, columns=CANDIDATE_COLUMNS).sort_values(
        ["userId_idx", "retrieval_rank"], ignore_index=True)


def main() -> None:
    cfg = load_config()
    artifacts, processed = Path(cfg.paths.artifacts_dir), Path(cfg.paths.processed_dir)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings", type=Path, default=artifacts / "embeddings.npz")
    parser.add_argument("--checkpoint", type=Path, default=artifacts / "two_tower.pt")
    parser.add_argument("--processed-dir", type=Path, default=processed)
    parser.add_argument("--index-path", type=Path, default=Path(cfg.paths.index_path))
    parser.add_argument("--ids-path", type=Path, default=Path(cfg.paths.item_map_path))
    parser.add_argument("--output", type=Path, default=processed / "candidates.parquet")
    parser.add_argument("--top-k", type=int, default=cfg.model["ranker"]["candidates_per_user"])
    args = parser.parse_args()
    archive = EmbeddingArchive.load(args.embeddings)
    seen, truth = validation_sets(archive, args.processed_dir, args.checkpoint)
    index = ANNIndex.load(args.index_path, args.ids_path, expected_fingerprints=archive.fingerprints)
    users = original_ids_by_index(load_mapping(args.processed_dir / "user_map.parquet", archive.num_users))
    items = original_ids_by_index(load_mapping(args.processed_dir / "item_map.parquet", len(archive.item_ids)))
    cutoff, label_window = validate_temporal_history(args.processed_dir, users, items)
    frame = generate_candidate_frame(archive, index, seen, truth, users, items, args.top_k, cutoff)
    metadata_path = args.output.with_suffix(args.output.suffix + ".json")
    if args.output.exists() or metadata_path.exists():
        raise FileExistsError("Candidate output already exists")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as output:
        frame.to_parquet(output, index=False)
    metadata = {
        "version": 1,
        "label_split": "val",
        "history_cutoff": cutoff,
        "label_window": list(label_window),
        "source_fingerprints": archive.fingerprints,
        "index_sha256": fingerprint(args.index_path),
        "index_metadata_sha256": fingerprint(ANNIndex.metadata_path(args.index_path)),
        "candidate_sha256": fingerprint(args.output),
        "top_k": args.top_k,
        "rows": len(frame),
        "groups": int(frame.userId_idx.nunique()),
        "positive_rows": int(frame.label.sum()),
        "groups_with_positives": int(frame.groupby("userId_idx").label.max().sum()),
        "eligible_relevant_items": sum(map(len, truth.values())),
    }
    with metadata_path.open("x") as output:
        json.dump(metadata, output, indent=2)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
