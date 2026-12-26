"""Evaluate FlatIP or persisted FAISS retrieval on the validation cohort."""

import argparse
import json
from pathlib import Path

import numpy as np

from recsys.evaluation.metrics import evaluate_recommendations
from recsys.evaluation.protocol import load_validation_sets
from recsys.retrieval.ann_index import ANNIndex
from recsys.retrieval.embedding_archive import EmbeddingArchive, fingerprint
from recsys.retrieval.search import search_unseen
from recsys.utils.config import load_config


def validation_sets(archive: EmbeddingArchive, processed: Path, checkpoint: Path):
    sources = {"checkpoint": checkpoint}
    sources.update({name: processed / f"{name}.parquet"
                    for name in ("user_map", "item_map", "train", "val")})
    for name, path in sources.items():
        if fingerprint(path) != archive.fingerprints[name]:
            raise ValueError(f"Source fingerprint mismatch: {name}")
    seen, truth = load_validation_sets(processed, archive.num_users, len(archive.item_ids))
    if set(archive.user_ids) != set(truth):
        raise ValueError("Exported user IDs do not match the eligible validation cohort")
    return seen, truth


def exact_reference(archive: EmbeddingArchive) -> ANNIndex:
    return ANNIndex(archive.dim, index_type="FlatIP").build(
        archive.item_vectors, archive.item_ids, fingerprints=archive.fingerprints)


def recommend(index: ANNIndex, archive: EmbeddingArchive, seen: dict[int, set[int]],
              k: int) -> dict[int, list[int]]:
    if index.fingerprints != archive.fingerprints:
        raise ValueError("Index is incompatible with embedding archive")
    if index.item_ids is None or not np.array_equal(index.item_ids, archive.item_ids):
        raise ValueError("Index item IDs do not match embedding archive")
    return {
        int(user): search_unseen(index, vector, seen.get(int(user), set()), k).items.tolist()
        for user, vector in zip(archive.user_ids, archive.user_vectors, strict=True)
    }


def main():
    cfg = load_config()
    artifacts = Path(cfg.paths.artifacts_dir)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings", type=Path, default=artifacts / "embeddings.npz")
    parser.add_argument("--checkpoint", type=Path, default=artifacts / "two_tower.pt")
    parser.add_argument("--processed-dir", type=Path, default=Path(cfg.paths.processed_dir))
    parser.add_argument("--index-path", type=Path)
    parser.add_argument("--ids-path", type=Path)
    parser.add_argument("--nprobe", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if bool(args.index_path) != bool(args.ids_path):
        parser.error("--index-path and --ids-path must be provided together")
    if args.nprobe is not None and args.index_path is None:
        parser.error("--nprobe requires a persisted IVF index")
    archive = EmbeddingArchive.load(args.embeddings)
    seen, truth = validation_sets(archive, args.processed_dir, args.checkpoint)
    if args.index_path:
        index = ANNIndex.load(args.index_path, args.ids_path, nprobe=args.nprobe,
                              expected_fingerprints=archive.fingerprints)
    else:
        index = exact_reference(archive)
    ks = sorted(set(cfg.model["two_tower"]["eval_k"] + [cfg.model["retrieval"]["top_k"]]))
    recs = recommend(index, archive, seen, max(ks))
    report = {
        "split": "val",
        "evaluated_users": len(truth),
        "eligible_relevant_items": sum(map(len, truth.values())),
        "index_type": index.index_type,
        "nlist": index.nlist,
        "nprobe": index.nprobe,
        "metrics": evaluate_recommendations(recs, truth, ks),
    }
    print(json.dumps(report, indent=2))
    if args.output:
        with args.output.open("x") as output:
            json.dump(report, output, indent=2)


if __name__ == "__main__":
    main()
