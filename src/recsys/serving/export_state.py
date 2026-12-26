"""Export full user vectors and train+validation seen history for online serving."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix

from recsys.evaluation.evaluate_two_tower import load_two_tower_model
from recsys.models.ranker_artifacts import verify_ranker_bundle
from recsys.retrieval.embedding_archive import EmbeddingArchive, fingerprint
from recsys.serving.state import ServingState
from recsys.utils.config import load_config


@torch.no_grad()
def export_state(checkpoint, processed, archive, output, batch_size=1024):
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    sources = {"checkpoint": checkpoint}
    sources.update({name: processed / f"{name}.parquet"
                    for name in ("user_map", "item_map", "train", "val")})
    for name, path in sources.items():
        if fingerprint(path) != archive.fingerprints[name]:
            raise ValueError(f"Serving export source fingerprint mismatch: {name}")
    model = load_two_tower_model(checkpoint)
    num_users, num_items = archive.num_users, len(archive.item_ids)
    if (model.user_tower.embedding.num_embeddings != num_users
            or model.item_tower.embedding.num_embeddings != num_items):
        raise ValueError("Checkpoint entity counts do not match the archive")
    vectors = torch.cat([
        model.user_embedding(batch) for batch in torch.arange(num_users).split(batch_size)
    ]).numpy()
    np.testing.assert_allclose(vectors[archive.user_ids], archive.user_vectors, atol=1e-6, rtol=1e-5)
    columns = ["userId_idx", "movieId_idx"]
    frames = [pd.read_parquet(processed / f"{split}.parquet", columns=columns)
              for split in ("train", "val")]
    mapped_users = np.concatenate([frame.userId_idx.to_numpy() for frame in frames])
    mapped_items = np.concatenate([frame.movieId_idx.to_numpy() for frame in frames])
    if ((mapped_users < 0).any() or (mapped_users >= num_users).any()
            or (mapped_items < 0).any() or (mapped_items >= num_items).any()):
        raise ValueError("Serving history contains out-of-range IDs")
    history = csr_matrix((np.ones(len(mapped_users), dtype=bool), (mapped_users, mapped_items)),
                         shape=(num_users, num_items))
    history.sort_indices()
    state = ServingState(vectors, history.indptr, history.indices, num_items, archive.fingerprints)
    state.save(output)
    return state


def main():
    cfg = load_config()
    artifacts = Path(cfg.paths.artifacts_dir)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=artifacts / "two_tower.pt")
    parser.add_argument("--embeddings", type=Path, default=artifacts / "embeddings.npz")
    parser.add_argument("--processed-dir", type=Path, default=Path(cfg.paths.processed_dir))
    parser.add_argument("--features-dir", type=Path, default=Path(cfg.paths.features_dir))
    parser.add_argument("--index-path", type=Path, default=Path(cfg.paths.index_path))
    parser.add_argument("--ids-path", type=Path, default=Path(cfg.paths.item_map_path))
    parser.add_argument("--ranker-dir", type=Path, default=artifacts / "ranker_experiment")
    parser.add_argument("--output", type=Path, default=artifacts / "serving_state.npz")
    parser.add_argument("--manifest", type=Path, default=Path(cfg.serving.manifest))
    args = parser.parse_args()
    if args.manifest.exists() or args.output.exists():
        raise FileExistsError("Serving state or manifest already exists")
    archive = EmbeddingArchive.load(args.embeddings)
    paths = {
        "checkpoint": args.checkpoint, "processed": args.processed_dir,
        "features": args.features_dir, "index": args.index_path, "ids": args.ids_path,
        "ranker": args.ranker_dir, "state": args.output,
    }
    for name, path in paths.items():
        if name != "state" and not path.exists():
            raise FileNotFoundError(path)
    verify_ranker_bundle(args.ranker_dir, args.features_dir, archive.fingerprints, args.index_path)
    index_meta = json.loads(args.index_path.with_suffix(args.index_path.suffix + ".json").read_text())
    if (index_meta["source_fingerprints"] != archive.fingerprints
            or index_meta["index_sha256"] != fingerprint(args.index_path)
            or index_meta["ids_sha256"] != fingerprint(args.ids_path)):
        raise ValueError("Index and ID files are incompatible with the serving export")
    state = export_state(args.checkpoint, args.processed_dir, archive, args.output)
    manifest = {
        "version": 1,
        "paths": {name: os.path.relpath(path.resolve(), args.manifest.parent.resolve())
                  for name, path in paths.items()},
        "state_sha256": fingerprint(args.output),
        "history": "train+val",
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    with args.manifest.open("x") as output:
        json.dump(manifest, output, indent=2)
    print(f"Exported {state.num_users} user vectors and {len(state.history_items)} unique seen pairs")


if __name__ == "__main__":
    main()
