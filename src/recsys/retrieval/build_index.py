"""Build a FAISS index from previously exported NumPy vectors."""

import argparse
from pathlib import Path

from recsys.retrieval.ann_index import ANNIndex
from recsys.retrieval.embedding_archive import EmbeddingArchive, fingerprint
from recsys.utils.config import load_config
from recsys.utils.logging import get_logger

log = get_logger(__name__)


def main() -> None:
    cfg = load_config()
    rcfg = cfg.model["retrieval"]
    artifacts = Path(cfg.paths.artifacts_dir)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings", type=Path, default=artifacts / "embeddings.npz")
    parser.add_argument("--checkpoint", type=Path, default=artifacts / "two_tower.pt")
    parser.add_argument("--processed-dir", type=Path, default=Path(cfg.paths.processed_dir))
    parser.add_argument("--index-path", type=Path, default=Path(cfg.paths.index_path))
    parser.add_argument("--ids-path", type=Path, default=Path(cfg.paths.item_map_path))
    parser.add_argument("--index-type", choices=["FlatIP", "IVFFlat"], default=rcfg["index_type"])
    parser.add_argument("--nlist", type=int)
    parser.add_argument("--nprobe", type=int)
    args = parser.parse_args()

    archive = EmbeddingArchive.load(args.embeddings)
    sources = {
        "checkpoint": args.checkpoint,
        "user_map": args.processed_dir / "user_map.parquet",
        "item_map": args.processed_dir / "item_map.parquet",
        "train": args.processed_dir / "train.parquet",
        "val": args.processed_dir / "val.parquet",
    }
    for name, path in sources.items():
        if fingerprint(path) != archive.fingerprints[name]:
            raise ValueError(f"Embedding export source fingerprint mismatch: {name}")

    nlist, nprobe = args.nlist, args.nprobe
    if args.index_type == "IVFFlat":
        nlist = rcfg["nlist"] if nlist is None else nlist
        nprobe = min(rcfg["nprobe"], nlist) if nprobe is None else nprobe
    index = ANNIndex(archive.dim, nlist=nlist, nprobe=nprobe, index_type=args.index_type)
    index.build(archive.item_vectors, archive.item_ids, fingerprints=archive.fingerprints)
    index.save(args.index_path, args.ids_path)
    log.info("Wrote %s index to %s", args.index_type, args.index_path)


if __name__ == "__main__":
    main()
