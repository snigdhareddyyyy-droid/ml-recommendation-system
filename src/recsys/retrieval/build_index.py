"""Build a FAISS index from previously exported NumPy vectors."""

import argparse
from pathlib import Path

from recsys.retrieval.ann_index import ANNIndex
from recsys.retrieval.embedding_archive import EmbeddingArchive
from recsys.utils.config import load_config
from recsys.utils.logging import get_logger

log = get_logger(__name__)


def main() -> None:
    cfg = load_config()
    rcfg = cfg.model["retrieval"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings", type=Path,
                        default=Path(cfg.paths.artifacts_dir) / "embeddings.npz")
    args = parser.parse_args()

    archive = EmbeddingArchive.load(args.embeddings)
    index = ANNIndex(archive.dim, nlist=rcfg["nlist"], nprobe=rcfg["nprobe"])
    index.build(archive.item_vectors, archive.item_ids)
    index.save(cfg.paths.index_path, cfg.paths.item_map_path)
    log.info("Wrote FAISS index to %s", cfg.paths.index_path)


if __name__ == "__main__":
    main()
