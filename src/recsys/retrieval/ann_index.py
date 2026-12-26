"""FAISS flat and IVF inner-product indexes with validated artifact metadata."""

from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np

from recsys.retrieval.embedding_archive import fingerprint, validate_ids


def positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int | np.integer) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def normalized_vectors(vectors: np.ndarray, dim: int) -> np.ndarray:
    if vectors.ndim != 2 or vectors.shape[1] != dim or not len(vectors):
        raise ValueError(f"Vectors must be a nonempty matrix of dimension {dim}")
    if not np.issubdtype(vectors.dtype, np.floating):
        raise ValueError("Vectors must have floating-point dtype")
    vectors = np.array(vectors, dtype=np.float32, order="C", copy=True)
    norms = np.linalg.norm(vectors, axis=1)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("Vectors must be finite and nonzero")
    faiss.normalize_L2(vectors)
    return vectors


class ANNIndex:
    def __init__(self, dim: int, nlist: int | None = None, nprobe: int | None = None,
                 *, index_type: str = "IVFFlat"):
        self.dim = positive_int(dim, "dim")
        if index_type not in {"FlatIP", "IVFFlat"}:
            raise ValueError(f"Unsupported index type: {index_type}")
        self.index_type = index_type
        self.nlist = None
        self.nprobe = None
        if index_type == "IVFFlat":
            self.nlist = positive_int(4096 if nlist is None else nlist, "nlist")
            self.nprobe = positive_int(min(64, self.nlist) if nprobe is None else nprobe, "nprobe")
            if self.nprobe > self.nlist:
                raise ValueError("nprobe must not exceed nlist")
        elif nlist is not None or nprobe is not None:
            raise ValueError("nlist and nprobe apply only to IVFFlat")
        self.index: faiss.Index | None = None
        self.item_ids: np.ndarray | None = None
        self.fingerprints: dict[str, str] = {}

    def build(self, embeddings: np.ndarray, item_ids: np.ndarray, *,
              fingerprints: dict[str, str] | None = None) -> ANNIndex:
        vectors = normalized_vectors(embeddings, self.dim)
        validate_ids(item_ids, "item_ids")
        if len(item_ids) != len(vectors) or (item_ids > np.iinfo(np.int64).max).any():
            raise ValueError("Each vector must have one valid int64 item ID")
        if self.index_type == "FlatIP":
            index = faiss.IndexFlatIP(self.dim)
        else:
            assert self.nlist is not None and self.nprobe is not None
            if self.nlist > len(vectors):
                raise ValueError("nlist must not exceed the number of vectors")
            quantizer = faiss.IndexFlatIP(self.dim)
            index = faiss.IndexIVFFlat(quantizer, self.dim, self.nlist, faiss.METRIC_INNER_PRODUCT)
            index.train(vectors)
            index.nprobe = self.nprobe
        index.add(vectors)
        self.index = index
        self.item_ids = item_ids.astype(np.int64, copy=True)
        self.fingerprints = dict(fingerprints or {})
        return self

    def search(self, queries: np.ndarray, top_k: int = 200, *,
               nprobe: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        if self.index is None or self.item_ids is None:
            raise RuntimeError("Index must be built or loaded before searching")
        top_k = positive_int(top_k, "top_k")
        queries = normalized_vectors(queries, self.dim)
        params = None
        if nprobe is not None:
            if self.nlist is None:
                raise ValueError("nprobe applies only to IVFFlat")
            nprobe = positive_int(nprobe, "nprobe")
            if nprobe > self.nlist:
                raise ValueError("nprobe must not exceed nlist")
            params = faiss.SearchParametersIVF()
            params.nprobe = nprobe
        scores, idx = self.index.search(queries, top_k, params=params)
        valid = (idx >= 0) & (idx < len(self.item_ids))
        mapped_ids = np.full(idx.shape, -1, dtype=np.int64)
        mapped_ids[valid] = self.item_ids[idx[valid]]
        scores[~valid] = -np.inf
        return scores, mapped_ids

    def set_nprobe(self, nprobe: int) -> None:
        if self.nlist is None:
            raise ValueError("nprobe applies only to IVFFlat")
        nprobe = positive_int(nprobe, "nprobe")
        if nprobe > self.nlist:
            raise ValueError("nprobe must not exceed nlist")
        self.nprobe = nprobe
        if self.index is not None:
            self.index.nprobe = nprobe

    @staticmethod
    def metadata_path(index_path: Path) -> Path:
        return index_path.with_suffix(index_path.suffix + ".json")

    def save(self, index_path: str | Path, ids_path: str | Path) -> None:
        if self.index is None or self.item_ids is None:
            raise RuntimeError("Index must be built before saving")
        index_path, ids_path = Path(index_path), Path(ids_path)
        metadata_path = self.metadata_path(index_path)
        paths = (index_path, ids_path, metadata_path)
        if len({path.resolve() for path in paths}) != 3:
            raise ValueError("Index, IDs and metadata need distinct paths")
        for path in paths:
            if path.exists():
                raise FileExistsError(path)
            path.parent.mkdir(parents=True, exist_ok=True)
        with index_path.open("xb") as output:
            output.write(faiss.serialize_index(self.index).tobytes())
        with ids_path.open("xb") as output:
            np.save(output, self.item_ids, allow_pickle=False)
        metadata = {
            "version": 1,
            "index_type": self.index_type,
            "dim": self.dim,
            "count": len(self.item_ids),
            "nlist": self.nlist,
            "nprobe": self.nprobe,
            "index_sha256": fingerprint(index_path),
            "ids_sha256": fingerprint(ids_path),
            "source_fingerprints": self.fingerprints,
        }
        with metadata_path.open("x", encoding="utf-8") as output:
            json.dump(metadata, output, indent=2)

    @classmethod
    def load(cls, index_path: str | Path, ids_path: str | Path, nprobe: int | None = None,
             *, expected_fingerprints: dict[str, str] | None = None) -> ANNIndex:
        index_path, ids_path = Path(index_path), Path(ids_path)
        with cls.metadata_path(index_path).open(encoding="utf-8") as source:
            metadata = json.load(source)
        if metadata["version"] != 1:
            raise ValueError("Unsupported index metadata version")
        if (metadata["index_sha256"] != fingerprint(index_path)
                or metadata["ids_sha256"] != fingerprint(ids_path)):
            raise ValueError("Index or ID artifact fingerprint mismatch")
        obj = cls(metadata["dim"], metadata["nlist"], metadata["nprobe"],
                  index_type=metadata["index_type"])
        obj.fingerprints = metadata["source_fingerprints"]
        if expected_fingerprints is not None:
            for name, value in expected_fingerprints.items():
                if obj.fingerprints.get(name) != value:
                    raise ValueError(f"Index source fingerprint mismatch: {name}")
        index = faiss.read_index(str(index_path))
        ids = np.load(ids_path, allow_pickle=False)
        validate_ids(ids, "item_ids")
        if ids.dtype != np.int64 or index.ntotal != metadata["count"] or len(ids) != index.ntotal:
            raise ValueError("Index and ID counts or ID dtype do not match metadata")
        if index.d != obj.dim or index.metric_type != faiss.METRIC_INNER_PRODUCT:
            raise ValueError("Index dimension or metric does not match metadata")
        if obj.index_type == "IVFFlat":
            if not isinstance(index, faiss.IndexIVFFlat) or index.nlist != obj.nlist or not index.is_trained:
                raise ValueError("IVF index does not match metadata")
        elif not isinstance(index, faiss.IndexFlatIP):
            raise ValueError("Flat index does not match metadata")
        obj.index = index
        obj.item_ids = ids
        if obj.nprobe is not None:
            obj.set_nprobe(obj.nprobe if nprobe is None else nprobe)
        elif nprobe is not None:
            raise ValueError("nprobe applies only to IVFFlat")
        return obj
