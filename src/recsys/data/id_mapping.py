"""Read and validate MovieLens original-to-mapped ID tables."""

from pathlib import Path

import numpy as np
import pandas as pd

from recsys.retrieval.embedding_archive import validate_ids


def load_mapping(path: Path, expected_count: int) -> pd.Series:
    frame = pd.read_parquet(path)
    if list(frame.columns) != ["idx"] or len(frame) != expected_count:
        raise ValueError(f"Mapping does not match checkpoint: {path}")
    validate_ids(frame.index.to_numpy(), "original IDs")
    validate_ids(frame.idx.to_numpy(), "mapped IDs", expected_count)
    return frame.idx



def original_ids_by_index(mapping: pd.Series) -> np.ndarray:
    """Return original IDs indexed by the corresponding contiguous model ID."""
    validate_ids(mapping.index.to_numpy(), "original IDs")
    validate_ids(mapping.to_numpy(), "mapped IDs", len(mapping))
    return mapping.sort_values().index.to_numpy(dtype=np.int64)
