import numpy as np
import pandas as pd
import pytest

from recsys.data.id_mapping import original_ids_by_index
from recsys.retrieval.ann_index import ANNIndex
from recsys.retrieval.embedding_archive import EmbeddingArchive, FINGERPRINT_FIELDS
from recsys.retrieval.generate_candidates import generate_candidate_frame, validate_temporal_history


@pytest.fixture
def fixture():
    vectors = np.array([[1, 0], [.8, .6], [0, 1], [-1, 0]], dtype=np.float32)
    archive = EmbeddingArchive(
        item_ids=np.arange(4), item_vectors=vectors,
        user_ids=np.array([1, 0]), user_vectors=np.array([[1, 0], [1, 0]], dtype=np.float32),
        num_users=2, fingerprints={key: "a" * 64 for key in FINGERPRINT_FIELDS})
    index = ANNIndex(2, index_type="FlatIP").build(
        vectors, archive.item_ids, fingerprints=archive.fingerprints)
    users = original_ids_by_index(pd.Series([1, 0], index=[123, 456]))
    items = original_ids_by_index(pd.Series([2, 0, 3, 1], index=[901, 902, 903, 904]))
    return archive, index, users, items


def test_candidates_preserve_id_domains_seen_labels_and_groups(fixture):
    archive, index, users, items = fixture
    frame = generate_candidate_frame(archive, index, {0: {0}, 1: {0}}, {0: {2}, 1: {3}},
                                     users, items, k=2, history_cutoff=100)
    assert frame.userId_idx.tolist() == [0, 0, 1, 1]
    assert frame.userId.tolist() == [456, 456, 123, 123]
    assert frame.movieId_idx.tolist() == [1, 2, 1, 2]
    assert frame.movieId.tolist() == [904, 901, 904, 901]
    assert frame.label.tolist() == [0, 1, 0, 0]  # all-negative group preserved
    assert frame.retrieval_rank.tolist() == [1, 2, 1, 2]
    assert frame.history_cutoff.tolist() == [100] * 4


def test_candidate_rejects_bad_cohort(fixture):
    archive, index, users, items = fixture
    with pytest.raises(ValueError, match="cohort"):
        generate_candidate_frame(archive, index, {}, {0: {2}}, users, items, 2, 100)
    with pytest.raises(ValueError, match="unseen"):
        generate_candidate_frame(archive, index, {0: {0}}, {0: {0}, 1: {3}}, users, items, 2, 100)


def test_temporal_history_checks_mapping_and_cutoff(tmp_path, fixture):
    _, _, users, items = fixture
    columns = ["userId", "userId_idx", "movieId", "movieId_idx", "timestamp"]
    train = pd.DataFrame([(456, 0, 902, 0, 100)], columns=columns)
    val = pd.DataFrame([(456, 0, 901, 2, 101)], columns=columns)
    train.to_parquet(tmp_path / "train.parquet")
    val.to_parquet(tmp_path / "val.parquet")
    assert validate_temporal_history(tmp_path, users, items) == (100, (101, 101))
    val.loc[0, "movieId"] = 902
    val.to_parquet(tmp_path / "val.parquet")
    with pytest.raises(ValueError, match="mapping"):
        validate_temporal_history(tmp_path, users, items)
    val.loc[0, "movieId"] = 901
    val.loc[0, "timestamp"] = 100
    val.to_parquet(tmp_path / "val.parquet")
    with pytest.raises(ValueError, match="precedes|precede"):
        validate_temporal_history(tmp_path, users, items)
