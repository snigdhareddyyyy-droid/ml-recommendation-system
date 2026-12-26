import numpy as np
import pytest

from recsys.retrieval.ann_index import ANNIndex


def test_ann_search_handles_missing_results():

    embeddings = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [-1.0, 0.0],
    ], dtype=np.float32)

    item_ids = np.array(
        [100, 200, 300],
        dtype=np.int64,
    )

    index = ANNIndex(
        dim=2,
        nlist=1,
        nprobe=1,
    )

    index.build(embeddings, item_ids)

    query = np.array(
        [[1.0, 0.0]],
        dtype=np.float32,
    )

    scores, items = index.search(
        query, top_k=5
    )

    assert items.shape == (1, 5)

    assert items.tolist() == [
        [100, 200, 300, -1, -1]
    ]

    assert np.isneginf(scores[0, 3:]).all()


def test_ann_search_preserves_item_id_mapping():

    embeddings = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [-1.0, 0.0],
    ], dtype=np.float32)

    item_ids = np.array(
        [105, 240, 572],
        dtype=np.int64,
    )

    index = ANNIndex(
        dim=2,
        nlist=1,
        nprobe=1,
    )

    index.build(embeddings, item_ids)

    query = np.array(
        [[0.0, 1.0]],
        dtype=np.float32,
    )

    scores, items = index.search(
        query, top_k=1
    )

    assert items[0, 0] == 240
    assert np.isclose(scores[0, 0], 1.0)

@pytest.mark.parametrize("index_type", ["FlatIP", "IVFFlat"])
def test_index_roundtrip_and_compatibility(tmp_path, index_type):
    vectors = np.eye(3, dtype=np.float32)
    ids = np.array([30, 10, 20], dtype=np.int64)
    settings = {"nlist": 1, "nprobe": 1} if index_type == "IVFFlat" else {}
    fingerprints = {"checkpoint": "a" * 64, "item_map": "b" * 64}
    index = ANNIndex(3, index_type=index_type, **settings).build(
        vectors, ids, fingerprints=fingerprints)
    index_path = tmp_path / "index.faiss"
    ids_path = tmp_path / "ids.npy"
    index.save(index_path, ids_path)
    loaded = ANNIndex.load(index_path, ids_path, expected_fingerprints=fingerprints)
    assert loaded.search(vectors, 1)[1].ravel().tolist() == ids.tolist()
    with pytest.raises(ValueError, match="source fingerprint"):
        ANNIndex.load(index_path, ids_path, expected_fingerprints={"checkpoint": "wrong"})
    with pytest.raises(FileExistsError):
        index.save(index_path, ids_path)
    np.save(ids_path, ids[::-1])
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        ANNIndex.load(index_path, ids_path)


@pytest.mark.parametrize("settings", [
    {"dim": 0}, {"dim": 3, "nlist": 0}, {"dim": 3, "nlist": 2, "nprobe": 3},
    {"dim": 3, "index_type": "FlatIP", "nprobe": 1}, {"dim": 3, "index_type": "other"},
])
def test_invalid_index_settings(settings):
    with pytest.raises(ValueError):
        ANNIndex(**settings)


@pytest.mark.parametrize("vectors,ids", [
    (np.ones((2, 2), dtype=np.float32), np.array([0, 1])),
    (np.eye(3, dtype=np.float32), np.array([0, 1])),
    (np.eye(3, dtype=np.float32), np.array([0, 0, 1])),
    (np.eye(3, dtype=np.float32), np.array([0, -1, 2])),
    (np.zeros((3, 3), dtype=np.float32), np.arange(3)),
    (np.full((3, 3), np.nan, dtype=np.float32), np.arange(3)),
])
def test_invalid_index_inputs(vectors, ids):
    with pytest.raises(ValueError):
        ANNIndex(3, index_type="FlatIP").build(vectors, ids)


def test_nlist_catalog_bounds_and_query_validation():
    vectors = 2 * np.eye(3, dtype=np.float32)
    with pytest.raises(ValueError, match="nlist"):
        ANNIndex(3, nlist=4, nprobe=1).build(vectors, np.arange(3))
    index = ANNIndex(3, index_type="FlatIP").build(vectors, np.arange(3))
    np.testing.assert_array_equal(vectors, 2 * np.eye(3, dtype=np.float32))
    with pytest.raises(ValueError):
        index.search(np.ones((1, 2), dtype=np.float32))
    with pytest.raises(ValueError):
        index.search(vectors, 0)
