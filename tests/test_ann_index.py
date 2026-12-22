import numpy as np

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