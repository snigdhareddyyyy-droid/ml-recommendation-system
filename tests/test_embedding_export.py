from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch

from recsys.models.two_tower import TwoTower
from recsys.retrieval.embedding_archive import EmbeddingArchive, fingerprint
from recsys.retrieval.export_embeddings import export_embeddings, load_mapping


@pytest.fixture
def inputs(tmp_path):
    model = TwoTower(3, 4, embedding_dim=2, user_hidden=[2], item_hidden=[2], dropout=0)
    # Use a fixed nonzero output to avoid incidental zero vectors.
    with torch.no_grad():
        for tower in (model.user_tower, model.item_tower):
            tower.mlp[-1].weight.zero_()
            tower.mlp[-1].bias.copy_(torch.tensor([3.0, 4.0]))
    checkpoint = tmp_path / "model.pt"
    torch.save({
        "state_dict": model.state_dict(), "num_users": 3, "num_items": 4,
        "config": {"embedding_dim": 2, "user_hidden": [2], "item_hidden": [2],
                   "dropout": 0, "temperature": 0.07},
    }, checkpoint)
    pd.Series([2, 0, 1], index=[100, 200, 300], name="idx").to_frame().to_parquet(
        tmp_path / "user_map.parquet")
    pd.Series([3, 0, 2, 1], index=[501, 502, 503, 504], name="idx").to_frame().to_parquet(
        tmp_path / "item_map.parquet")
    columns = ["userId_idx", "movieId_idx"]
    pd.DataFrame([(0, 0), (1, 1), (2, 2)], columns=columns).to_parquet(tmp_path / "train.parquet")
    pd.DataFrame([(0, 0), (0, 2), (1, 1)], columns=columns).to_parquet(tmp_path / "val.parquet")
    return checkpoint, tmp_path, tmp_path / "embeddings.npz"


def test_export_roundtrip(inputs):
    checkpoint, directory, output = inputs
    exported = export_embeddings(*inputs, batch_size=2)
    loaded = EmbeddingArchive.load(output)
    assert loaded.item_vectors.shape == (4, 2)
    assert loaded.user_vectors.shape == (1, 2)
    assert loaded.item_ids.tolist() == [0, 1, 2, 3]
    assert loaded.user_ids.tolist() == [0]  # user 1 has only a repeated positive
    np.testing.assert_allclose(loaded.item_vectors, np.tile([.6, .8], (4, 1)))
    np.testing.assert_allclose(loaded.user_vectors, [[.6, .8]])
    assert loaded.fingerprints == exported.fingerprints
    assert loaded.fingerprints["checkpoint"] == fingerprint(checkpoint)
    assert loaded.fingerprints["item_map"] == fingerprint(directory / "item_map.parquet")
    with pytest.raises(FileExistsError):
        export_embeddings(*inputs)


@pytest.mark.parametrize("field,value", [
    ("item_vectors", np.ones((4, 2), dtype=np.float32)),
    ("item_vectors", np.zeros((4, 3), dtype=np.float32)),
    ("user_vectors", np.array([[np.nan, 1]], dtype=np.float32)),
    ("user_ids", np.array([3])),
    ("item_ids", np.array([0, 0, 2, 3])),
    ("item_ids", np.arange(4, dtype=np.float32)),
])
def test_invalid_archive(inputs, field, value):
    archive = export_embeddings(*inputs)
    with pytest.raises(ValueError):
        replace(archive, **{field: value}).validate()


def test_invalid_mapping_and_batch(inputs):
    _, directory, _ = inputs
    with pytest.raises(ValueError):
        export_embeddings(*inputs, batch_size=0)
    with pytest.raises(ValueError, match="checkpoint"):
        load_mapping(directory / "item_map.parquet", 3)
    pd.DataFrame({"idx": [0, 0, 2, 3]}, index=[10, 11, 12, 13]).to_parquet(
        directory / "item_map.parquet")
    with pytest.raises(ValueError, match="duplicate"):
        export_embeddings(*inputs)
