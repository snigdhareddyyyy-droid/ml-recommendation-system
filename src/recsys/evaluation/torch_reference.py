"""PyTorch-only worker for exact MF neighbors and two-tower query vectors."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from recsys.evaluation.evaluate_mf import load_mf_model, recommend_mf
from recsys.evaluation.evaluate_two_tower import load_two_tower_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    request = json.loads(args.request.read_text())
    users = request["users"]
    seen = {int(user): set(items) for user, items in request["seen"].items()}
    mf = load_mf_model(Path(request["mf_checkpoint"]))
    tower = load_two_tower_model(Path(request["checkpoint"]))
    counts = (request["num_users"], request["num_items"])
    if (mf.user_emb.num_embeddings, mf.item_emb.num_embeddings) != counts:
        raise ValueError("MF checkpoint entity counts differ from retrieval mappings")
    if (tower.user_tower.embedding.num_embeddings, tower.item_tower.embedding.num_embeddings) != counts:
        raise ValueError("Two-tower checkpoint entity counts differ from mappings")
    with torch.no_grad():
        vectors = torch.cat([
            tower.user_embedding(batch) for batch in torch.tensor(users).split(1024)
        ]).numpy()
    recs = recommend_mf(mf, users, seen, request["k"])
    np.save(args.output / "query_vectors.npy", vectors, allow_pickle=False)
    (args.output / "mf_recommendations.json").write_text(json.dumps(recs))


if __name__ == "__main__":
    main()
