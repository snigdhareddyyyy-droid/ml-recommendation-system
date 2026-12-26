"""Register the verified retrieval and best-iteration ranker as MLflow models."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow.models import ModelSignature
from mlflow.types import ColSpec, Schema

from recsys.retrieval.ann_index import ANNIndex, positive_int
from recsys.retrieval.search import search_unseen
from recsys.serving.state import ServingState
from recsys.utils.config import load_config
from recsys.training.mlflow_utils import register_logged_model


class RetrievalModel(mlflow.pyfunc.PythonModel):
    """Serve original-ID neighbors from a self-contained retrieval artifact."""

    def load_context(self, context):
        paths = context.artifacts
        self.state = ServingState.load(Path(paths["state"]))
        self.index = ANNIndex.load(paths["index"], paths["ids"], expected_fingerprints=self.state.fingerprints)
        with np.load(paths["mapping"], allow_pickle=False) as data:
            self.users = {int(user): mapped for mapped, user in enumerate(data["users"])}
            self.items = data["items"]
            self.popular_ids = data["popular_ids"]
            self.popular_scores = data["popular_scores"]
            self.top_k = int(data["top_k"].item())

    def predict(self, context, model_input):
        if not {"user_id", "k", "exclude_seen"} <= set(model_input.columns):
            raise ValueError("Expected user_id, k and exclude_seen columns")
        rows = []
        for request in model_input.itertuples(index=False):
            user = request.user_id
            k = positive_int(request.k, "k")
            if (not isinstance(user, (int, np.integer)) or isinstance(user, bool)
                    or user < 0 or k > self.top_k):
                raise ValueError("Invalid original user ID or retrieval depth")
            if not isinstance(request.exclude_seen, (bool, np.bool_)):
                raise ValueError("exclude_seen must be Boolean")
            if user not in self.users:
                items, scores = self.popular_ids[:k], self.popular_scores[:k]
            else:
                mapped = self.users[user]
                seen = self.state.seen(mapped) if request.exclude_seen else set()
                # Search at the same depth as the online control path.
                result = search_unseen(self.index, self.state.user_vectors[mapped], seen, self.top_k)
                items, scores = self.items[result.items[:k]], result.scores[:k]
            rows.append({"user_id": int(user), "item_ids": items.tolist(), "scores": scores.tolist()})
        return pd.DataFrame(rows)


def inference_booster(booster):
    """Persist only the trees used by best-iteration inference."""
    best = booster.attr("best_iteration")
    return booster[:int(best) + 1] if best is not None else booster


def register_bundle(manifest_path, tracking_uri, experiment, retrieval_name, ranker_name, artifact_root=None):
    import mlflow.xgboost
    from recsys.data.ranking_features import FEATURE_COLUMNS
    from recsys.retrieval.embedding_archive import fingerprint
    from recsys.serving.recommender import Recommender

    rec = Recommender(load_config()).load(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    paths = {name: manifest_path.parent / path for name, path in manifest["paths"].items()}
    tags = {f"source_{name}": value for name, value in rec.state.fingerprints.items()}
    tags["state_sha256"] = manifest["state_sha256"]
    tags["index_sha256"] = fingerprint(paths["index"])
    tags["ranker_sha256"] = fingerprint(paths["ranker"] / "xgb_ranker.json")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    if artifact_root is not None and mlflow.get_experiment_by_name(experiment) is None:
        artifact_root.mkdir(parents=True, exist_ok=True)
        mlflow.create_experiment(experiment, artifact_location=artifact_root.resolve().as_uri())
    mlflow.set_experiment(experiment)
    with tempfile.TemporaryDirectory(prefix="recsys-registry-") as temporary:
        mapping = Path(temporary) / "mapping.npz"
        users = [user for user, _ in sorted(rec.user_map.items(), key=lambda row: row[1])]
        np.savez(mapping, users=np.asarray(users, dtype=np.int64), items=rec.original_items,
                 popular_ids=rec.popular_items, popular_scores=rec.popular_scores, top_k=rec.top_k)
        k = min(10, rec.top_k)
        example = pd.DataFrame({"user_id": [users[0], max(users) + 1], "k": [k, k],
                                "exclude_seen": [True, True]})
        with mlflow.start_run(run_name="verified_serving_bundle") as run:
            mlflow.set_tags(tags)
            retrieval = mlflow.pyfunc.log_model(
                artifact_path="retrieval", python_model=RetrievalModel(),
                artifacts={
                    "state": str(paths["state"]), "index": str(paths["index"]), "ids": str(paths["ids"]),
                    "index_metadata": str(ANNIndex.metadata_path(paths["index"])), "mapping": str(mapping),
                },
                code_path=[str(Path(__file__).resolve().parents[1])],
                input_example=example,
                signature=ModelSignature(inputs=Schema([
                    ColSpec("long", "user_id"), ColSpec("long", "k"),
                    ColSpec("boolean", "exclude_seen"),
                ])),
                pip_requirements=["mlflow==2.11.3", "setuptools==80.9.0", "faiss-cpu==1.8.0",
                                  "numpy==1.26.4", "pandas==2.2.1", "pyarrow==15.0.2"],
            )
            ranker = mlflow.xgboost.log_model(
                inference_booster(rec.ranker.booster), artifact_path="ranker", model_format="json",
                input_example=np.zeros((1, len(FEATURE_COLUMNS)), dtype=np.float32),
                metadata={"feature_columns": FEATURE_COLUMNS},
                pip_requirements=["mlflow==2.11.3", "setuptools==80.9.0", "xgboost==2.0.3",
                                  "numpy==1.26.4"],
            )
            retrieved = mlflow.pyfunc.load_model(retrieval.model_uri).predict(example)
            for row in retrieved.itertuples(index=False):
                expected = rec.recommend(row.user_id, k, "control", True)
                if row.item_ids != [item for item, _ in expected]:
                    raise ValueError("Logged retrieval item IDs differ from the serving bundle")
                np.testing.assert_allclose(row.scores, [score for _, score in expected], atol=1e-6)
            items, scores = rec.retrieve(users[0])
            features = rec.features.assemble(users[0], items, scores)
            logged_scores = mlflow.pyfunc.load_model(ranker.model_uri).predict(features)
            np.testing.assert_allclose(logged_scores, rec.ranker.predict(features), atol=1e-7)
            registered_retrieval = register_logged_model(retrieval.model_uri, retrieval_name, tags)
            registered_ranker = register_logged_model(ranker.model_uri, ranker_name, tags)
            return {
                "tracking_uri": tracking_uri, "run_id": run.info.run_id,
                "retrieval": {"name": registered_retrieval.name, "version": registered_retrieval.version},
                "ranker": {"name": registered_ranker.name, "version": registered_ranker.version},
                "provenance": tags, "verified_prediction_parity": True,
            }


def main():
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path(
        os.getenv("RECSYS_SERVING_MANIFEST", cfg.serving.manifest)))
    parser.add_argument("--tracking-uri", default=os.getenv("MLFLOW_TRACKING_URI", cfg.mlflow.tracking_uri))
    parser.add_argument("--artifact-root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output:
        if args.output.exists():
            raise FileExistsError(args.output)
        args.output.parent.mkdir(parents=True, exist_ok=True)
    result = register_bundle(args.manifest, args.tracking_uri, cfg.mlflow.experiment,
                             cfg.mlflow.registered_retrieval_model, cfg.mlflow.registered_ranker_model,
                             args.artifact_root)
    report = json.dumps(result, indent=2)
    print(report)
    if args.output:
        with args.output.open("x") as output:
            output.write(report + "\n")


if __name__ == "__main__":
    main()
