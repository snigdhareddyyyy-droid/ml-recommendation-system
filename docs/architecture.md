# Architecture and artifact contracts

The system retrieves movies with a PyTorch-trained FAISS index and re-ranks
them using XGBoost. The [README](../README.md#architecture) diagrams show the
offline pipeline and online request path.

## Data, training, and evaluation

1. **Split before filtering.** Preprocessing keeps ratings of 4 or higher and
   creates chronological training, validation, and test splits. The default
   holdout setting gives validation and test separate 30-day windows.
   K-core filtering and contiguous ID maps are learned from training only.
   Validation and test retain users and movies in those maps.
2. **Train and export retrieval.** The two towers produce normalized
   64-dimensional user and movie embeddings. InfoNCE uses in-batch negatives
   and supports masking known positives. Checkpoint selection uses exact
   validation Recall@200. The NumPy export contains all indexed movie vectors
   and the eligible validation user vectors with source fingerprints.
3. **Build the index and candidate groups.** The validation benchmark compares
   exact FAISS FlatIP with IVFFlat, using seen-positive exclusion throughout.
   Retrieval expands search depth when filtering leaves too few candidates
   and can expand IVF probes. The selected local IVF configuration probes all
   32 lists. Validation candidate rows contain both original MovieLens IDs and
   mapped IDs, retrieval rank and score, and an unseen-positive label.
4. **Build historical features and fit the ranker.** Spark uses raw ratings
   through the last training timestamp and writes Parquet user, movie, and
   interaction snapshots. XGBoost uses four user features, four movie
   features, and the retrieval score. Ranker fitting, objective selection, and
   validation holdout use disjoint user groups. The selected model uses
   `rank:ndcg` and saves its best iteration.
5. **Compare on the same cohort.** The evaluator compares exact BPR matrix
   factorization, two-tower retrieval, and retrieval plus re-ranking. The final
   test run used fixed models and excluded training and validation positives.
   The [model card](model_card.md) gives the cohort and metrics.

## Serving artifacts

| Artifact | How it is used |
| --- | --- |
| `data/processed/*_map.parquet` | Translate original MovieLens IDs to internal indices and back. |
| `data/processed/train.parquet`, `val.parquet` | Verify artifact provenance. The history is also used when exporting serving state. |
| Two-tower checkpoint and embedding archive | Generate and verify the offline vectors used by the index and serving state. |
| `retrieval.faiss`, index metadata, and `item_ids.npy` | Search catalog vectors and map results back to movie IDs. |
| `user_features/`, `item_features/`, and feature metadata | Supply the same historical ranking features offline and online. |
| `xgb_ranker.json` and `ranker_report.json` | Score candidates through the best boosting iteration and verify compatibility. |
| `serving_state.npz` and `serving_manifest.json` | Load precomputed user vectors and train-plus-validation seen positives. Resolve paths and verify the bundle on startup. |

The manifest keeps relative paths so a checkout and a mounted deployment can
use the same bundle layout. MLflow registration packages the retrieval and
ranker separately. FastAPI starts from the local or mounted manifest.

## Request path

FastAPI validates the original MovieLens user ID and requested result count.
Known users get FAISS candidates, with seen positives removed when
`exclude_seen` is enabled. The deterministic control arm returns retrieval
order. Treatment uses indexed lookups from the historical Parquet snapshot
and XGBoost to re-rank the same candidates. Unknown users get historical
popularity results. The response uses original movie IDs in every arm.

The worker has an eight-request admission limit by default. Saturation returns
HTTP 503 with `Retry-After`. `/live` checks process liveness and `/ready`
checks verified artifact readiness.

## Deployment and monitoring

Docker Compose runs the API, MLflow, Prometheus, and Grafana. The API mounts data
and artifacts read-only. The Kubernetes Deployment uses separate startup,
readiness, and liveness probes, a read-only bundle claim, and a CPU-based HPA.
The local Kubernetes benchmark used a NodePort and three replicas on one kind
node. See the [measured results](../README.md#verified-results).

Prometheus scrapes the API's `/metrics` for request counts, handler latency,
and readiness. Grafana shows the corresponding live series. The default alerts
cover scrape health, readiness, successful-response p99, and server error rate.

`make drift` is a separate offline comparison of processed training and test
ratings. It writes HTML and JSON reports under `artifacts/monitoring/`. The
standalone exporter can expose the drift summary on localhost port 9300 after
a report exists. The Compose Prometheus config scrapes only live API metrics
and Prometheus itself.
