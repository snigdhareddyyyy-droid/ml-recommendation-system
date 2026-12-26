# MovieLens Recommendation System

[![CI status on main](https://github.com/snigdhareddyyyy-droid/ml-recommendation-system/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/snigdhareddyyyy-droid/ml-recommendation-system/actions/workflows/ci.yml)

An end-to-end movie recommender built on **MovieLens-25M**. Given a MovieLens
user ID, the FastAPI service retrieves up to **200 candidate movies** with
FAISS and returns the top `k` movie IDs and scores. The treatment arm uses
XGBoost to re-rank the candidates.

[Architecture](#architecture) · [Tech stack](#tech-stack) · [Verified results](#verified-results) · [Quickstart](#quickstart)

## Architecture

The system has two parts. The **offline pipeline** trains the models and
exports a compatible serving bundle. The **online API** loads that bundle and
answers requests using precomputed vectors and historical features.

### Offline training and artifact preparation

```mermaid
flowchart TD
    ratings["MovieLens-25M ratings"] --> splits["Chronological train, validation and test splits"]
    splits -->|Training positives| towers["PyTorch user and item towers"]
    towers --> search["Normalized vectors and FAISS index"]
    ratings --> snapshot["Spark user and item feature snapshot"]
    splits -->|Training cutoff| snapshot
    search --> candidates["Seen-aware candidate groups"]
    splits -->|Validation labels| candidates
    candidates --> ranker["Grouped XGBoost ranker"]
    snapshot --> ranker
    search --> bundle["Serving bundle and manifest"]
    snapshot --> bundle
    ranker --> bundle
```

1. **Prepare data.** Treat ratings of 4 or higher as positive interactions.
   Split by time and fit the user and movie ID maps on training data.
2. **Train retrieval.** Learn normalized 64-dimensional user and movie vectors
   with a PyTorch two-tower model. Mask known positives during contrastive
   training and select the best checkpoint on validation. Export the item
   vectors for FAISS. Benchmark `IndexIVFFlat` against exact `IndexFlatIP`
   retrieval. The selected configuration probes all 32 lists on this catalog.
3. **Train ranking.** Spark computes historical activity, recency, popularity
   and rating features up to the training cutoff. Join these Parquet features
   and the retrieval score to candidates grouped by user. Select the
   `rank:ndcg` XGBoost model on separate validation user groups.
4. **Package serving artifacts.** Export precomputed user vectors, seen-positive
   history, ID maps, the FAISS index, the feature snapshot, and the ranker.
   The manifest ties those files together, and the API verifies their
   fingerprints at startup.

Bayesian Personalized Ranking (BPR) matrix factorization is the exact
offline baseline for the full pipeline.

### Online recommendation request

```mermaid
flowchart TD
    request["POST /recommend"] --> known{"Known user ID?"}
    known -->|No| popular["Recommend historically popular movies"]
    known -->|Yes| retrieve["Look up user vector and retrieve FAISS candidates"]
    retrieve --> seen["Optionally exclude seen positives and refill"]
    seen --> experiment{"Deterministic A/B assignment"}
    experiment -->|Control| keep["Keep FAISS retrieval order"]
    experiment -->|Treatment| rerank["Look up features and score with XGBoost"]
    keep --> response["Return top-k original movie IDs and scores"]
    rerank --> response
    popular --> response
```

Precomputed vectors let the inference worker serve requests without running
PyTorch. MLflow registration is optional. The API loads its serving bundle from
the local filesystem or a read-only mount. See the [architecture guide](docs/architecture.md)
for artifact paths, compatibility checks, and monitoring.

## Tech stack

| Layer | Tools | Role in this project |
| --- | --- | --- |
| Data preparation and storage | Python, pandas, NumPy, PyArrow, Parquet | Prepare chronological splits and ID maps. Store features as Parquet and vectors as NumPy files. |
| Historical features | Apache Spark via PySpark | Aggregate user activity and movie statistics at a fixed historical cutoff. |
| Retrieval training | PyTorch | Train the user and item towers and the BPR matrix-factorization baseline. |
| Vector search | FAISS | Compute exact FlatIP neighbors for evaluation and search an IVFFlat index for serving. |
| Re-ranking | XGBoost | Learn to order candidates using retrieval scores and historical user and movie features. |
| Model registry | MLflow | Register and reload the verified retrieval and ranking models. |
| HTTP API | FastAPI, Pydantic, Uvicorn | Validate and serve recommendation requests, health checks, and metrics. |
| Deployment | Docker, Docker Compose, Kubernetes | Package inference, run the local stack, and serve replicas with readiness probes and CPU-based autoscaling. |
| Observability | Prometheus, Grafana, Evidently | Scrape and visualize API metrics. Generate separate offline drift reports. |
| Verification | pytest, HTTPX, GitHub Actions | Run regression tests and paced HTTP benchmarks. CI is configured for lint, type checks, tests, and image builds. |

## Verified results

### Recommendation quality

The final test used the same **1,422 eligible users** for all three models.
Model selection used validation, and the test evaluator excluded training and
validation positives from recommendations.

| Model | Recall@10 | NDCG@10 | Recall@200 |
| --- | ---: | ---: | ---: |
| Exact BPR matrix factorization | 0.026129 | 0.028102 | **0.232512** |
| Two-tower retrieval | 0.023993 | 0.022876 | 0.148399 |
| Retrieval + XGBoost ranker | **0.041252** | **0.039506** | 0.148399 |

Re-ranking improved both top-10 metrics. Matrix factorization retrieved a
greater share of relevant movies at 200.

### Serving performance

Each local run offered **500 requests per second for 30 seconds** from the same
Mac. Latency is client-observed for successful HTTP responses.

| Environment | Successful RPS | Errors | p50 (ms) | p95 (ms) | p99 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native Uvicorn, 1 worker | 499.83 | 5 (0.033%) | 1.51 | 1.76 | 1.97 |
| Docker Compose, 1 worker | 499.62 | 11 (0.073%) | 2.45 | 3.48 | 4.53 |
| Kubernetes kind, 3 replicas | 500.00 | 0 (0.000%) | 2.26 | 3.30 | 3.69 |

All failures were HTTP 503 overload responses. Kubernetes ran on one local node
through a loopback NodePort. The HPA received CPU metrics and stayed at three
replicas. Ingress routing and production capacity were outside the benchmark.

The implementation passed **86 local tests** across the core, serving, Spark,
and drift suites. Offline and online feature assembly matched across **313,600
candidate rows**. See the [model card](docs/model_card.md) for training details
and model limitations.

## Quickstart

Use Python 3.11 in an active virtual environment and a JDK for Spark. Run the
commands from the repository root. The pipeline writes generated data and
model artifacts under `data/` and `artifacts/`. Use a fresh output directory for
new experiments to preserve existing artifacts.

### Train and export the serving bundle

```bash
make install
make data
make features
python -m recsys.training.train_retrieval --mask-known-positives
make export-embeddings
make index
python -m recsys.retrieval.generate_candidates
make train-ranker
make export-serving
```

### Serve and request recommendations

Start the API with `make serve`. To run the API with MLflow, Prometheus, and
Grafana, start the Compose stack with `make docker-up`.

```bash
curl -fsS http://127.0.0.1:8080/ready
curl -fsS http://127.0.0.1:8080/recommend \
  -H 'Content-Type: application/json' \
  -d '{"user_id": 42, "k": 10, "exclude_seen": true}'
```

| Endpoint | Purpose |
| --- | --- |
| `POST /recommend` | Return top-`k` recommendations for an original MovieLens user ID. |
| `GET /ready` or `GET /health` | Check whether the serving artifacts are loaded and verified. |
| `GET /live` | Check process liveness. |
| `GET /metrics` | Export Prometheus request, latency, and readiness metrics. |

The API uses `artifacts/serving_manifest.json` by default. Set
`RECSYS_SERVING_MANIFEST` to select another bundle. With MLflow running,
`make register-models` registers the bundle's retrieval and ranking flavors.

### Evaluate or benchmark

```bash
python -m recsys.training.train_mf
python -m recsys.evaluation.evaluate --output artifacts/e2e_val_holdout.json

python scripts/load_test.py \
  --url http://127.0.0.1:8080 --rps 500 --duration 30 --warmup 3 \
  --concurrency 32 --unknown-fraction .02 --output artifacts/load_500.json
```

`make ab-test` demonstrates analysis on synthetic samples. The evaluator
defaults to reserved validation users. The load generator reports
successful throughput, HTTP and transport errors, client drops, and latency
percentiles.

### Deploy to Kubernetes

The [manifests](k8s/) use a `recsys-artifacts` persistent volume with
`artifacts/` and `data/` subdirectories. Make the serving image available to
your cluster and preserve the manifest's relative file layout.
After selecting the intended Kubernetes context, apply the manifests with
`make k8s-apply`. CPU autoscaling requires a working resource metrics API.

## Repository map

| Path | What to look for |
| --- | --- |
| [`src/recsys/data/`](src/recsys/data/) | MovieLens preprocessing and Spark feature snapshots |
| [`src/recsys/training/`](src/recsys/training/) and [`src/recsys/models/`](src/recsys/models/) | Two-tower training, BPR baseline, and XGBoost ranking |
| [`src/recsys/retrieval/`](src/recsys/retrieval/) | Embedding export, FAISS index, and seen-aware candidates |
| [`src/recsys/evaluation/`](src/recsys/evaluation/) | Offline metrics and controlled comparisons |
| [`src/recsys/serving/`](src/recsys/serving/) | Artifact loading, FastAPI, and model registration |
| [`configs/`](configs/), [`k8s/`](k8s/), and [`monitoring/`](monitoring/) | Model settings, deployment manifests, and dashboards |
| [`tests/`](tests/) and [`scripts/load_test.py`](scripts/load_test.py) | Regression tests and the HTTP load generator |

## License

Project code is distributed under the [MIT License](LICENSE). Download
MovieLens separately under the [dataset terms](https://files.grouplens.org/datasets/movielens/ml-25m-README.html).
