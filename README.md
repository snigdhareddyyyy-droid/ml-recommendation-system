# MovieLens Recommendation System

A MovieLens-25M recommendation system with two-tower retrieval, FAISS search,
XGBoost re-ranking, and FastAPI serving. The original MIT-licensed implementation
is by **Harsh Rao**. **Snigdha Reddy Komrelly** maintains the engineering extension.

## Engineering improvements

- **Data and evaluation** — Fixed Recall@K and duplicate handling, learned ID
  maps from training data, and added exact evaluation for BPR matrix factorization
  and two-tower retrieval under a shared chronological protocol.
- **Retrieval training and search** — Batched training, added validation-based
  checkpoint selection and masked known positives in InfoNCE. Separated
  embedding export from FAISS, verified artifact fingerprints, and benchmarked
  seen-aware IVF retrieval against exact FlatIP.
- **Features and ranking** — Preserved query groups and original MovieLens IDs
  in candidate generation. Built historical Spark features and verified
  offline/online feature parity on 313,600 candidates. Compared grouped XGBoost
  objectives on validation and selected `rank:ndcg` with best-iteration inference.
- **Serving and operations** — Added artifact validation, original-ID requests,
  seen-item filtering and a popularity fallback. Verified MLflow model reloads,
  added FastAPI readiness and admission limits, and exercised Prometheus, Grafana,
  Docker Compose and a local three-replica Kubernetes deployment.

The improvement suite passed 85 tests across separate runs in the existing
virtual environment. Six focused tests passed again during Kubernetes
verification. See the [progress tracker](docs/improvement_progress.md) for
verification details, commit history, and experiment settings.

## Measured results

### Final offline test

All models were evaluated on the same 1,422 eligible users after
model selection. Training and validation positives were excluded from each
user's recommendations.

| Model | Recall@10 | NDCG@10 | Recall@200 |
| --- | ---: | ---: | ---: |
| Exact BPR matrix factorization | 0.026129 | 0.028102 | 0.232512 |
| Two-tower retrieval | 0.023993 | 0.022876 | 0.148399 |
| Retrieval + XGBoost ranker | 0.041252 | 0.039506 | 0.148399 |

Re-ranking improved both top-10 metrics. Matrix factorization had the highest
Recall@200.

### Local HTTP benchmark

Each run offered 500 requests per second for 30 seconds from the same Mac.
Latencies are client-observed milliseconds for successful responses.

| Environment | Successful RPS | Errors | p50 ms | p95 ms | p99 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native Uvicorn, one worker | 499.83 | 5 (0.033%) | 1.51 | 1.76 | 1.97 |
| Docker Compose, one worker | 499.62 | 11 (0.073%) | 2.45 | 3.48 | 4.53 |
| Kubernetes kind, three replicas | 500.00 | 0 (0.000%) | 2.26 | 3.30 | 3.69 |

All errors were HTTP 503 overload responses. All runs had zero transport errors
and client drops. The Kubernetes run used a loopback NodePort on one local
node. The HPA received CPU metrics and stayed at three replicas. Ingress routing
and production capacity were outside the verification scope.

## Architecture

```mermaid
flowchart LR
    data["MovieLens-25M ratings"] --> splits["Chronological splits and training-only ID maps"]
    splits --> tower["Two-tower retrieval"]
    splits --> mf["BPR matrix-factorization baseline"]
    tower --> vectors["Fingerprint-verified embedding export"] --> index["FAISS index"]
    data --> spark["Historical Spark feature snapshot"]
    splits -->|Training cutoff| spark
    index --> candidates["Grouped validation candidates"]
    splits -->|Validation labels| candidates
    candidates --> ranker["XGBoost ranker"]
    spark --> ranker
    index --> api["FastAPI recommendation service"]
    spark --> api
    ranker --> api
    index --> registry["Versioned MLflow models"]
    ranker --> registry
    api --> monitoring["Prometheus and Grafana"]
```

## Project layout

```
src/recsys/
├── data/            # download, preprocessing, Spark feature engineering
├── models/          # matrix factorization, two-tower, XGBoost ranker, datasets
├── training/        # retrieval + ranker training, MLflow integration
├── retrieval/       # FAISS ANN index, candidate generation
├── serving/         # FastAPI app, two-stage recommender, A/B router
├── evaluation/      # Recall/NDCG/MAP metrics, offline A/B testing
└── monitoring/      # Evidently drift detection, Prometheus exporter
configs/             # YAML configuration (pipeline, model, features)
k8s/                 # Kubernetes manifests (deployment, service, HPA, ingress)
monitoring/          # Prometheus + Grafana provisioning and alert rules
scripts/             # load testing and ops utilities
tests/               # unit tests
```

## Quickstart

Run from the repository root with an active Python 3.11 virtual environment. The pipeline generates MovieLens data, checkpoints, indexes, and feature snapshots locally under `data/` and `artifacts/`.

### 1. Install

```bash
make dev-install        # installs deps + pre-commit hooks
```

### 2. Data & features

```bash
make data               # download + preprocess MovieLens-25M
make features           # distributed Spark feature engineering
```

### 3. Train

```bash
python -m recsys.training.train_retrieval --mask-known-positives
make export-embeddings
make index
python -m recsys.retrieval.generate_candidates
make train-ranker
make export-serving
```

### 4. Evaluate on reserved validation users

```bash
python -m recsys.training.train_mf
python -m recsys.evaluation.evaluate --output artifacts/e2e_val_holdout.json
```

### 5. Serve

```bash
make serve              # uvicorn on :8080
# or the full stack (API + MLflow + Prometheus + Grafana):
make docker-up
```

The API loads the manifest at `artifacts/serving_manifest.json`. Set
`RECSYS_SERVING_MANIFEST` to choose a different verified bundle for local serving.
With the Compose MLflow server running, `make register-models` registers the
verified retrieval and best-iteration ranker flavors. Registration is separate
from API startup.

Request a recommendation:

```bash
curl -s -X POST http://localhost:8080/recommend \
  -H 'content-type: application/json' \
  -d '{"user_id": 42, "k": 10}' | jq
```

### 6. Deploy to Kubernetes

```bash
make k8s-apply
```

The deployment expects a prepopulated `recsys-artifacts` PVC with `artifacts/`
and `data/` subdirectories. Keep the manifest's relative paths intact, including
the processed mapping and history files and the historical feature snapshot.
Use a storage class that supports the configured read-only access mode across
replicas. CPU autoscaling requires the cluster's resource metrics API. The
Ingress exposes `/recommend`. Health probes and metrics use the internal service.

## Serving API

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/recommend` | Recommendations keyed by original MovieLens IDs, with optional seen-positive exclusion |
| `GET` | `/live` | Process liveness |
| `GET` | `/ready`, `/health` | Verified artifact readiness |
| `GET` | `/metrics` | Prometheus request counts, handler latency and worker readiness |

The worker limits concurrent inference with `RECSYS_MAX_INFLIGHT` and returns
HTTP 503 with `Retry-After` when capacity is occupied.

## Monitoring and load testing

The Compose Prometheus instance scrapes the API. Its Grafana dashboard shows
successful throughput, p50/p95/p99 handler latency, 5xx share, and readiness.
The 60 ms handler-latency alert is an operational threshold. The measured
client-side latency includes HTTP overhead. The default stack measures live
traffic, and `make drift` generates a separate offline drift report.

```bash
python scripts/load_test.py \
  --url http://127.0.0.1:8080 --rps 500 --duration 12 --warmup 3 \
  --concurrency 32 --unknown-fraction .02 --output artifacts/load_500.json
```

The load test samples original IDs from the processed user map and reports
successful RPS, HTTP and transport errors, client-side drops, and success
latency percentiles. See the [progress tracker](docs/improvement_progress.md) for measured workloads and their limitations.

## Development

```bash
make lint               # ruff + mypy
make format             # black + ruff --fix
make test               # pytest with coverage
```

CI (GitHub Actions) runs lint, type-checking, tests across Python 3.10/3.11, and a
Docker build on every push and pull request.

## Tech stack

**ML**: PyTorch, XGBoost, scikit-learn, FAISS ·
**Data**: Apache Spark, pandas ·
**MLOps**: MLflow, Evidently AI ·
**Serving**: FastAPI, Uvicorn, Pydantic ·
**Infra**: Docker, Kubernetes, Prometheus, Grafana ·
**Quality**: pytest, ruff, black, mypy, pre-commit, GitHub Actions

## License

[MIT](LICENSE)
