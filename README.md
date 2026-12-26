# MovieLens Recommendation System

A MovieLens-25M recommendation system with two-tower retrieval, FAISS search,
XGBoost re-ranking, and FastAPI serving. The original MIT-licensed implementation
is by **Harsh Rao**. **Snigdha Reddy Komrelly** maintains the engineering extension.

`main` contains the original implementation and the quickstart below applies to
that code. The improvements and measurements in this README are from the local
`recsys-improvements` branch.

## What changed on `recsys-improvements`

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
verification. With the local improvement branch available, read the full tracker
with `git show recsys-improvements:docs/improvement_progress.md`.

## Measured results on `recsys-improvements`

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

```
MovieLens-25M ─▶ Spark features ─▶ Two-tower (PyTorch) ─▶ FAISS ANN index
                                                                │ top-200
                                                                ▼
                MLflow registry ◀── XGBoost re-ranker (NDCG@10) ─┘
                       │                                         │ top-10
                       ▼                                         ▼
        FastAPI serving (Docker) on Kubernetes + HPA · A/B router · /metrics
                       │
        Prometheus + Grafana + alerting        Evidently AI drift reports
```

See [`docs/architecture.md`](docs/architecture.md) for the full design.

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

## Quickstart for `main`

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
docker compose up -d mlflow
make train-retrieval
make index
python -m recsys.retrieval.generate_candidates
make train-ranker
```

### 4. Evaluate & A/B test

```bash
python -m recsys.evaluation.evaluate     # Recall@K / NDCG@K on the test split
make ab-test                             # offline A/B significance analysis
```

### 5. Serve

```bash
make serve              # uvicorn on :8080
# or the full stack (API + MLflow + Prometheus + Grafana):
make docker-up
```

Request a recommendation:

```bash
curl -s -X POST http://localhost:8080/recommend \
  -H 'content-type: application/json' \
  -d '{"user_id": 42, "k": 10}' | jq
```

### 6. Deploy to Kubernetes

```bash
make k8s-apply          # namespace, configmap, deployment, service, HPA, ingress
```

## Serving API

| Method | Path          | Description                                   |
| ------ | ------------- | --------------------------------------------- |
| `POST` | `/recommend`  | Top-K recommendations for a user (A/B routed) |
| `GET`  | `/health`     | Liveness/readiness with model-load status     |
| `GET`  | `/metrics`    | Prometheus metrics (latency, RPS by variant)  |

## Monitoring & alerting

- **Grafana**: `http://localhost:3000` (admin/admin) — p99 latency, per-arm RPS,
  drift share, and offline Recall@10 panels.
- **Prometheus**: `http://localhost:9090` — scrapes the API and model-health
  exporter; alert rules in [`monitoring/alerts.yml`](monitoring/alerts.yml) page on
  p99 SLA breaches, dataset drift, and Recall@10 regressions.
- **Evidently**: `make drift` generates an HTML drift report and a JSON summary
  consumed by the exporter.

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
