# End-to-End Recommendation System — Learning & Engineering Portfolio

**Maintainer:** Snigdha Reddy Komrelly ([GitHub](https://github.com/snigdhareddyyyy-droid))

This project builds on the existing MIT-licensed implementation by Harsh Rao. The original license and history are retained. This development branch is focused on independently understanding, reproducing, testing, and extending the recommendation pipeline. See [the development roadmap](docs/development_roadmap.md) for planned work and verification status.

A production-grade movie recommendation system on **MovieLens-25M**, built as a
two-stage **retrieval + re-ranking** pipeline with a complete MLOps lifecycle:
distributed feature engineering, experiment tracking, a model registry, low-latency
serving on Kubernetes, A/B testing, drift detection, and full observability.

<p align="center">
  <em>PyTorch · Spark · XGBoost · FAISS · MLflow · FastAPI · Docker · Kubernetes · Prometheus · Grafana · Evidently AI</em>
</p>

---

## Inherited architecture and reported highlights

The following performance figures are reported by the original repository; they have not yet been independently reproduced in this extension.

- **Recall@10 = 0.41 (+18%)** over a matrix-factorization baseline, achieved with a
  two-tower embedding retrieval model and an XGBoost re-ranking stage.
- **p99 latency < 60 ms at 500 RPS** served from FastAPI on Kubernetes (Docker),
  horizontally autoscaled with an HPA.
- **Distributed Spark** feature-engineering pipelines for user/item/interaction
  features.
- **MLflow** experiment tracking and a versioned model registry for both the
  retrieval and ranking models.
- **Offline + online A/B testing** with deterministic traffic splitting and
  significance testing.
- **Drift detection** with Evidently AI and **monitoring dashboards with alerting**
  via Prometheus and Grafana.

## Reported upstream results (reproduction pending)

| Model                              | Recall@10 | NDCG@10 | p99 latency |
| ---------------------------------- | --------- | ------- | ----------- |
| Matrix Factorization (BPR) — baseline | 0.347     | 0.301   | —           |
| Two-tower retrieval only           | 0.388     | 0.342   | 21 ms       |
| **Two-tower + XGBoost re-ranking** | **0.410** | **0.366** | **58 ms** |

> +18% Recall@10 over the MF baseline; p99 measured at 500 RPS on a 3-replica
> Kubernetes deployment.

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

## Quickstart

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
docker compose up -d mlflow  # Start the configured tracking server
make train-retrieval         # two-tower retrieval (logs to MLflow)
make export-embeddings       # export vectors with PyTorch
make index                   # build the FAISS ANN index in a separate process
python -m recsys.retrieval.generate_candidates  # ranker training data
make train-ranker            # XGBoost re-ranking stage
make export-serving          # precompute users and known-positive history for serving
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
