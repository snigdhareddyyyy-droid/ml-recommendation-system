# End-to-End Recommendation System — Learning & Engineering Portfolio

**Maintainer:** Snigdha Reddy Komrelly ([GitHub](https://github.com/snigdhareddyyyy-droid))

This project builds on the existing MIT-licensed implementation by Harsh Rao. The original license and history are retained. This development branch is focused on independently understanding, reproducing, testing, and extending the recommendation pipeline. See [the progress tracker](docs/improvement_progress.md) for reproduced model and HTTP benchmark results.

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
make train-retrieval         # two-tower retrieval; the CLI supports --mlflow
make export-embeddings       # export vectors with PyTorch
make index                   # build the FAISS ANN index in a separate process
python -m recsys.retrieval.generate_candidates  # ranker training data
make train-ranker            # XGBoost re-ranking stage
make export-serving          # precompute users and known-positive history for serving
```

### 4. Evaluate & A/B test

```bash
python -m recsys.evaluation.evaluate --output artifacts/e2e_val_holdout.json  # reserved validation users
make ab-test                             # offline A/B significance analysis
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
PYTHONPATH=src .venv/bin/python -B scripts/load_test.py \
  --url http://127.0.0.1:8080 --rps 500 --duration 12 --warmup 3 \
  --concurrency 32 --unknown-fraction .02 --output artifacts/load_500.json
```

The load test samples original IDs from the processed user map and reports
successful RPS, HTTP and transport errors, client-side drops, and success
latency percentiles. See the tracker for the measured local workload and its
limitations.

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
