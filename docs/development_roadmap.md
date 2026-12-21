# Development roadmap

Maintainer: Snigdha Reddy Komrelly. Original MIT-licensed implementation and history retained.

## Ground rules
- Understand the actual source before changing it. Trace inputs, output shapes, and identifiers.
- Reproduce the inherited baseline on a recorded dataset split, config, seed, environment and hardware before reporting improvements.
- Keep validation and test data separate; use controlled comparisons and tests.
- Record failed experiments as well as successful ones. Do not claim inherited metrics as independently measured.

## Learning and implementation tracker

| Stage | Files / topics | Deliverable | Status |
| --- | --- | --- | --- |
| 0. Setup | `pyproject.toml`, `Makefile`, configs, Docker Compose | Environment and tests | Pending local clone |
| 1. Data | `data/download.py`, `data/preprocess.py`, `data/spark_features.py`, EDA notebook | Dataset schema, ID mapping, split statistics | Pending |
| 2. Fundamentals | `models/matrix_factorization.py`, `models/dataset.py`, `evaluation/metrics.py` | BPR, Recall@K, NDCG@K, small examples | Pending |
| 3. Retrieval | `models/two_tower.py`, `training/train_retrieval.py` | Explain embeddings, InfoNCE, in-batch negatives; train and save checkpoint | Pending |
| 4. Index | `retrieval/ann_index.py`, `build_index.py`, `generate_candidates.py` | Trace exact vs approximate nearest neighbors and ranker candidate creation | Pending |
| 5. Ranker | `models/ranker.py`, `training/train_ranker.py` | Explain grouped ranking, feature joins, NDCG and validation | Pending |
| 6. Serving and evaluation | `serving/recommender.py`, `feature_store.py`, `app.py`, `evaluation/evaluate.py` | Reproduce full pipeline; verify train/serve parity and ID contract | Pending |
| 7. MLOps | MLflow, A/B routing, Docker, Kubernetes, Prometheus, Grafana, Evidently | Explain and exercise each subsystem | Pending |
| 8. Experiments | Baseline fixes, hard negatives, cold start, ANN tradeoffs | Controlled experiment results and tests | Pending |

## Preliminary source audit (not runtime-validated)

Before changing the algorithms, investigate these concrete findings:

1. **Temporal leakage:** Spark feature generation reads the entire raw ratings CSV, although preprocessing creates temporal splits. Fit features as of the correct training cutoff and test on a chronological fixture.
2. **ID mismatch:** Candidate generation writes contiguous user/movie indices under columns named `userId`/`movieId`, but features use original MovieLens IDs. Verify joins and explicitly map the identifier domains.
3. **Training-serving skew:** Serving currently zero-fills all ranking features except retrieval score even though a Parquet feature store exists. Wire up the store with correct mappings and test feature parity.
4. **Evaluation coverage:** Determine how to exclude previously consumed items, handle cold users/items and ensure the MF and retrieval-only baselines use the same candidate/evaluation protocol. Verify that the treatment path actually loads the ranker.
5. **Ranking split:** The ranker sorts by user and splits rows at 90%. Check that query groups are not split across training and validation.
6. **Training sequence:** Candidate generation is required between index creation and ranker training; README quickstart now explicitly includes it.

## Experiment log

| Experiment | Dataset/split | Config & seed | Recall@10 | NDCG@10 | Latency (environment) | Result |
| --- | --- | --- | --- | --- | --- | --- |
| Inherited reported MF | MovieLens-25M (reported) | Not independently recorded | 0.347 | 0.301 | — | Unverified |
| Inherited reported two-tower | MovieLens-25M (reported) | Not independently recorded | 0.388 | 0.342 | 21 ms (reported) | Unverified |
| Inherited reported full pipeline | MovieLens-25M (reported) | Not independently recorded | 0.410 | 0.366 | 58 ms p99 (reported) | Unverified |

Add new rows only when runs can be reproduced. Start with a smoke test on a small data fixture; reserve full MovieLens-25M runs for after the correctness audit.
