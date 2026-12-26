# Recommendation system improvement tracker

Branch `recsys-improvements`. Original repository authorship and MIT license retained.

## Verified starting point

- Training interactions: 12,313,216; mapped users: 159,845; mapped items: 19,688.
- Validation cohort: 1,568 users with at least one unseen relevant item.
- Initial checkpoint: `artifacts/two_tower_masked_5epochs/two_tower.pt` (64 dimensions, seed 42, best epoch 5).
- Reproduced CPU validation metrics: Recall@10 0.023136, NDCG@10 0.028245, Recall@200 0.182520. The prior unmasked five-epoch Recall@200 (0.155515) is from the existing experiment record. No retraining was performed.
- Use `PYTHONPATH=src .venv/bin/python -B -m pytest -o addopts='' -p no:cacheprovider`. The package is not installed editable in the environment. Run FAISS/XGBoost tests separately from the PyTorch core suite on macOS. Spark tests require a JVM and a local loopback socket.

| Step | Commit | Verification | Status |
| --- | --- | --- | --- |
| Existing training changes | `217ebae` | 28 core and 2 FAISS tests; validation metrics reproduced | Complete |
| 1. Embedding export | `349ab56` | 36 core tests; real NPZ verified | Complete |
| 2. Robust indexes | `b8f8a82` | 36 core and 16 FAISS tests; both index types built and reloaded | Complete |
| 3. Exact and seen-aware retrieval | `06ed8b9` | 36 core and 21 FAISS tests; exact metrics reproduced | Complete |
| 4. ANN benchmark | `db1804f` | 36 core and 23 FAISS tests; 30 measured configurations | Complete |
| 5. Candidate generation | `2a4f068` | 36 core and 26 FAISS tests; 313,600 verified candidates | Complete |
| 6. Historical features | `31e9015` | 41 core, 26 FAISS and 2 Spark tests; full snapshot and parity verified | Complete |
| 7. Ranker | `04f8d18` | 41 core and 4 XGBoost tests; deterministic two-objective comparison | Complete |
| 8. End-to-end evaluation | `019351b` | 41 core, 32 native-library tests; validation holdout and fixed final test | Complete |
| 9. Online feature store | `5fde37a` | 41 core and 35 native-library tests; real serving smoke test | Complete |
| 10. Serving and operations | `e8f0f91` | 44 core, 39 native/serving and 2 Spark tests; real registry and HTTP runs | Complete |

## Interview notes and measurements

### Training and masking

In-batch InfoNCE treats each paired item as the diagonal target. Known off-diagonal training positives are masked before cross-entropy, so repeated or alternate positive items do not act as negatives. A bit-packed user-item lookup saves memory versus a dense Boolean matrix. Vectorized batches eliminate per-interaction Python loading; checkpoint selection uses exact validation Recall@200.

### Embedding export

The standalone exporter reuses exact evaluation cohort construction and model loading. Catalog vectors are keyed by mapped item IDs, and query vectors by sorted eligible mapped user IDs. NPZ contains SHA-256 fingerprints of the checkpoint, user/item maps, and train/validation Parquet files. A fingerprint detects byte-level incompatibility with the exported artifacts; the legacy checkpoint itself does not record the mappings used during training.

Measured `artifacts/retrieval_masked_v1/embeddings.npz` using the initial checkpoint: (19,688, 64) item vectors; (1,568, 64) user vectors; 5,615,704 bytes; maximum absolute unit-norm error 1.7881393e-7. Verified that the NumPy archive and FAISS builder import with PyTorch absent. No test split was read.

### Environment limits

At step 1, SciPy, Spark, XGBoost, FastAPI and MLflow were absent. Later steps installed and verified their required versions in the existing environment. Existing datasets, checkpoints, experiment files and `.coverage` were excluded from staging.

### Robust indexes

Flat inner-product indexes scan the full catalog; IVF partitions catalog vectors and searches selected clusters. Both use unit-normalized float32 vectors and stable external mapped IDs. Input validation rejects nonfinite/zero vectors, wrong dimensions, duplicate/out-of-range IDs and invalid IVF parameters. Metadata records source, index, and ID fingerprints; the loader rejects mismatches. Legacy index files require rebuilding with metadata.

Smoke-tested the real archive in a scratch directory: FlatIP index size 5,040,173 bytes; IVFFlat (128 lists, 8 probes) index size 5,231,563 bytes. Reloaded both using the source fingerprints and retrieved 200 neighbors for one validation query. This is a compatibility smoke test; ANN settings are pending the controlled benchmark.

### Seen-aware search

Shared search filters observed training positives, increases retrieval depth when needed, and increases the IVF probe count on a per-query basis if the current lists are exhausted. Per-query FAISS search parameters preserve the index's configured probe setting. The result records the number of search calls and final probe count. FlatIP scans the entire index, establishing the exact eligible-neighbor reference.

Validation results over 1,568 users and 12,937 eligible positive user-item pairs:

| Retrieval | Recall@10 | NDCG@10 | Recall@200 |
| --- | ---: | ---: | ---: |
| PyTorch exact | 0.023136 | 0.028245 | 0.182520 |
| FAISS FlatIP | 0.023136 | 0.028245 | 0.182520 |
| IVF 128/8 smoke test | 0.021765 | 0.026946 | 0.159961 |

Every reported metric matched between PyTorch exact and FlatIP. Supplemental probe/refill and empty-catalog cases are covered by regression tests. The validation evaluator verifies source fingerprints and eligible user identity before search.

### ANN selection

Run (single FAISS CPU thread, 3 timed sweeps of all 1,568 validation users per configuration, 32 warmups):

```sh
OMP_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -B -m recsys.evaluation.benchmark_ann \
  --checkpoint artifacts/two_tower_masked_5epochs/two_tower.pt \
  --embeddings artifacts/retrieval_masked_v1/embeddings.npz \
  --output-dir artifacts/retrieval_masked_v1/ann_benchmark_v1 --threads 1 --repeats 3
```

Full measurements, source hashes and selected configuration are in `artifacts/retrieval_masked_v1/ann_benchmark_v1/benchmark.json`; the same directory contains the selected index, ID array and metadata. Each row records neighbor recall and recommendation metrics at 10/20/50/200, fill, catalog coverage, expanded-probe users, single-query p50/p95/p99, serialized FAISS index size and build time. Size excludes the small ID array and metadata. Latency includes normalization, search, seen filtering and refills; it excludes encoding, feature lookup and network overhead.

| Index | Neighbor recall@200 | Rec Recall@200 | NDCG@10 | Catalog coverage | Fill | p50 ms | p95 ms | p99 ms | Build s | Index bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FlatIP | 1.00000 | 0.182520 | 0.028245 | 0.80323 | 1.0 | 0.2508 | 0.3263 | 0.5406 | 0.0010 | 5,040,173 |
| IVF 32/32 (selected) | 1.00000 | 0.182520 | 0.028245 | 0.80323 | 1.0 | 0.1609 | 0.1996 | 0.3947 | 0.0063 | 5,206,219 |
| IVF 128/32 | 0.98592 | 0.174220 | 0.028120 | 0.8027 | 1.0 | 0.1043 | 0.1363 | 0.1652 | See report | See report |

Selection required full candidate fill, at least 98% exact neighbor recall@200, and at least 99% of exact recommendation Recall@200 and NDCG@10, then minimized measured p95. IVF 32/32 met the criteria and searches every list, yielding exact results. A follow-up comparison (IVF, FlatIP, FlatIP, IVF) reproduced p95 of 0.2085/0.3275/0.3356/0.2035 ms respectively, all with exact neighbor recall. These are local microbenchmarks, not throughput or production SLA measurements. The 512-list build produced a FAISS warning that its training count was slightly below the recommended 39 points per centroid. No test split was used.

### Candidate generation

Candidate table: `artifacts/retrieval_masked_v1/candidates_val.parquet` and its JSON metadata. Query groups use contiguous mapped user IDs and preserve retrieval rank. Explicit original IDs are retained for feature joins. Candidate labels are membership in eligible validation truth, with seen training positives excluded. The train/validation Parquet files are checked against the original-to-mapped ID bijections and chronological boundaries.

- History cutoff: Unix timestamp 1569142363; validation label timestamps range 1569143789–1571734878.
- 313,600 rows, 1,568 groups, exactly 200 candidates per group. 2,380 positive rows, 661 groups with retrieved positives, 907 all-negative groups.
- Independent checks found zero duplicate user-item pairs, seen items or incorrect labels, and all scores were finite. All-negative groups remain in the candidate table to preserve evaluation coverage. No test split was used.

### Historical feature snapshot

Installed pinned PySpark 3.5.1 and SciPy 1.12.0 in the existing virtual environment. SciPy restored the A/B tests. Spark tests required local loopback permission for the JVM gateway; both passed using Java 11.

Run `SPARK_LOCAL_IP=127.0.0.1 PYSPARK_PYTHON=.venv/bin/python PYTHONPATH=src .venv/bin/python -B -m recsys.data.spark_features --output-dir artifacts/retrieval_masked_v1/features_train --master 'local[4]' --shuffle-partitions 32`.

Snapshot cutoff 1569142363. The user/item/interaction features use only raw ratings at or before the training cutoff, including historical nonpositive ratings. Recency is relative to the explicit cutoff. Aggregated 24,802,481 historical ratings into 161,625 user rows and 57,964 item rows, with 24,802,481 interaction rows. Independently measured maximum interaction timestamp equal to the cutoff.

All 313,600 candidates matched unique original-ID feature rows; offline and Parquet-backed online feature assembly gave exactly equal float32 matrices for every one of the 1,568 groups. Null aggregate values are filled with zero in the shared feature contract, and the offline join rejects unmatched IDs or duplicate feature keys. Historical snapshot metadata records cutoff and source file hashes.

### Grouped objective comparison

Installed pinned XGBoost 2.0.3 in the existing environment. The candidate table is partitioned by mapped user ID with seed 42: 1,097 training (219,400 rows), 235 selection (47,000 rows), and 236 reserved holdout query groups. No group is split. All-negative groups are retained; `ndcg@10-` gives them zero in the candidate-only early-stopping metric. Final comparisons use the full eligible truth, including positives missing from the candidate set. Both objectives share the same features, splits, seed, 400-round cap, early stopping patience 30, CPU thread count 4 and other hyperparameters.

| Selection cohort | Recall@10 | NDCG@10 | Recall@200 | Best iteration (zero-based) |
| --- | ---: | ---: | ---: | ---: |
| Retrieval | 0.030400 | 0.034169 | 0.188945 | — |
| rank:pairwise | 0.056015 | 0.048054 | 0.188945 | 19 |
| rank:ndcg (selected) | 0.052951 | 0.051412 | 0.188945 | 23 |

Selected by higher full-truth NDCG@10, then Recall@10. Best-iteration inference uses rounds 0 through the stored best iteration inclusive, including after model reload. Ranker cannot retrieve new positives: Recall@200 stays unchanged.

Artifacts: `artifacts/retrieval_masked_v1/ranker_v1/` includes both candidate models, final `xgb_ranker.json`, `query_splits.json`, and `ranker_report.json`. A repeat in a scratch directory reproduced both objective metrics, best iterations, selected model bytes and split hashes exactly. No test split or holdout group outcomes were used in ranker selection. MLflow is opt-in; no external tracking server was needed.

The retrieval checkpoint and index were previously selected using the full validation cohort, so the reserved groups are independent of ranker fitting/selection only. They are not an untouched test set.

### Identical-cohort pipeline comparison

The end-to-end evaluator checks ranker, index, feature and dataset fingerprints; computes exact MF and two-tower user vectors in a separate PyTorch process; retrieves with the selected FAISS index; joins the same historical ranker features; and rejects missing user groups, seen items, duplicates or out-of-bounds IDs. MF's legacy checkpoint has no mapping fingerprint, so its entity counts were validated against the current mappings.

The selected models and settings were fixed before the final test run. Validation holdout uses train history, and final test uses train+validation history. The static feature snapshot is frozen at the training cutoff for both cohorts. Validation holdout had 236 users and 1,756 eligible positives; test had 1,422 users and 9,436 eligible positives.

| Cohort/model | Recall@10 | NDCG@10 | Recall@200 |
| --- | ---: | ---: | ---: |
| Validation holdout MF | 0.034819 | 0.033893 | 0.248635 |
| Validation holdout retrieval | 0.012208 | 0.014488 | 0.165768 |
| Validation holdout retrieval+ranker | 0.050934 | 0.043516 | 0.165768 |
| Final test MF | 0.026129 | 0.028102 | 0.232512 |
| Final test retrieval | 0.023993 | 0.022876 | 0.148399 |
| Final test retrieval+ranker | 0.041252 | 0.039506 | 0.148399 |

Full reports: `artifacts/retrieval_masked_v1/e2e_val_holdout.json` and `artifacts/retrieval_masked_v1/e2e_final_test.json`. MF retains stronger candidate recall; ranking lifts top-ten metrics without changing the retrieved set. The test was evaluated once after selection and its results will not be used for tuning.

### Online serving

The ID-only user tower is precomputed for every mapped user in `artifacts/retrieval_masked_v1/serving_state.npz`, eliminating online PyTorch/native-runtime conflicts. The state includes a compressed-row seen-positive history from train+validation only. It holds 159,845 normalized user vectors and 12,326,153 unique seen pairs, and occupies 90,868,134 bytes. The exporter verified validation user vector parity against the original export.

`artifacts/serving_manifest.json` points to the fixed checkpoint, state, selected index/IDs, mappings and histories, historical feature snapshot, and ranker. Startup checks SHA-256 provenance and dimensions before accepting requests. Original MovieLens IDs are the public API contract; mapped IDs remain internal. Seen filtering is honored per request, and unknown original user IDs receive catalog popularity recommendations from the frozen historical snapshot. Cold-start scores are historical popularity counts.

Real smoke test: verified artifacts loaded in 0.172 seconds, with PyTorch absent from the inference worker, and returned 10 valid recommendations in the control, treatment and cold-start paths. Both personalized paths excluded known seen positives. The unit tests cover ID translation, ranking feature use, seen exclusion and opt-out, unknown users, bounds, artifact corruption and no-overwrite behavior.

### Serving reliability, registry and deployment

FastAPI verifies all artifacts in its lifespan. A failed artifact load prevents
startup. Readiness reflects loaded artifacts, and liveness checks the process.
Each worker admits at most eight in-flight recommendations by default and
returns HTTP 503 with `Retry-After` when occupied. The Prometheus registry counts
responses by HTTP status and variant, including validation errors and overload.
Handler timing is separate from latency measured by the HTTP client. Prometheus
starts independently so it can surface failed API startup. The dashboard and
alerts use live request metrics, readiness and scrape health. The 60 ms alert
threshold is a configuration choice.

The online store now gathers indexed float32 feature rows from the verified
Parquet snapshot. It avoids per-request DataFrame merges and reuses the offline
column order and null policy. Exact matrix parity passed for all 313,600
candidate rows across 1,568 groups. This changed feature access only; model
weights, feature values, index settings and the offline test report were preserved.

MLflow 2.11.3 required setuptools 80.9.0 for `pkg_resources` and SQLAlchemy
2.0.36 for its SQLite backend. The local SQLite registry published
`two_tower_retrieval` v2 and
`xgb_ranker` v2 in run
`f0eea7e355ec4e258d0d3926685cd841`. The retrieval flavor carries user vectors, seen history,
FAISS artifacts, original ID mappings and an input schema. The ranker flavor
stores only the trees through its best iteration. Reloading both flavors
reproduced serving predictions, and loading both final versions by registry URI
worked from a separate process. The registration report is
`artifacts/retrieval_masked_v1/registry_v1/registration_v2.json`; version 1 and
its report were retained as the initial verification.

`docker compose config --quiet` passed, and `kubectl kustomize` rendered all seven
manifests. The image uses one unprivileged inference worker and dedicated runtime
dependencies; Compose and Kubernetes mount the data and artifacts read-only.
Kubernetes uses separate readiness, startup and liveness probes and CPU-based
autoscaling. The Docker daemon was unavailable during the initial verification. Follow-up
sections below cover the Compose and Kubernetes runtime checks.

### Measured HTTP throughput and latency

Client and server shared an Apple M4 Pro under macOS-27.0.1-arm64-arm-64bit. The server used
one Uvicorn worker, eight inference slots and one native thread. Requests used
`k=10`, seen-positive exclusion, deterministic A/B routing and a 2% probability
of a cold user. The HTTP client used 32 concurrent slots, a five-second timeout
and three seconds of warm-up per workload. Each row reports successful
completions per elapsed second, all scheduled failures including client drops,
and client-observed latency over successful responses.

| Workload | Timed seconds | Scheduled | Successful RPS | Errors | p50 ms | p95 ms | p99 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Per-request joins, 500 offered | 12 | 6,000 | 308.93 | 2,259 (37.65%) | 41.07 | 178.15 | 312.52 |
| Indexed lookup, 50 offered | 12 | 600 | 50.00 | 0 (0.00%) | 5.47 | 7.18 | 7.65 |
| Indexed lookup, 150 offered | 12 | 1,800 | 149.99 | 0 (0.00%) | 2.47 | 3.74 | 4.76 |
| Indexed lookup, 300 offered | 12 | 3,600 | 300.00 | 0 (0.00%) | 1.85 | 2.45 | 3.06 |
| Indexed lookup, 500 offered | 12 | 6,000 | 500.00 | 0 (0.00%) | 1.47 | 1.75 | 1.91 |
| Indexed lookup, 500 offered, repeat | 30 | 15,000 | 499.83 | 5 (0.03%) | 1.51 | 1.76 | 1.97 |

The first 500-RPS run had 1,217 HTTP 503s and 1,042 client drops. The 30-second
confirmation had five HTTP 503s and zero transport errors or client drops. The indexed
lookup rerun used the same artifact manifest, server admission limit and request
mix. The final process used 381.4 MiB RSS after the runs.
The live Prometheus scrape included the expected request and error counters.

Reports and server logs are under `artifacts/retrieval_masked_v1/serving_benchmark_v1/`
and `artifacts/retrieval_masked_v1/serving_benchmark_v2/`. This loopback test
measured a short local workload. Production capacity and multi-replica latency
remain unmeasured.

### Docker Compose runtime verification

Built the serving image and started all four services in an isolated Compose
project. Docker Desktop ran Docker Engine 29.1.3, and the VM had 14 CPUs and
7.65 GiB memory. The first build timed out downloading a Python wheel. The
Dockerfile now caches pinned dependency downloads in BuildKit and allows a
90-second read timeout. The cache stays outside the runtime image. The
`linux/arm64` API ran one Uvicorn worker with eight inference slots and loaded
the serving manifest from the existing read-only artifact and data mounts.
Control, treatment and cold-start requests returned valid original IDs. Both
personalized responses excluded seen positives. The MLflow experiment API
responded from its Compose SQLite store, Prometheus scraped the API and loaded
the alert rules, and Grafana served the provisioned dashboard.

The verification used loopback ports 18080, 15000, 19090 and 13000 for the API,
MLflow, Prometheus and Grafana respectively. macOS already occupied port 5000.
The port and container name overrides were temporary. The existing local MLflow
registry and model artifacts were preserved.

The container received the same 500-RPS workload as the prior local Uvicorn
confirmation. Both scheduled 15,000 requests over 30 seconds with three seconds
of warm-up, 32 client slots, seed 42, `k=10`, seen exclusion and a 2% cold-user
probability. Latencies are client-observed for successful responses.

| Environment | Successful RPS | Errors | p50 ms | p95 ms | p99 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Local Uvicorn | 499.83 | 5 (0.033%) | 1.51 | 1.76 | 1.97 |
| Docker Compose | 499.62 | 11 (0.073%) | 2.45 | 3.48 | 4.53 |

Compose completed 14,989 of 15,000 timed requests. All 11 failures were HTTP
503 overload responses, with zero transport errors or client drops. Compose
p99 was 2.56 ms higher. Live Prometheus counters accounted for all 16,500
warm-up and timed requests. Raw benchmark, comparison, stack checks, scrape,
and port override are in `artifacts/retrieval_masked_v1/compose_benchmark_v1/`.
The verification containers were stopped after the run.

This is a single-worker comparison from the same Mac, using a previously
recorded native baseline. The container path includes Docker Desktop networking
and all four Compose services were active. The Kubernetes follow-up below
measures the three-replica local deployment.

### Kubernetes deployment verification

Created an isolated, single-node kind v0.30.0 cluster running Kubernetes
v1.34.0 on Docker Desktop. The cluster used the exact Linux ARM64 serving
image from the Compose benchmark. A temporary local PersistentVolume bound
the checked-in claim and mounted 31 SHA-256-verified serving files read-only. The original manifest fingerprint
matched the Compose run. [kind release](https://github.com/kubernetes-sigs/kind/releases/tag/v0.30.0)

The Deployment rolled out with three ready replicas and zero API container
restarts.
Both the ClusterIP Service and a temporary loopback-only NodePort listed the
ready endpoints. Live checks covered readiness, liveness, request validation,
original IDs, seen-positive exclusion and control, treatment and cold-start
recommendations. Metrics Server v0.8.0 verified the local kubelet certificate
and supplied CPU readings to the active HPA. Reported mean pod CPU utilization
was 0% of request (3 millicores) before the run and 28% (142 millicores) at the
post-run check. The HPA stayed at three replicas. Six deployment, API and
load-generator tests passed. [Metrics Server release](https://github.com/kubernetes-sigs/metrics-server/releases/tag/v0.8.0)

The timed path was the host loopback mapping to the Kubernetes NodePort.
The Ingress resource passed server-side validation. Ingress routing was outside
this run. The workload matched the prior runs at 500 offered RPS over 30 seconds
with three seconds of warm-up, 32 client slots, seed 42, `k=10`, seen exclusion
and a 2% cold-user probability. Latency percentiles cover successful HTTP responses.

| Environment | Successful RPS | Errors | p50 ms | p95 ms | p99 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Local Uvicorn (1 worker) | 499.83 | 5 (0.033%) | 1.51 | 1.76 | 1.97 |
| Docker Compose (1 worker) | 499.62 | 11 (0.073%) | 2.45 | 3.48 | 4.53 |
| Kubernetes kind (3 replicas) | 500.00 | 0 (0.000%) | 2.26 | 3.30 | 3.69 |

Kubernetes completed all 15,000 timed requests with zero HTTP or transport
failures and zero client drops. Per-pod Prometheus counters accounted for
16,500 warm-up and timed requests. The replicas handled 12,474, 3,991 and 35
requests, so the busiest replica served 75.6% of the traffic. The local and
Compose runs each used one worker. The Kubernetes run measured three replicas
on one node through the Docker Desktop and NodePort network path.

The raw report, comparison, rollout checks, HPA status, pod counters, staged
artifact fingerprints and applied overlay are in
`artifacts/retrieval_masked_v1/kubernetes_benchmark_v1/`. The temporary kind
node was stopped after collecting the evidence.
