# Model card

## Model and intended use

The pipeline recommends movies from its MovieLens-25M catalog. FastAPI accepts
original MovieLens user IDs and returns original movie IDs with scores. Known
users receive FAISS retrieval results or XGBoost re-ranking according to their
deterministic experiment arm. Unknown users receive a historical popularity
fallback. The project maintainer is **Snigdha Reddy Komrelly**.

## Training and selection

- **Data** — Ratings of at least 4.0 are implicit positives. Chronological splits
  are created before training-only 5-core filtering and ID mapping. The Spark
  feature snapshot ends at the last training timestamp.
- **Retrieval** — The measured masked checkpoint used 64-dimensional embeddings,
  hidden layers `[256, 128]`, dropout 0.1, and InfoNCE temperature 0.07.
  AdamW used learning rate 0.001 and weight decay 0.00001. Checkpoint selection
  used validation Recall@200.
- **Ranking** — Pairwise and NDCG objectives were compared on the same
  user-disjoint validation groups. The selected `rank:ndcg` model used depth 8,
  learning rate 0.1, and zero-based best iteration 23. The ranker consumes
  retrieval scores and historical user and movie features.

See the [architecture](architecture.md) for the artifact and serving contracts.
The [model configuration](../configs/model.yaml) records defaults for new runs.

## Final offline test

The fixed pipeline was evaluated on the same 1,422 eligible users and 9,436
eligible positives for all models. Training and validation positives were
excluded from recommendation lists. Test data were evaluated after checkpoint,
index, and ranker selection.

| Model | Recall@10 | NDCG@10 | Recall@200 |
| --- | ---: | ---: | ---: |
| Exact BPR matrix factorization | 0.026129 | 0.028102 | 0.232512 |
| Two-tower retrieval | 0.023993 | 0.022876 | 0.148399 |
| Retrieval + XGBoost ranker | 0.041252 | 0.039506 | 0.148399 |

Re-ranking improved the ordering of the retrieved movies. The candidate set
stayed fixed, so Recall@200 was the same for retrieval and re-ranking. See the
[README benchmark](../README.md#serving-performance) for measured local serving
throughput, errors, and latency.

## Limitations and impacts

- The catalog and personalization are tied to a historical MovieLens snapshot.
  New movies need refreshed catalog artifacts. Unknown users receive the same
  popularity fallback.
- MovieLens users and preferences may differ from those of a live audience.
  Offline scores describe historical relevance. Deterministic arm assignment
  was exercised during serving tests.
- Popularity-based recommendations may reinforce familiar titles. The offline
  Evidently report can surface rating and ID distribution shifts before
  investigating whether to refresh features or retrain.
