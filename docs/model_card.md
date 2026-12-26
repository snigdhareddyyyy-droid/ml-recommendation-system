# Model Card — Two-Tower Retrieval + XGBoost Re-Ranker

## Model details

- **Owner**: Snigdha Reddy Komrelly
- **Task**: Top-K movie recommendation (implicit feedback)
- **Stages**: two-tower embedding retrieval (PyTorch) → XGBoost `rank:ndcg` re-ranking
- **Training data**: MovieLens-25M, ratings ≥ 4.0 treated as implicit positives,
  5-core filtered, temporally split (most recent 30 days held out for test).

## Intended use

Candidate generation and ranking for personalized movie recommendations. Inputs
are original MovieLens user IDs. Outputs contain original movie IDs with scores.

## Metrics

Final offline test results on 1,422 eligible users, with training and validation
positives excluded from each recommendation list:

| Model | Recall@10 | NDCG@10 | Recall@200 |
| --- | ---: | ---: | ---: |
| Exact MF | 0.026129 | 0.028102 | 0.232512 |
| Two-tower retrieval | 0.023993 | 0.022876 | 0.148399 |
| Retrieval + ranker | 0.041252 | 0.039506 | 0.148399 |

The [progress tracker](improvement_progress.md) records the fixed evaluation
protocol and local HTTP measurements.

## Training configuration

- Embedding dim 64, towers `[256, 128]`, dropout 0.1.
- InfoNCE temperature 0.07, in-batch negatives, AdamW (lr 1e-3, wd 1e-5).
- Ranker uses `rank:ndcg`, max_depth 8, eta 0.1 and best iteration 23 (zero-based).

## Limitations

- Unknown users receive historical popularity recommendations. New items require updated catalog artifacts.
- Trained on MovieLens preferences, which are not representative of all populations.
- Offline metrics are a proxy; online behavior is validated via A/B testing.

## Ethical considerations

Recommendations can create popularity feedback loops and filter bubbles. Drift
monitoring and periodic re-training mitigate distribution shift, and per-arm A/B
analysis guards against silent regressions before rollout.
