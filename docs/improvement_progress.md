# Recommendation system improvement tracker

Branch `recsys-improvements`. Original repository authorship and MIT license retained.

## Verified starting point

- Training interactions: 12,313,216; mapped users: 159,845; mapped items: 19,688.
- Validation cohort: 1,568 users with at least one unseen relevant item.
- Initial checkpoint: `artifacts/two_tower_masked_5epochs/two_tower.pt` (64 dimensions, seed 42, best epoch 5).
- Reproduced CPU validation metrics: Recall@10 0.023136, NDCG@10 0.028245, Recall@200 0.182520. The prior unmasked five-epoch Recall@200 (0.155515) is from the existing experiment record. No retraining was performed.
- Use `PYTHONPATH=src .venv/bin/python -B -m pytest -o addopts='' -p no:cacheprovider`. The package is not installed editable in the environment. Run FAISS tests separately; exclude `tests/test_ab.py` from the core suite until SciPy is available.

| Step | Commit | Verification | Status |
| --- | --- | --- | --- |
| Existing training changes | `217ebae` | 28 core and 2 FAISS tests; validation metrics reproduced | Complete |
| 1. Embedding export | `349ab56` | 36 core tests; real NPZ verified | Complete |
| 2. Robust indexes | Index implementation commit | 36 core and 16 FAISS tests; both index types built and reloaded | Complete |
| 3. Exact and seen-aware retrieval | — | — | Pending |
| 4. ANN benchmark | — | — | Pending |
| 5. Candidate generation | — | — | Pending |
| 6. Historical features | — | — | Pending |
| 7. Ranker | — | — | Pending |
| 8. End-to-end evaluation | — | — | Pending |
| 9. Online feature store | — | — | Pending |
| 10. Serving and operations | — | — | Pending |

## Interview notes and measurements

### Training and masking

In-batch InfoNCE treats each paired item as the diagonal target. Known off-diagonal training positives are masked before cross-entropy, so repeated or alternate positive items do not act as negatives. A bit-packed user-item lookup saves memory versus a dense Boolean matrix. Vectorized batches eliminate per-interaction Python loading; checkpoint selection uses exact validation Recall@200.

### Embedding export

The standalone exporter reuses exact evaluation cohort construction and model loading. Catalog vectors are keyed by mapped item IDs, and query vectors by sorted eligible mapped user IDs. NPZ contains SHA-256 fingerprints of the checkpoint, user/item maps, and train/validation Parquet files. A fingerprint detects byte-level incompatibility with the exported artifacts; the legacy checkpoint itself does not record the mappings used during training.

Measured `artifacts/retrieval_masked_v1/embeddings.npz` using the initial checkpoint: (19,688, 64) item vectors; (1,568, 64) user vectors; 5,615,704 bytes; maximum absolute unit-norm error 1.7881393e-7. Verified that the NumPy archive and FAISS builder import with PyTorch absent. No test split was read.

### Environment limits

SciPy is absent, so the existing A/B test module cannot collect. The environment also lacks the declared Spark, XGBoost, FastAPI and MLflow packages. These are prerequisites for later runtime checks. Existing datasets, checkpoints, experiment files and `.coverage` were excluded from staging.

### Robust indexes

Flat inner-product indexes scan the full catalog; IVF partitions catalog vectors and searches selected clusters. Both use unit-normalized float32 vectors and stable external mapped IDs. Input validation rejects nonfinite/zero vectors, wrong dimensions, duplicate/out-of-range IDs and invalid IVF parameters. Metadata records source, index, and ID fingerprints; the loader rejects mismatches. Legacy index files require rebuilding with metadata.

Smoke-tested the real archive in a scratch directory: FlatIP index size 5,040,173 bytes; IVFFlat (128 lists, 8 probes) index size 5,231,563 bytes. Reloaded both using the source fingerprints and retrieved 200 neighbors for one validation query. This is a compatibility smoke test; ANN settings are pending the controlled benchmark.
