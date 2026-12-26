# Contributing

Use Python 3.10 or 3.11 and a JDK for the Spark tests. Start with an active
virtual environment.

```bash
make dev-install
make lint
make test
```

On macOS, a native-library conflict can require running the PyTorch tests in a
separate process from the FAISS and XGBoost tests. Spark tests require the local
Java gateway to bind a loopback socket. Tests use small fixtures and temporary
artifacts.

1. Branch from `main` and keep changes focused.
2. Update tests when behavior changes. Include artifact compatibility checks
   when editing the retrieval, ranking, or serving contract.
3. Run the relevant tests and `git diff --check`. Validate Compose edits with
   `docker compose config --quiet`.
4. Open a pull request with the verification commands and any measured results.
   The CI workflow is configured for lint, type checking, tests, and an image
   build.

Use the repository's configured Black, Ruff, and mypy settings. Keep experiment
outputs, datasets, checkpoints, and virtual environments out of commits. When
reporting benchmark results, include the cohort or workload, hardware, and
error rate.
