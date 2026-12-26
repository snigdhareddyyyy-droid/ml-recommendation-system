"""Helpers for logging runs and registering models with MLflow."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import mlflow

from recsys.utils.logging import get_logger

log = get_logger(__name__)


@contextmanager
def mlflow_run(tracking_uri: str, experiment: str, run_name: str) -> Iterator[str]:
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=run_name) as run:
        log.info("MLflow run %s started (experiment=%s)", run.info.run_id, experiment)
        yield run.info.run_id


def log_params(params: dict) -> None:
    mlflow.log_params({k: v for k, v in params.items() if not isinstance(v, list | dict)})


def log_metrics(metrics: dict, step: int | None = None) -> None:
    mlflow.log_metrics(metrics, step=step)



def register_logged_model(model_uri: str, registered_name: str, tags: dict[str, str]):
    """Register a logged MLflow flavor and return its registry version."""
    version = mlflow.register_model(model_uri, registered_name, tags=tags)
    log.info("Registered %s version %s from %s", registered_name, version.version, model_uri)
    return version
