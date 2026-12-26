"""Standalone Prometheus exporter for the offline Evidently drift summary.

Serves the dataset drift flag and the share of drifted columns on loopback.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from prometheus_client import Gauge, start_http_server

from recsys.utils.config import load_config
from recsys.utils.logging import get_logger

log = get_logger(__name__)

DRIFT_SHARE = Gauge("recsys_drift_share", "Share of drifted features")
DATASET_DRIFT = Gauge("recsys_dataset_drift", "Dataset drift flag (1/0)")


def _read_summary(path: Path) -> None:
    if not path.exists():
        return
    payload = json.loads(path.read_text())
    if payload.get("share_drifted") is not None:
        DRIFT_SHARE.set(float(payload["share_drifted"]))
    DATASET_DRIFT.set(1.0 if payload.get("dataset_drift") else 0.0)


def main(port: int = 9300, interval: int = 30) -> None:  # pragma: no cover
    cfg = load_config()
    summary = Path(cfg.paths.artifacts_dir) / "monitoring" / "drift_summary.json"
    if not summary.is_file():
        raise FileNotFoundError(f"Run the offline drift report first: {summary}")
    _read_summary(summary)
    start_http_server(port, addr="127.0.0.1")
    log.info("Metrics exporter listening on 127.0.0.1:%d", port)
    while True:
        time.sleep(interval)
        _read_summary(summary)


if __name__ == "__main__":
    main()
