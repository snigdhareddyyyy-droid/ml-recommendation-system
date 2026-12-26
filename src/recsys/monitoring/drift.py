"""Offline data drift comparison between processed train and test ratings.

Writes an Evidently HTML report and a JSON summary for the optional exporter.
MovieLens user and item indices are categorical features.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from evidently import ColumnMapping
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report

from recsys.utils.config import load_config
from recsys.utils.logging import get_logger

log = get_logger(__name__)


def run_drift_report(
    reference: pd.DataFrame, current: pd.DataFrame, out_dir: Path
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    category_ids = [column for column in ("userId_idx", "movieId_idx") if column in reference]
    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference, current_data=current,
               column_mapping=ColumnMapping(categorical_features=category_ids))

    html_path = out_dir / "drift_report.html"
    report.save_html(str(html_path))

    summary = report.as_dict()
    drift = summary["metrics"][0]["result"]
    payload = {
        "n_features": drift.get("number_of_columns"),
        "n_drifted": drift.get("number_of_drifted_columns"),
        "share_drifted": drift.get("share_of_drifted_columns"),
        "dataset_drift": drift.get("dataset_drift"),
    }
    (out_dir / "drift_summary.json").write_text(json.dumps(payload, indent=2))
    log.info("Drift summary: %s", payload)
    return payload


def main() -> None:  # pragma: no cover - CLI entry point
    cfg = load_config()
    processed = Path(cfg.paths.processed_dir)
    ref = pd.read_parquet(processed / "train.parquet")
    cur = pd.read_parquet(processed / "test.parquet")
    cols = ["userId_idx", "movieId_idx", "rating"]
    run_drift_report(ref[cols], cur[cols], Path(cfg.paths.artifacts_dir) / "monitoring")


if __name__ == "__main__":
    main()
