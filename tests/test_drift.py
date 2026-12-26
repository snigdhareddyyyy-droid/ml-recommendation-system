import json

import pandas as pd
from prometheus_client import REGISTRY
from recsys.monitoring.drift import run_drift_report
from recsys.monitoring.metrics_exporter import _read_summary


def test_offline_drift_report_feeds_exporter(tmp_path):
    reference = pd.DataFrame(
        {
            "userId_idx": [0, 1] * 60,
            "movieId_idx": [0, 1, 2] * 40,
            "rating": [4.0, 4.5, 5.0] * 40,
        }
    )
    current = reference.assign(userId_idx=reference.userId_idx + 2)
    payload = run_drift_report(reference, current, tmp_path)
    summary = tmp_path / "drift_summary.json"

    assert (tmp_path / "drift_report.html").stat().st_size > 0
    assert json.loads(summary.read_text()) == payload
    assert payload == {
        "n_features": 3,
        "n_drifted": 1,
        "share_drifted": 1 / 3,
        "dataset_drift": False,
    }
    _read_summary(summary)
    assert REGISTRY.get_sample_value("recsys_drift_share") == 1 / 3
    assert REGISTRY.get_sample_value("recsys_dataset_drift") == 0
