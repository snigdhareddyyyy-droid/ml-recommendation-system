"""Validate ranker provenance against feature and retrieval artifacts."""

import json
from pathlib import Path

from recsys.data.ranking_features import FEATURE_COLUMNS, snapshot_fingerprints
from recsys.retrieval.embedding_archive import fingerprint


def verify_ranker_bundle(ranker_dir: Path, features_dir: Path, source_fingerprints: dict,
                         index_path: Path) -> dict:
    report = json.loads((ranker_dir / "ranker_report.json").read_text())
    if report["version"] != 1 or report["feature_columns"] != FEATURE_COLUMNS:
        raise ValueError("Unsupported ranker version or incompatible feature columns")
    if report["ranker_sha256"] != fingerprint(ranker_dir / "xgb_ranker.json"):
        raise ValueError("Ranker model fingerprint mismatch")
    if report["feature_fingerprints"] != snapshot_fingerprints(features_dir):
        raise ValueError("Ranker feature snapshot fingerprint mismatch")
    if report["source_fingerprints"] != source_fingerprints:
        raise ValueError("Ranker retrieval source fingerprints differ")
    if report["index_sha256"] != fingerprint(index_path):
        raise ValueError("Ranker index fingerprint mismatch")
    feature_meta = json.loads((features_dir / "metadata.json").read_text())
    if feature_meta["history_cutoff"] != report["history_cutoff"]:
        raise ValueError("Ranker feature cutoff mismatch")
    return report
