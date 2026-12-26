"""Configuration loading utilities.

Configs are plain YAML files under ``configs/``. They are merged into a single
nested dictionary and wrapped in a small dot-accessible object so call sites can
write ``cfg.model.two_tower.embedding_dim`` instead of bracket soup.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

_CONFIG_DIR = Path(os.getenv("RECSYS_CONFIG_DIR", "configs"))


class DotDict(dict):
    """Dictionary with attribute access, recursively applied."""

    def __getattr__(self, item: str) -> Any:
        try:
            value = self[item]
        except KeyError as exc:  # pragma: no cover - defensive
            raise AttributeError(item) from exc
        return DotDict(value) if isinstance(value, dict) else value

    __setattr__ = dict.__setitem__


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def load_config(config_dir: Path | str | None = None) -> DotDict:
    """Load and merge all project YAML configs into one ``DotDict``."""
    directory = Path(config_dir) if config_dir else _CONFIG_DIR
    merged: dict[str, Any] = {}
    merged.update(_read_yaml(directory / "config.yaml"))
    merged["model"] = _read_yaml(directory / "model.yaml")
    merged["features"] = _read_yaml(directory / "features.yaml")
    return DotDict(merged)
