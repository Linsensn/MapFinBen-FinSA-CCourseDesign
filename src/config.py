"""YAML configuration loading with a shared base file."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise TypeError(f"{path} must contain a YAML mapping")
    return data


def load_config(path: str | Path, base_path: str | Path | None = None) -> dict[str, Any]:
    """Load an experiment YAML on top of ``configs/base.yaml``."""
    experiment_path = Path(path)
    if not experiment_path.is_absolute():
        experiment_path = REPO_ROOT / experiment_path
    if base_path is None:
        base_path = REPO_ROOT / "configs" / "base.yaml"
    base = load_yaml(Path(base_path))
    experiment = load_yaml(experiment_path)
    config = deep_merge(base, experiment)
    config["_config_path"] = str(experiment_path)
    return config


def repo_path(*parts: str) -> Path:
    return REPO_ROOT.joinpath(*parts)
