"""Configuration loading utilities.

Loads YAML configuration files from the project's `configs/` directory.
No paths are hardcoded elsewhere in the codebase; every module reads paths
through this module so behavior stays consistent across local, Colab, and
Docker environments.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict

import yaml


def get_project_root() -> Path:
    """Return the project root directory.

    Resolution order:
    1. `PROJECT_ROOT` environment variable, if set.
    2. Walk up from this file until a directory containing `configs/` is found.
    """
    env_root = os.environ.get("PROJECT_ROOT")
    if env_root:
        return Path(env_root).resolve()

    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "configs").is_dir():
            return parent

    raise RuntimeError(
        "Could not locate project root (no 'configs' directory found in any "
        "parent of src/utils/config.py). Set the PROJECT_ROOT environment "
        "variable explicitly if the project has been relocated."
    )


def load_yaml_config(config_name: str) -> Dict[str, Any]:
    """Load a YAML config file by name from the configs/ directory.

    Args:
        config_name: File name (e.g. "dataset.yaml") or bare stem (e.g. "dataset").

    Returns:
        Parsed YAML content as a dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist.
    """
    if not config_name.endswith((".yaml", ".yml")):
        config_name = f"{config_name}.yaml"

    config_path = get_project_root() / "configs" / config_name
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(relative_path: str) -> Path:
    """Resolve a path relative to the project root into an absolute Path."""
    return get_project_root() / relative_path


class DatasetConfig:
    """Typed accessor around configs/dataset.yaml."""

    def __init__(self, raw: Dict[str, Any] | None = None):
        self.raw = raw or load_yaml_config("dataset.yaml")

    @property
    def raw_dir(self) -> Path:
        return resolve_path(self.raw["paths"]["raw_dir"])

    @property
    def processed_dir(self) -> Path:
        return resolve_path(self.raw["paths"]["processed_dir"])

    @property
    def external_dir(self) -> Path:
        return resolve_path(self.raw["paths"]["external_dir"])

    @property
    def annotated_dataset_path(self) -> Path:
        return self.raw_dir / self.raw["annotated_dataset"]["filename"]

    @property
    def labels(self) -> list[str]:
        return list(self.raw["labels"]["tags"])

    def reference_dataset_path(self, key: str) -> Path:
        entry = self.raw["reference_datasets"][key]
        return self.raw_dir / entry["filename"]


class ModelConfig:
    """Typed accessor around configs/model.yaml."""

    def __init__(self, raw: Dict[str, Any] | None = None):
        self.raw = raw or load_yaml_config("model.yaml")

    @property
    def active_model_key(self) -> str:
        return self.raw["active_model"]

    @property
    def active_model(self) -> Dict[str, Any]:
        return self.raw["models"][self.active_model_key]

    def model(self, key: str) -> Dict[str, Any]:
        return self.raw["models"][key]

    @property
    def max_seq_length(self) -> int:
        return int(self.raw["max_seq_length"])

    @property
    def num_labels(self) -> int:
        return int(self.raw["num_labels"])


class TrainingConfig:
    """Typed accessor around configs/training.yaml."""

    def __init__(self, raw: Dict[str, Any] | None = None):
        self.raw = raw or load_yaml_config("training.yaml")

    @property
    def seed(self) -> int:
        return int(self.raw["seed"])

    @property
    def learning_rate(self) -> float:
        return float(self.raw["optimizer"]["learning_rate"])

    @property
    def epochs(self) -> int:
        return int(self.raw["epochs"])

    @property
    def train_batch_size(self) -> int:
        return int(self.raw["batch_size"]["train"])

    @property
    def eval_batch_size(self) -> int:
        return int(self.raw["batch_size"]["eval"])
