import copy
import os
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = next(
    (
        candidate
        for candidate in (
            Path(__file__).resolve().parents[1] / "config" / "default.yaml",
            Path(__file__).resolve().with_name("default.yaml"),
            Path(__file__).resolve().parents[2] / "config" / "default.yaml",
        )
        if candidate.is_file()
    ),
    Path(__file__).resolve().parents[2] / "config" / "default.yaml",
)


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    configured_path = os.getenv("MEDLIT_CONFIG")
    config_path = (
        Path(path)
        if path is not None
        else Path(configured_path)
        if configured_path
        else DEFAULT_CONFIG_PATH
    )
    with config_path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"Configuration must be a YAML mapping: {config_path}")
    return loaded


def get_config(path: str | Path | None = None) -> dict[str, Any]:
    return copy.deepcopy(load_config(path))
