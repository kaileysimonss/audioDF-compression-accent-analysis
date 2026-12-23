"""Reading the shared config and handling the --model option."""

from __future__ import annotations

from pathlib import Path

import yaml

# Repo root: src/evaluation/config.py -> src/evaluation -> src -> repo
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "config.yaml"


def load_config(path: str | Path | None = None) -> dict:
    """Read configs/config.yaml (or another config file) into a dict."""
    path = Path(path) if path is not None else DEFAULT_CONFIG
    with open(path) as f:
        return yaml.safe_load(f)


def select_models(arg: str | None, config: dict) -> list[str]:
    """Turn the --model option into a list of model names.

    "all" (or None) gives every model in config["models"]. Any other value must
    be one of those names.
    """
    available = list(config["models"])
    if arg is None or arg == "all":
        return available
    if arg not in available:
        raise ValueError(
            f"Unknown model {arg!r}. Choose one of {available} or 'all' "
            "(models are listed under 'models' in configs/config.yaml)."
        )
    return [arg]
