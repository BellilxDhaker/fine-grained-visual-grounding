"""Path resolution helpers for local model and data artifacts."""

from __future__ import annotations

import os
from pathlib import Path


def resolve_path(value: str | Path, root: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (root / path).resolve()


def resolve_model(model_root: str | Path, name: str, fallback: str) -> str:
    candidate = Path(model_root) / name
    return str(candidate) if (candidate / "config.json").is_file() else fallback


def model_root(root: Path) -> Path:
    override = os.environ.get("FVG_MODEL_ROOT")
    return resolve_path(override, root) if override else root / "checkpoints" / "hf-models"
