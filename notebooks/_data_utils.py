"""Backward-compatible notebook helpers backed by the fvg package."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from fvg.data.manifest import load_sample_manifest as _load_sample_manifest
from fvg.utils.paths import resolve_model as _resolve_model

__all__ = ["load_manifest", "open_record_image", "resolve_model"]


def load_manifest(manifest_path: str | Path, root: Path, limit: int | None = None) -> list[dict]:
    records = _load_sample_manifest(manifest_path, limit=limit)
    return [{**record.to_dict(), "resolved_image_path": str(root / record.image_path)} for record in records]


def open_record_image(record: dict) -> Image.Image:
    with Image.open(record["resolved_image_path"]) as image:
        return image.convert("RGB")


def resolve_model(model_root: str | Path, name: str, fallback: str) -> str:
    return _resolve_model(model_root, name, fallback)
