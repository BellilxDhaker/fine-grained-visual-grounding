"""Shared data loading helpers for the executed notebooks."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image


def load_manifest(manifest_path: str | Path, root: Path, limit: int | None = None) -> list[dict]:
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    records = manifest["records"]
    for record in records:
        record["resolved_image_path"] = str(root / record["image_path"])
    return records if limit is None else records[:limit]


def open_record_image(record: dict) -> Image.Image:
    with Image.open(record["resolved_image_path"]) as image:
        return image.convert("RGB")


def resolve_model(model_root: str | Path, name: str, fallback: str) -> str:
    candidate = Path(model_root) / name
    return str(candidate) if (candidate / "config.json").is_file() else fallback
