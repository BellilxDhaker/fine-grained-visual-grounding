"""Sample manifest loading, saving, and validation."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from fvg.schemas import SampleRecord


def load_sample_manifest(
    path: str | Path, root: str | Path | None = None, limit: int | None = None
) -> list[SampleRecord]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    records = payload.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError(f"Manifest contains no records: {path}")
    loaded = [SampleRecord.from_dict(record) for record in records[:limit]]
    if root is not None:
        base = Path(root)
        loaded = [
            replace(record, image_path=str(base / record.image_path))
            if not Path(record.image_path).is_absolute()
            else record
            for record in loaded
        ]
    return loaded


def save_sample_manifest(
    records: list[SampleRecord],
    path: str | Path,
    metadata: dict[str, Any] | None = None,
) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": "armelyara/refcoco-d",
        "sample_size": len(records),
        "metadata": metadata or {},
        "records": [record.to_dict() for record in records],
    }
    destination.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return destination


def validate_sample_records(records: list[SampleRecord]) -> list[str]:
    issues = []
    seen = set()
    for record in records:
        if record.sample_id in seen:
            issues.append(f"Duplicate sample_id: {record.sample_id}")
        seen.add(record.sample_id)
        if not record.expression.strip():
            issues.append(f"{record.sample_id}: empty expression")
        if len(record.target_box) != 4:
            issues.append(f"{record.sample_id}: target_box must contain four values")
        if record.image_width <= 0 or record.image_height <= 0:
            issues.append(f"{record.sample_id}: invalid image dimensions")
    return issues
