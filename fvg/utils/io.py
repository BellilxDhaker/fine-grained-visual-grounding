"""Durable experiment output helpers."""

from __future__ import annotations

import csv
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

_EXPERIMENT_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def _json_safe(value):
    if isinstance(value, dict):
        return {
            str(key) if not isinstance(key, (str, int, float, bool)) or key is None else key: _json_safe(item)
            for key, item in value.items()
        }
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def _csv_safe_record(record: dict) -> dict:
    safe = _json_safe(record)
    return {
        key: json.dumps(value, allow_nan=False) if isinstance(value, (dict, list, tuple)) else value
        for key, value in safe.items()
    }


def _validated_output_path(output_dir: str | Path, experiment_id: str, suffix: str) -> Path:
    if not isinstance(experiment_id, str) or not _EXPERIMENT_ID_PATTERN.match(experiment_id):
        raise ValueError(f"Invalid experiment_id: {experiment_id!r}")
    if experiment_id in {".", ".."}:
        raise ValueError(f"Invalid experiment_id: {experiment_id!r}")
    directory = Path(output_dir).resolve()
    path = (directory / f"{experiment_id}{suffix}").resolve()
    if not path.is_relative_to(directory):
        raise ValueError(f"Experiment output escapes the output directory: {experiment_id!r}")
    directory.mkdir(parents=True, exist_ok=True)
    return path


def save_metrics(metrics: dict, output_dir: str | Path, experiment_id: str) -> tuple[Path, Path]:
    """Save experiment metrics as JSON and one-row CSV, without inventing missing scores."""
    json_path = _validated_output_path(output_dir, experiment_id, ".json")
    csv_path = json_path.with_suffix(".csv")
    record = dict(metrics)
    record.setdefault("experiment_id", experiment_id)
    record.setdefault("timestamp_utc", datetime.now(timezone.utc).isoformat())
    record = _json_safe(record)
    json_path.write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(record))
        writer.writeheader()
        writer.writerow(_csv_safe_record(record))
    return json_path, csv_path


def save_records(records: list[dict], json_path: str | Path, csv_path: str | Path) -> None:
    """Persist prediction/metric records in JSON and CSV formats."""
    json_file, csv_file = Path(json_path), Path(csv_path)
    json_file.parent.mkdir(parents=True, exist_ok=True)
    csv_file.parent.mkdir(parents=True, exist_ok=True)
    safe_records = [_json_safe(record) for record in records]
    json_file.write_text(json.dumps(safe_records, indent=2, allow_nan=False), encoding="utf-8")
    fieldnames = sorted({key for record in safe_records for key in record})
    with csv_file.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(_csv_safe_record(record) for record in safe_records)


def save_markdown_table(records: list[dict], output_path: str | Path) -> Path:
    """Write a small Markdown table from actual metric or experiment records."""
    if not records:
        raise ValueError("Cannot create a result table from no records.")
    safe_records = [_json_safe(record) for record in records]
    columns = list(dict.fromkeys(key for record in safe_records for key in record))

    def cell(value):
        if value is None:
            return "n/a"
        return str(value).replace("|", "\\|").replace("\n", " ")

    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    lines.extend(
        "| " + " | ".join(cell(record.get(column)) for column in columns) + " |"
        for record in safe_records
    )
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
