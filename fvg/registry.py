"""Local JSONL experiment registry with reproducibility metadata."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not (value == value and abs(value) != float("inf")):
        return None
    return value


def hash_paths(paths: list[str | Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(map(Path, paths)):
        digest.update(str(path).encode("utf-8"))
        if path.is_file():
            digest.update(path.read_bytes())
    return digest.hexdigest()


def config_fingerprint(root: str | Path) -> str:
    return hash_paths(sorted((Path(root) / "configs").glob("*.yaml")))


def dataset_fingerprint(paths: list[str | Path]) -> str:
    return hash_paths(paths)


def git_metadata(root: str | Path) -> dict:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": bool(status.strip())}


@dataclass
class RunRecord:
    run_id: str
    created_at: str
    command: str
    config_fingerprint: str
    dataset_fingerprint: str
    git_commit: str | None
    git_dirty: bool | None
    device: str | None = None
    metrics: dict = field(default_factory=dict)
    artifacts: dict = field(default_factory=dict)
    notes: str = ""
    schema_version: int = 1

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict) -> RunRecord:
        return cls(**value)


class RunRegistry:
    def __init__(self, root: str | Path, path: str | Path | None = None):
        self.root = Path(root)
        self.path = Path(path) if path is not None else self.root / "outputs" / "registry" / "runs.jsonl"

    def _validate_run_id(self, run_id: str) -> None:
        if not _RUN_ID.match(run_id) or run_id in {".", ".."}:
            raise ValueError(f"Invalid run_id: {run_id!r}")

    def runs(self) -> list[RunRecord]:
        if not self.path.is_file():
            return []
        return [
            RunRecord.from_dict(json.loads(line))
            for line in self.path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def get(self, run_id: str) -> RunRecord:
        for record in self.runs():
            if record.run_id == run_id:
                return record
        raise KeyError(f"Unknown run_id: {run_id}")

    def record(
        self,
        run_id: str,
        command: str,
        dataset_paths: list[str | Path] | None = None,
        device: str | None = None,
        metrics: dict | None = None,
        artifacts: dict | None = None,
        notes: str = "",
        replace: bool = False,
    ) -> RunRecord:
        self._validate_run_id(run_id)
        existing = {record.run_id for record in self.runs()}
        if run_id in existing and not replace:
            raise ValueError(f"Run already registered: {run_id}")
        git = git_metadata(self.root)
        record = RunRecord(
            run_id=run_id,
            created_at=datetime.now(timezone.utc).isoformat(),
            command=command,
            config_fingerprint=config_fingerprint(self.root),
            dataset_fingerprint=dataset_fingerprint(dataset_paths or []),
            git_commit=git["commit"],
            git_dirty=git["dirty"],
            device=device,
            metrics=_json_safe(metrics or {}),
            artifacts=_json_safe(artifacts or {}),
            notes=notes,
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if replace:
            records = [item for item in self.runs() if item.run_id != run_id]
            records.append(record)
            self.path.write_text(
                "".join(json.dumps(item.to_dict(), allow_nan=False) + "\n" for item in records),
                encoding="utf-8",
            )
        else:
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record.to_dict(), allow_nan=False) + "\n")
        return record

    def summary_rows(self) -> list[dict]:
        rows = []
        for record in self.runs():
            localization = record.metrics.get("localization", {})
            rows.append(
                {
                    "run_id": record.run_id,
                    "created_at": record.created_at,
                    "dataset_fingerprint": record.dataset_fingerprint[:12],
                    "git_commit": (record.git_commit or "unknown")[:12],
                    "device": record.device or "unknown",
                    "mean_box_iou": localization.get("mean_box_iou"),
                    "accuracy_at_0.5": localization.get("accuracy_at_0.5"),
                    "accuracy_at_0.75": localization.get("accuracy_at_0.75"),
                }
            )
        return rows
