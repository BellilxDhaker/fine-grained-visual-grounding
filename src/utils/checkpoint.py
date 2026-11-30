"""Local checkpoint validation and lightweight file metadata."""

from __future__ import annotations

from pathlib import Path


def _resolved_checkpoint(path: str | Path) -> Path:
    if path is None or not str(path).strip():
        raise ValueError("A checkpoint path is required.")
    return Path(path).expanduser().resolve()


def checkpoint_info(path: str | Path) -> dict:
    checkpoint = _resolved_checkpoint(path)
    if not checkpoint.is_file():
        return {"path": str(checkpoint), "available": False, "size_bytes": None}
    stat = checkpoint.stat()
    return {
        "path": str(checkpoint),
        "available": True,
        "size_bytes": stat.st_size,
        "modified_time": stat.st_mtime,
    }


def require_checkpoint(path: str | Path) -> Path:
    info = checkpoint_info(path)
    if not info["available"]:
        raise FileNotFoundError(f"Required model checkpoint is unavailable: {info['path']}")
    return Path(info["path"])
