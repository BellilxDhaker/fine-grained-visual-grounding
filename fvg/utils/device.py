"""Device selection and hardware metadata."""

from __future__ import annotations

import re

_CUDA_PATTERN = re.compile(r"^cuda(?::(\d+))?$")


def get_device(preference: str = "auto") -> str:
    try:
        import torch
    except ImportError as exc:
        raise ImportError("Device discovery requires torch.") from exc
    if not isinstance(preference, str):
        raise ValueError("Device preference must be a string.")
    preference = preference.strip().lower()
    if preference == "auto":
        return "cuda" if torch.cuda.is_available() else "mps" if _mps_available(torch) else "cpu"
    if preference == "cpu":
        return "cpu"
    if preference == "mps":
        if not _mps_available(torch):
            raise RuntimeError("MPS device requested but MPS is unavailable.")
        return "mps"
    match = _CUDA_PATTERN.match(preference)
    if match is None:
        raise ValueError(f"Unsupported device preference: {preference}")
    if not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but CUDA is unavailable: {preference}")
    index = int(match.group(1)) if match.group(1) is not None else 0
    if index >= torch.cuda.device_count():
        raise RuntimeError(f"CUDA device index is unavailable: {preference}")
    return f"cuda:{index}" if match.group(1) is not None else "cuda"


def _mps_available(torch) -> bool:
    mps = getattr(torch.backends, "mps", None)
    return bool(mps is not None and mps.is_available())


def device_metadata(device: str | None = None) -> dict:
    try:
        import torch
    except ImportError as exc:
        raise ImportError("Device metadata requires torch.") from exc
    selected = get_device(device or "auto")
    metadata: dict[str, object] = {"device": selected, "torch_version": torch.__version__}
    if selected.startswith("cuda") and torch.cuda.is_available():
        index = torch.device(selected).index or 0
        metadata.update(
            {
                "cuda_version": torch.version.cuda,
                "gpu_name": torch.cuda.get_device_name(index),
                "gpu_memory_bytes": torch.cuda.get_device_properties(index).total_memory,
            }
        )
    return metadata
