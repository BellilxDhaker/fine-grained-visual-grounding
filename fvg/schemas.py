"""Versioned data records shared by data loading, inference, and evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

SCHEMA_VERSION = 1


@dataclass(frozen=True)
class SampleRecord:
    sample_id: str
    image_path: str
    expression: str
    target_box: list[float]
    image_width: int
    image_height: int
    ref_id: int | str | None = None
    original_coco_id: int | str | None = None
    condition: str = "clean"
    target_mask_path: str | None = None
    distractor_expressions: list[str] = field(default_factory=list)
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> SampleRecord:
        data = dict(value)
        data.setdefault("schema_version", SCHEMA_VERSION)
        if data["schema_version"] != SCHEMA_VERSION:
            raise ValueError(f"Unsupported sample schema version: {data['schema_version']}")
        return cls(**data)


@dataclass(frozen=True)
class PredictionRecord:
    sample_id: str
    box: list[float]
    detection_score: float
    label: str = ""
    clip_score: float | None = None
    mask_score: float | None = None
    selected: bool = False
    candidate_index: int = 0
    error: str | None = None
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> PredictionRecord:
        data = dict(value)
        data.setdefault("schema_version", SCHEMA_VERSION)
        if data["schema_version"] != SCHEMA_VERSION:
            raise ValueError(f"Unsupported prediction schema version: {data['schema_version']}")
        return cls(**data)


@dataclass(frozen=True)
class EvaluationRecord:
    sample_id: str
    target_box: list[float]
    predicted_box: list[float] | None
    box_iou: float | None
    error_category: str = "resolved"
    original_coco_id: int | str | None = None
    condition: str = "clean"
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> EvaluationRecord:
        data = dict(value)
        data.setdefault("schema_version", SCHEMA_VERSION)
        if data["schema_version"] != SCHEMA_VERSION:
            raise ValueError(f"Unsupported evaluation schema version: {data['schema_version']}")
        return cls(**data)
