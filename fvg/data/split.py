"""Persisted, image-disjoint split definitions."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class SplitDefinition:
    name: str
    seed: int
    dev_fraction: float
    dev_sample_ids: list[str]
    test_sample_ids: list[str]
    dev_image_ids: list[int | str] = field(default_factory=list)
    test_image_ids: list[int | str] = field(default_factory=list)
    provenance: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict) -> SplitDefinition:
        return cls(**value)

    def save(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
        return destination

    @classmethod
    def load(cls, path: str | Path) -> SplitDefinition:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
