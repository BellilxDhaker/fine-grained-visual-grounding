"""Typed prediction records shared by inference and evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CandidatePrediction:
    box: list[float]
    detection_score: float
    label: str = ""
    clip_score: float | None = None
    mask: np.ndarray | None = None
    mask_score: float | None = None
    selected: bool = False

    def to_record(self) -> dict:
        return {
            "box": list(self.box),
            "detection_score": self.detection_score,
            "label": self.label,
            "clip_score": self.clip_score,
            "mask_score": self.mask_score,
            "selected": self.selected,
        }
