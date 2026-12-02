"""Typed prediction records shared by inference and evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class CandidatePrediction:
    box: list[float]
    detection_score: float
    label: str = ""
    clip_score: Optional[float] = None
    mask: Optional[np.ndarray] = None
    mask_score: Optional[float] = None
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
