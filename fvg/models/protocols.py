"""Protocols for swappable detectors, scorers, and segmenters."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np
from PIL import Image


class Detector(Protocol):
    def detect(
        self,
        image: Image.Image,
        expression: str,
        box_threshold: float = 0.25,
        text_threshold: float = 0.25,
        max_candidates: int | None = 100,
    ) -> list[dict]: ...


class Scorer(Protocol):
    def score_regions(
        self, regions: Sequence[Image.Image], text: str, batch_size: int = 16
    ) -> np.ndarray: ...


class Segmenter(Protocol):
    def predict_boxes(
        self, image: Image.Image, boxes: Sequence[Sequence[float]], multimask_output: bool = True
    ) -> list[tuple[np.ndarray, np.ndarray]]: ...
