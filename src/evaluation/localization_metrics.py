"""Bounding-box overlap and thresholded localization accuracy."""

from __future__ import annotations

import math


def box_iou(box_a, box_b) -> float:
    if len(box_a) != 4 or len(box_b) != 4:
        raise ValueError("Boxes must each contain four coordinates.")
    coordinates = list(map(float, box_a)) + list(map(float, box_b))
    if not all(math.isfinite(value) for value in coordinates):
        raise ValueError("Box coordinates must be finite.")
    ax1, ay1, ax2, ay2 = coordinates[:4]
    bx1, by1, bx2, by2 = coordinates[4:]
    if ax2 < ax1 or ay2 < ay1 or bx2 < bx1 or by2 < by1:
        raise ValueError("Box coordinates must be ordered as [x_min, y_min, x_max, y_max].")
    intersection = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(
        0.0, min(ay2, by2) - max(ay1, by1)
    )
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def localization_accuracy(predicted_boxes, target_box, threshold: float) -> float:
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1.")
    if not predicted_boxes:
        return float("nan")
    return float(max(box_iou(box, target_box) for box in predicted_boxes) >= threshold)
