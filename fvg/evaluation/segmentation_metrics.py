"""Binary segmentation overlap metrics."""

from __future__ import annotations

import numpy as np


def mask_iou(prediction, target) -> float:
    pred = np.asarray(prediction, dtype=bool)
    truth = np.asarray(target, dtype=bool)
    if pred.shape != truth.shape:
        raise ValueError(f"Mask shapes differ: {pred.shape} != {truth.shape}")
    union = float(np.logical_or(pred, truth).sum())
    if union == 0:
        return 1.0
    intersection = float(np.logical_and(pred, truth).sum())
    return intersection / union
