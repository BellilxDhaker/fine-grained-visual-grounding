"""Evaluation aggregation that preserves unavailable values as null/NaN."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

from .localization_metrics import box_iou
from .segmentation_metrics import mask_iou


def _validate_thresholds(thresholds: Sequence[float]) -> list[float]:
    values = [float(threshold) for threshold in thresholds]
    if not values:
        raise ValueError("At least one IoU threshold is required.")
    if any(not 0 <= value <= 1 for value in values):
        raise ValueError("IoU thresholds must be between 0 and 1.")
    if len(set(values)) != len(values):
        raise ValueError("IoU thresholds must be unique.")
    return values


def summarize_localization(samples: Iterable[dict], thresholds: Sequence[float] = (0.5, 0.75)) -> dict:
    rows = list(samples)
    if not rows:
        raise ValueError("Cannot evaluate an empty sample collection.")
    values = _validate_thresholds(thresholds)
    ious = []
    for row in rows:
        predicted_box = row.get("predicted_box")
        target_box = row.get("target_box")
        if predicted_box is None or target_box is None:
            ious.append(float("nan"))
        else:
            ious.append(box_iou(predicted_box, target_box))
    scores = np.asarray(ious, dtype=float)
    defined = np.isfinite(scores)
    summary = {
        "num_samples": len(rows),
        "num_defined": int(defined.sum()),
        "coverage": float(defined.mean()),
        "mean_box_iou": float(scores[defined].mean()) if defined.any() else float("nan"),
    }
    for threshold in values:
        key = f"accuracy_at_{threshold:g}"
        summary[key] = float((scores[defined] >= threshold).mean()) if defined.any() else float("nan")
    return summary


def summarize_segmentation(predicted_masks, target_masks) -> dict:
    predictions, targets = list(predicted_masks), list(target_masks)
    if len(predictions) != len(targets):
        raise ValueError("Predicted and target mask counts differ.")
    if not predictions:
        raise ValueError("Cannot evaluate an empty mask collection.")
    scores = [mask_iou(pred, truth) for pred, truth in zip(predictions, targets, strict=True)]
    true_positive = sum(
        int(np.logical_and(np.asarray(pred, dtype=bool), np.asarray(truth, dtype=bool)).sum())
        for pred, truth in zip(predictions, targets, strict=True)
    )
    predicted_positive = sum(int(np.asarray(pred, dtype=bool).sum()) for pred in predictions)
    target_positive = sum(int(np.asarray(truth, dtype=bool).sum()) for truth in targets)
    precision = true_positive / predicted_positive if predicted_positive else 0.0
    recall = true_positive / target_positive if target_positive else 0.0
    return {
        "num_samples": len(scores),
        "mean_mask_iou": float(np.mean(scores)),
        "mask_precision": float(precision),
        "mask_recall": float(recall),
    }


def candidate_rank_accuracy(candidate_lists, target_boxes, iou_threshold: float = 0.5) -> float:
    thresholds = _validate_thresholds([iou_threshold])
    lists, targets = list(candidate_lists), list(target_boxes)
    if len(lists) != len(targets):
        raise ValueError("Candidate and target counts differ.")
    if not lists:
        raise ValueError("Cannot evaluate an empty candidate collection.")
    correct = []
    for candidates, target in zip(lists, targets, strict=True):
        selected = next((candidate for candidate in candidates if candidate.get("selected")), None)
        if selected is None:
            correct.append(float("nan"))
        else:
            correct.append(float(box_iou(selected["box"], target) >= thresholds[0]))
    scores = np.asarray(correct, dtype=float)
    defined = np.isfinite(scores)
    return float(scores[defined].mean()) if defined.any() else float("nan")
