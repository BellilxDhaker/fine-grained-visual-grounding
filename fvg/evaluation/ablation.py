"""Ablations comparing detector ranking, CLIP ranking, and oracle candidates."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .localization_metrics import box_iou


def _best(candidates: list[dict], key: str) -> dict | None:
    if not candidates:
        return None

    def score(candidate: dict) -> float:
        value = candidate.get(key)
        return float("-inf") if value is None else float(value)

    return max(candidates, key=score)


def rank_ablation(rows: Sequence[dict], thresholds: Sequence[float] = (0.5, 0.75)) -> dict:
    values = [float(threshold) for threshold in thresholds]
    results: dict[str, list[float]] = {}
    for row in rows:
        candidates = row.get("predictions", [])
        target = row["target_box"]
        choices = {
            "detection_top1": _best(candidates, "detection_score"),
            "clip_top1": _best(candidates, "clip_score") or _best(candidates, "detection_score"),
        }
        for name, candidate in choices.items():
            score = box_iou(candidate["box"], target) if candidate is not None else None
            for threshold in values:
                results.setdefault(f"{name}_accuracy_at_{threshold:g}", []).append(
                    float(score is not None and score >= threshold)
                )
    return {key: float(np.mean(scores)) if scores else float("nan") for key, scores in results.items()}
