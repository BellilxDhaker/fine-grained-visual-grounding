"""Failure categorization for candidate-preserving grounding predictions."""

from __future__ import annotations

from collections import Counter

from .localization_metrics import box_iou


def classify_error(
    predicted_iou: float | None,
    oracle_iou: float | None,
    resolved_threshold: float = 0.75,
    localization_threshold: float = 0.5,
) -> str:
    if predicted_iou is None:
        return "no_candidate"
    if (
        oracle_iou is not None
        and oracle_iou >= localization_threshold
        and predicted_iou < localization_threshold
    ):
        return "ranking_error"
    if predicted_iou < localization_threshold:
        return "localization_error"
    if predicted_iou < resolved_threshold:
        return "partial_overlap"
    return "resolved"


def analyze_errors(
    rows: list[dict],
    localized_threshold: float = 0.5,
    resolved_threshold: float = 0.75,
) -> tuple[list[dict], dict]:
    analysis = []
    counts: Counter[str] = Counter()
    for row in rows:
        candidates = row.get("predictions", row.get("candidates", []))
        selected = next((candidate for candidate in candidates if candidate.get("selected")), None)
        target = row["target_box"]
        predicted_iou = box_iou(selected["box"], target) if selected is not None else None
        oracle_iou = max((box_iou(candidate["box"], target) for candidate in candidates), default=None)
        category = classify_error(predicted_iou, oracle_iou, resolved_threshold, localized_threshold)
        counts[category] += 1
        analysis.append(
            {
                "sample_id": row["sample_id"],
                "expression": row.get("expression", ""),
                "condition": row.get("condition", "clean"),
                "original_coco_id": row.get("original_coco_id"),
                "target_box": list(target),
                "predicted_box": list(selected["box"]) if selected is not None else None,
                "box_iou": predicted_iou,
                "oracle_iou": oracle_iou,
                "error_category": category,
            }
        )
    summary = {
        "sample_count": len(rows),
        "resolved_count": counts.get("resolved", 0),
        "ranking_error_count": counts.get("ranking_error", 0),
        "localization_error_count": counts.get("localization_error", 0),
        "partial_overlap_count": counts.get("partial_overlap", 0),
        "no_candidate_count": counts.get("no_candidate", 0),
    }
    return analysis, summary
