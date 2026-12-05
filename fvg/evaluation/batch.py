"""Evaluation of durable batch prediction records."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image

from .ablation import rank_ablation
from .bootstrap import grouped_bootstrap_ci
from .error_analysis import analyze_errors
from .evaluator import candidate_rank_accuracy, summarize_localization
from .localization_metrics import box_iou
from .segmentation_metrics import mask_iou


def _selected(row: dict) -> dict | None:
    return next((item for item in row.get("predictions", []) if item.get("selected")), None)


def _group_key(row: dict) -> object:
    return row.get("original_coco_id") or row["sample_id"]


def _localization_rows(rows: Sequence[dict]) -> list[dict]:
    return [
        {
            "sample_id": row["sample_id"],
            "target_box": row["target_box"],
            "predicted_box": selected["box"] if (selected := _selected(row)) else None,
        }
        for row in rows
    ]


def _load_mask(path: str | Path, root: Path) -> np.ndarray:
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = root / resolved
    if resolved.suffix == ".npy":
        return np.load(resolved) > 0
    with Image.open(resolved) as image:
        return np.asarray(image.convert("L")) > 0


def evaluate_batch(
    rows: list[dict],
    thresholds: Sequence[float] = (0.5, 0.75),
    include_segmentation: bool = False,
    root: str | Path | None = None,
    bootstrap_samples: int = 1000,
    seed: int = 42,
) -> dict:
    if not rows:
        raise ValueError("Cannot evaluate an empty batch.")
    values = [float(value) for value in thresholds]
    localization = summarize_localization(_localization_rows(rows), values)
    ious = []
    groups = []
    for row in rows:
        selected = _selected(row)
        if selected is None:
            continue
        ious.append(box_iou(selected["box"], row["target_box"]))
        groups.append(_group_key(row))
    confidence_intervals = {}
    if ious:
        confidence_intervals["mean_box_iou"] = grouped_bootstrap_ci(
            ious, groups, n_boot=bootstrap_samples, seed=seed
        )
        for threshold in values:
            confidence_intervals[f"accuracy_at_{threshold:g}"] = grouped_bootstrap_ci(
                [float(value >= threshold) for value in ious],
                groups,
                n_boot=bootstrap_samples,
                seed=seed,
            )
    oracle_scores = []
    for row in rows:
        scores = [box_iou(candidate["box"], row["target_box"]) for candidate in row.get("predictions", [])]
        oracle_scores.append(max(scores) if scores else None)
    oracle = {
        f"oracle_recall_at_{threshold:g}": float(
            np.mean([score is not None and score >= threshold for score in oracle_scores])
        )
        for threshold in values
    }
    conditions = {}
    for condition in sorted({row.get("condition", "clean") for row in rows}):
        subset = [row for row in rows if row.get("condition", "clean") == condition]
        conditions[condition] = summarize_localization(_localization_rows(subset), values)
    _, error_summary = analyze_errors(rows)
    summary = {
        "num_samples": len(rows),
        "num_errors": sum(1 for row in rows if row.get("error")),
        "localization": localization,
        "candidate_rank_accuracy": candidate_rank_accuracy(
            [row.get("predictions", []) for row in rows],
            [row["target_box"] for row in rows],
            iou_threshold=values[0],
        ),
        "oracle": oracle,
        "confidence_intervals": confidence_intervals,
        "conditions": conditions,
        "error_analysis": error_summary,
        "rank_ablation": rank_ablation(rows, values),
        "mean_candidate_count": float(np.mean([len(row.get("predictions", [])) for row in rows])),
    }
    if include_segmentation:
        segment_rows = []
        for row in rows:
            selected = _selected(row)
            if not selected or not selected.get("mask_path") or not row.get("target_mask_path"):
                continue
            if root is None:
                raise ValueError("root is required to load persisted segmentation masks.")
            predicted = _load_mask(selected["mask_path"], Path(root))
            target = _load_mask(row["target_mask_path"], Path(root))
            segment_rows.append((row["sample_id"], mask_iou(predicted, target)))
        if segment_rows:
            scores = [score for _, score in segment_rows]
            summary["segmentation"] = {
                "num_samples": len(scores),
                "mean_mask_iou": float(np.mean(scores)),
                "accuracy_at_0.5": float(np.mean(np.asarray(scores) >= 0.5)),
                "accuracy_at_0.75": float(np.mean(np.asarray(scores) >= 0.75)),
            }
    return summary
