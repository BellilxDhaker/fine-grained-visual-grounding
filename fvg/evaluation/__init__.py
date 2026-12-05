"""Evaluation metrics, error analysis, ablations, and batch summaries."""

from .ablation import rank_ablation
from .batch import evaluate_batch
from .bootstrap import grouped_bootstrap_ci
from .error_analysis import analyze_errors, classify_error
from .evaluator import (
    candidate_rank_accuracy,
    summarize_localization,
    summarize_segmentation,
)
from .localization_metrics import box_iou, localization_accuracy
from .segmentation_metrics import mask_iou

__all__ = [
    "analyze_errors",
    "box_iou",
    "candidate_rank_accuracy",
    "classify_error",
    "evaluate_batch",
    "grouped_bootstrap_ci",
    "localization_accuracy",
    "mask_iou",
    "rank_ablation",
    "summarize_localization",
    "summarize_segmentation",
]
