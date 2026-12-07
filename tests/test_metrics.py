import math

import numpy as np
import pytest

from fvg.evaluation.evaluator import candidate_rank_accuracy, summarize_segmentation
from fvg.evaluation.localization_metrics import box_iou, localization_accuracy
from fvg.evaluation.segmentation_metrics import mask_iou
from fvg.processing.image_processor import clamp_box


def test_box_iou_and_empty_prediction_accuracy():
    assert box_iou([0, 0, 2, 2], [1, 1, 3, 3]) == pytest.approx(1 / 7)
    assert math.isnan(localization_accuracy([], [0, 0, 2, 2], 0.5))


def test_mask_iou_handles_empty_union_and_shape_errors():
    empty = np.zeros((2, 2), dtype=bool)
    assert mask_iou(empty, empty) == 1.0
    with pytest.raises(ValueError, match="shapes differ"):
        mask_iou(empty, np.zeros((3, 2), dtype=bool))


def test_clamp_box_orders_and_bounds_coordinates():
    assert clamp_box([8, 7, -2, -1], width=6, height=5) == [0.0, 0.0, 6.0, 5.0]


def test_candidate_rank_accuracy_uses_selected_candidate():
    candidates = [
        [
            {"box": [0, 0, 1, 1], "selected": False},
            {"box": [2, 2, 4, 4], "selected": True},
        ]
    ]
    assert candidate_rank_accuracy(candidates, [[2, 2, 4, 4]]) == 1.0


def test_segmentation_summary_reports_precision_and_recall():
    predicted = [np.array([[1, 1], [0, 0]], dtype=bool)]
    target = [np.array([[1, 0], [1, 0]], dtype=bool)]
    metrics = summarize_segmentation(predicted, target)
    assert metrics["mean_mask_iou"] == pytest.approx(1 / 3)
    assert metrics["mask_precision"] == pytest.approx(0.5)
    assert metrics["mask_recall"] == pytest.approx(0.5)
