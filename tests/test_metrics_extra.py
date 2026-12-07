import math

import pytest

from fvg.evaluation.evaluator import candidate_rank_accuracy, summarize_localization
from fvg.evaluation.localization_metrics import box_iou


def test_summarize_localization_uses_configured_thresholds_and_reports_coverage():
    samples = [
        {"predicted_box": [0, 0, 2, 2], "target_box": [0, 0, 2, 2]},
        {"predicted_box": None, "target_box": [0, 0, 2, 2]},
    ]
    metrics = summarize_localization(samples, thresholds=(0.4, 0.8))
    assert metrics["num_samples"] == 2
    assert metrics["num_defined"] == 1
    assert metrics["coverage"] == pytest.approx(0.5)
    assert metrics["mean_box_iou"] == pytest.approx(1.0)
    assert metrics["accuracy_at_0.4"] == pytest.approx(1.0)
    assert metrics["accuracy_at_0.8"] == pytest.approx(1.0)


def test_summarize_localization_preserves_all_missing_values():
    metrics = summarize_localization([{"predicted_box": None, "target_box": None}])
    assert metrics["num_defined"] == 0
    assert metrics["coverage"] == 0.0
    assert math.isnan(metrics["mean_box_iou"])
    assert math.isnan(metrics["accuracy_at_0.5"])


def test_summarize_localization_rejects_invalid_thresholds():
    with pytest.raises(ValueError, match="between 0 and 1"):
        summarize_localization(
            [{"predicted_box": [0, 0, 1, 1], "target_box": [0, 0, 1, 1]}],
            thresholds=(1.2,),
        )


def test_candidate_rank_accuracy_preserves_missing_selection():
    result = candidate_rank_accuracy([[{"box": [0, 0, 1, 1], "selected": False}]], [[0, 0, 1, 1]])
    assert math.isnan(result)


@pytest.mark.parametrize(
    "box_a,box_b",
    [
        ([0, 0, math.nan, 1], [0, 0, 1, 1]),
        ([0, 0, 1, 1], [0, 0, math.inf, 1]),
        ([2, 2, 1, 1], [0, 0, 1, 1]),
    ],
)
def test_box_iou_rejects_invalid_boxes(box_a, box_b):
    with pytest.raises(ValueError):
        box_iou(box_a, box_b)
