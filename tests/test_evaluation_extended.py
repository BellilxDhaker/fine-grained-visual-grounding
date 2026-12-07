import numpy as np
import pytest

from fvg.evaluation.batch import evaluate_batch
from fvg.evaluation.bootstrap import grouped_bootstrap_ci
from fvg.evaluation.error_analysis import analyze_errors, classify_error


def row(sample_id, target, predicted, oracle=None, coco_id=1):
    candidates = [{"box": predicted, "selected": True}]
    if oracle is not None and oracle != predicted:
        candidates.append({"box": oracle, "selected": False})
    return {
        "sample_id": sample_id,
        "expression": "object",
        "target_box": target,
        "condition": "clean",
        "original_coco_id": coco_id,
        "predictions": candidates,
        "target_mask_path": None,
    }


def test_classify_error_categories():
    assert classify_error(None, 0.9) == "no_candidate"
    assert classify_error(0.2, 0.9) == "ranking_error"
    assert classify_error(0.2, 0.2) == "localization_error"
    assert classify_error(0.6, 0.6) == "partial_overlap"
    assert classify_error(0.9, 0.9) == "resolved"


def test_error_analysis_summarizes_candidate_preserving_failures():
    rows = [
        row("a", [0, 0, 2, 2], [0, 0, 2, 2]),
        row("b", [0, 0, 2, 2], [2, 2, 4, 4], oracle=[0, 0, 2, 2]),
        row("c", [0, 0, 2, 2], [2, 2, 4, 4]),
    ]
    analysis, summary = analyze_errors(rows)
    assert len(analysis) == 3
    assert summary == {
        "sample_count": 3,
        "resolved_count": 1,
        "ranking_error_count": 1,
        "localization_error_count": 1,
        "partial_overlap_count": 0,
        "no_candidate_count": 0,
    }


def test_grouped_bootstrap_ci_returns_estimate_and_bounds():
    result = grouped_bootstrap_ci([1.0, 0.0, 1.0, 0.0], [1, 1, 2, 2], n_boot=50, seed=1)
    assert result["estimate"] == pytest.approx(0.5)
    assert 0 <= result["low"] <= result["high"] <= 1
    assert result["num_groups"] == 2


def test_evaluate_batch_reports_localization_oracle_and_conditions():
    rows = [
        row("a", [0, 0, 2, 2], [0, 0, 2, 2]),
        row("b", [0, 0, 2, 2], [2, 2, 4, 4], oracle=[0, 0, 2, 2]),
        row("c", [0, 0, 2, 2], [2, 2, 4, 4]),
    ]
    summary = evaluate_batch(rows, thresholds=(0.5, 0.75), bootstrap_samples=20)
    assert summary["num_samples"] == 3
    assert summary["localization"]["accuracy_at_0.5"] == pytest.approx(1 / 3)
    assert summary["oracle"]["oracle_recall_at_0.5"] == pytest.approx(2 / 3)
    assert summary["error_analysis"]["ranking_error_count"] == 1
    assert "clean" in summary["conditions"]
    assert np.isfinite(summary["mean_candidate_count"])


def test_rank_ablation_compares_detection_clip_and_oracle():
    rows = [
        {
            "sample_id": "a",
            "target_box": [0, 0, 2, 2],
            "predictions": [
                {"box": [0, 0, 2, 2], "detection_score": 0.4, "clip_score": 0.9},
                {"box": [2, 2, 4, 4], "detection_score": 0.9, "clip_score": 0.1},
            ],
        }
    ]
    summary = evaluate_batch(rows, bootstrap_samples=10)
    assert summary["rank_ablation"]["detection_top1_accuracy_at_0.5"] == 0.0
    assert summary["rank_ablation"]["clip_top1_accuracy_at_0.5"] == 1.0
