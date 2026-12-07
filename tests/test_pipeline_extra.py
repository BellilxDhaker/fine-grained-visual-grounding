import numpy as np
import pytest
from PIL import Image

from fvg.pipeline.grounding_pipeline import GroundingPipeline


class FakeDetector:
    def detect(self, *args):
        return [
            {"box": [0, 0, 2, 2], "detection_score": 0.9},
            {"box": [2, 2, 4, 4], "detection_score": 0.7},
        ]


class FakeSegmenter:
    def __init__(self):
        self.calls = []

    def predict_boxes(self, image, boxes, multimask_output=True):
        results = []
        for box in boxes:
            self.calls.append(list(box))
            masks = np.zeros((2, 4, 4), dtype=bool)
            masks[1, 0:2, 0:2] = True
            results.append((masks, np.array([0.2, 0.8])))
        return results


def test_pipeline_selects_best_mask_for_selected_candidate():
    segmenter = FakeSegmenter()
    pipeline = GroundingPipeline(FakeDetector(), segmenter=segmenter)
    predictions = pipeline.predict(Image.new("RGB", (4, 4)), "object")
    assert len(segmenter.calls) == 1
    assert predictions[0].mask_score == pytest.approx(0.8)
    assert predictions[0].mask is not None
    assert predictions[1].mask is None


def test_pipeline_can_segment_all_candidates():
    segmenter = FakeSegmenter()
    pipeline = GroundingPipeline(FakeDetector(), segmenter=segmenter)
    predictions = pipeline.predict(Image.new("RGB", (4, 4)), "object", segment_all=True)
    assert len(segmenter.calls) == 2
    assert all(item.mask is not None for item in predictions)


def test_pipeline_rejects_mismatched_clip_scores():
    class ShortClip:
        def score_regions(self, regions, expression, batch_size=16):
            return np.array([0.5])

    pipeline = GroundingPipeline(FakeDetector(), ShortClip())
    with pytest.raises(ValueError, match="different number"):
        pipeline.predict(Image.new("RGB", (4, 4)), "object")


def test_pipeline_rejects_non_finite_clip_scores():
    class NanClip:
        def score_regions(self, regions, expression, batch_size=16):
            return np.array([np.nan, 0.5])

    pipeline = GroundingPipeline(FakeDetector(), NanClip())
    with pytest.raises(ValueError, match="non-finite"):
        pipeline.predict(Image.new("RGB", (4, 4)), "object")
