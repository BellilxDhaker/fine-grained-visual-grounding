import numpy as np
from PIL import Image

from fvg.pipeline.grounding_pipeline import GroundingPipeline


def candidate_records():
    return [
        {"box": [0, 0, 2, 2], "detection_score": 0.9, "label": "first"},
        {"box": [2, 2, 4, 4], "detection_score": 0.7, "label": "second"},
    ]


class FakeDetector:
    def __init__(self):
        self.calls = []

    def detect(self, image, expression, box_threshold, text_threshold, max_candidates):
        self.calls.append((image, expression, box_threshold, text_threshold, max_candidates))
        return candidate_records()


class FakeClip:
    def __init__(self, scores=None):
        self.scores = np.array([0.2, 0.8] if scores is None else scores)
        self.calls = []

    def score_regions(self, regions, expression, batch_size=16):
        assert len(regions) == len(self.scores)
        self.calls.append((expression, batch_size))
        return self.scores.copy()


def test_pipeline_retains_candidates_selects_by_clip_score_and_forwards_settings():
    detector, clip = FakeDetector(), FakeClip()
    pipeline = GroundingPipeline(detector, clip)
    predictions = pipeline.predict(
        Image.new("RGB", (4, 4)),
        "the second object",
        box_threshold=0.3,
        text_threshold=0.4,
        max_candidates=7,
        clip_batch_size=3,
    )
    assert len(predictions) == 2
    assert [item.selected for item in predictions] == [False, True]
    assert [item.detection_score for item in predictions] == [0.9, 0.7]
    assert detector.calls[0][2:] == (0.3, 0.4, 7)
    assert clip.calls[0] == ("the second object", 3)


def test_pipeline_falls_back_to_detection_score_without_clip():
    pipeline = GroundingPipeline(FakeDetector())
    predictions = pipeline.predict(Image.new("RGB", (4, 4)), "object")
    assert [item.selected for item in predictions] == [True, False]


def test_pipeline_returns_empty_candidates_without_errors():
    class EmptyDetector:
        def detect(self, *args):
            return []

    assert GroundingPipeline(EmptyDetector()).predict(Image.new("RGB", (4, 4)), "object") == []
