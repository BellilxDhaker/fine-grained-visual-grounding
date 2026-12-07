import contextlib
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from fvg.models.clip_encoder import CLIPEncoder
from fvg.models.grounding_dino import GroundingDINODetector
from fvg.models.sam2_segmenter import SAM2Segmenter


class FakeTensor:
    def __init__(self, array):
        self.array = np.asarray(array)
        self.cpu_calls = 0

    def to(self, device):
        return self

    def detach(self):
        return self

    def cpu(self):
        self.cpu_calls += 1
        return self

    def numpy(self):
        return self.array

    def tolist(self):
        return self.array.tolist()

    def __getitem__(self, index):
        return FakeTensor(self.array[index])


class FakeTorch:
    class device:
        def __init__(self, value):
            self.value = value

    class nn:
        class functional:
            @staticmethod
            def normalize(tensor, dim):
                return tensor

    @staticmethod
    def inference_mode():
        return contextlib.nullcontext()


class FakeCLIPProcessor:
    def __init__(self):
        self.calls = []

    def __call__(self, images=None, text=None, **kwargs):
        self.calls.append((images, text))
        if text is not None:
            return {"input_ids": FakeTensor(np.zeros((len(text), 2), dtype=np.int64))}
        count = len(images) if isinstance(images, list) else 1
        return {"pixel_values": FakeTensor(np.zeros((count, 3, 4, 4), dtype=np.float32))}


class FakeCLIPModel:
    def __init__(self):
        self.image_calls = 0
        self.text_calls = 0

    def get_image_features(self, **inputs):
        self.image_calls += 1
        count = next(iter(inputs.values())).array.shape[0]
        features = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        return FakeTensor(features[:count])

    def get_text_features(self, **inputs):
        self.text_calls += 1
        count = next(iter(inputs.values())).array.shape[0]
        return FakeTensor(np.tile(np.array([1.0, 0.0], dtype=np.float32), (count, 1)))


def make_clip_encoder():
    encoder = object.__new__(CLIPEncoder)
    encoder.torch = FakeTorch
    encoder.device = "cpu"
    encoder.processor = FakeCLIPProcessor()
    encoder.model = FakeCLIPModel()
    encoder.model_id = "fake-clip"
    return encoder


def test_clip_encoder_scores_regions_without_model_downloads():
    encoder = make_clip_encoder()
    scores = encoder.score_regions([Image.new("RGB", (4, 4)), Image.new("RGB", (4, 4))], "a red car")
    assert scores.tolist() == pytest.approx([1.0, 0.0])
    assert encoder.model.image_calls == 1
    assert encoder.encode_image(Image.new("RGB", (4, 4))).tolist() == pytest.approx([1.0, 0.0])


def test_clip_encoder_supports_transformers_output_objects():
    encoder = make_clip_encoder()
    encoder.model.get_text_features = lambda **inputs: SimpleNamespace(
        pooler_output=FakeTensor(np.array([[0.0, 2.0]], dtype=np.float32))
    )
    np.testing.assert_allclose(encoder.encode_text(["object"]), [[0.0, 2.0]])


def test_clip_encoder_honors_batch_size_and_validates_inputs():
    encoder = make_clip_encoder()
    regions = [Image.new("RGB", (4, 4)) for _ in range(2)]
    scores = encoder.score_regions(regions, "object", batch_size=1)
    assert len(scores) == 2
    assert encoder.model.image_calls == 2
    with pytest.raises(ValueError, match="batch_size"):
        encoder.score_regions(regions, "object", batch_size=0)
    with pytest.raises(ValueError, match="non-empty"):
        encoder.score_regions(regions, "")


class FakeGroundingProcessor:
    def __init__(self):
        self.input_ids = None
        self.received_input_ids = None
        self.received_text = None

    def __call__(self, images=None, text=None, **kwargs):
        self.received_text = text
        self.input_ids = FakeTensor(np.array([[1, 2]], dtype=np.int64))
        return {
            "input_ids": self.input_ids,
            "pixel_values": FakeTensor(np.zeros((1, 3, 4, 4), dtype=np.float32)),
        }

    def post_process_grounded_object_detection(self, outputs, input_ids, **kwargs):
        self.received_input_ids = input_ids
        return [
            {
                "boxes": FakeTensor([[0, 0, 1, 1], [2, 2, 3, 3]]),
                "scores": FakeTensor([0.4, 0.9]),
                "labels": ["first", "second"],
            }
        ]


class FakeGroundingModel:
    def __call__(self, **inputs):
        return SimpleNamespace(logits=np.zeros((1, 1, 4)))


def make_detector():
    detector = object.__new__(GroundingDINODetector)
    detector.torch = FakeTorch
    detector.device = "cpu"
    detector.processor = FakeGroundingProcessor()
    detector.model = FakeGroundingModel()
    detector.model_id = "fake-grounding-dino"
    return detector


def test_grounding_dino_sorts_candidates_and_moves_input_ids_to_cpu():
    detector = make_detector()
    candidates = detector.detect(Image.new("RGB", (4, 4)), "the object", max_candidates=1)
    assert len(candidates) == 1
    assert candidates[0]["detection_score"] == pytest.approx(0.9)
    assert candidates[0]["label"] == "second"
    assert detector.processor.received_input_ids.cpu_calls >= 1
    assert detector.processor.received_text == "the object."


def test_grounding_dino_validates_configuration():
    detector = make_detector()
    with pytest.raises(ValueError, match="non-empty"):
        detector.detect(Image.new("RGB", (4, 4)), "")
    with pytest.raises(ValueError, match="thresholds"):
        detector.detect(Image.new("RGB", (4, 4)), "object", box_threshold=1.5)
    with pytest.raises(ValueError, match="max_candidates"):
        detector.detect(Image.new("RGB", (4, 4)), "object", max_candidates=-1)


class FakeSAM2Predictor:
    def __init__(self):
        self.image = None
        self.box = None
        self.multimask_output = None
        self.image_calls = 0

    def set_image(self, image):
        self.image = image
        self.image_calls += 1

    def predict(self, box, multimask_output):
        self.box = box
        self.multimask_output = multimask_output
        masks = np.zeros((2, 4, 4), dtype=bool)
        masks[1, 0:2, 0:2] = True
        return masks, np.array([0.1, 0.9]), {}


def make_segmenter():
    segmenter = object.__new__(SAM2Segmenter)
    segmenter.predictor = FakeSAM2Predictor()
    return segmenter


def test_sam2_segmenter_clamps_box_and_returns_mask_arrays():
    segmenter = make_segmenter()
    masks, scores = segmenter.predict(Image.new("RGB", (4, 4)), [-10, -10, 100, 100])
    assert masks.shape == (2, 4, 4)
    assert scores.tolist() == pytest.approx([0.1, 0.9])
    assert segmenter.predictor.box.tolist() == pytest.approx([0.0, 0.0, 4.0, 4.0])


def test_sam2_segmenter_sets_image_once_for_multiple_box_prompts():
    segmenter = make_segmenter()
    results = segmenter.predict_boxes(
        Image.new("RGB", (4, 4)), [[0, 0, 2, 2], [2, 2, 4, 4]], multimask_output=False
    )
    assert len(results) == 2
    assert segmenter.predictor.image_calls == 1
    assert segmenter.predictor.multimask_output is False


def test_sam2_segmenter_validates_box_and_configuration():
    segmenter = make_segmenter()
    with pytest.raises(ValueError, match="finite"):
        segmenter.predict(Image.new("RGB", (4, 4)), [0, 0, np.nan, 4])
    with pytest.raises(ValueError):
        SAM2Segmenter("", "checkpoint.pt")
    with pytest.raises(ValueError):
        SAM2Segmenter("config.py", "")
