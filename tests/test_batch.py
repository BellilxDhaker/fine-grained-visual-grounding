import json

import numpy as np
from PIL import Image

from fvg.pipeline.batch import BatchSettings, load_batch_predictions, run_batch
from fvg.pipeline.prediction import CandidatePrediction
from fvg.schemas import SampleRecord


class FakeDataset:
    def __init__(self, records):
        self.records = records

    def __iter__(self):
        return iter(self.records)

    def load_image(self, record):
        return Image.new("RGB", (record.image_width, record.image_height))

    def __len__(self):
        return len(self.records)


class FakePipeline:
    def __init__(self):
        self.calls = 0

    def predict(self, image, expression, **kwargs):
        self.calls += 1
        return [
            CandidatePrediction(
                box=[0, 0, 2, 2],
                detection_score=0.9,
                clip_score=0.8,
                mask=np.ones((4, 4), dtype=bool),
                mask_score=0.7,
                selected=True,
            )
        ]


def test_run_batch_writes_resumable_per_sample_records(tmp_path):
    item = SampleRecord(
        sample_id="sample",
        image_path="image.jpg",
        expression="object",
        target_box=[0, 0, 2, 2],
        image_width=4,
        image_height=4,
    )
    pipeline = FakePipeline()
    summary = run_batch(FakeDataset([item]), pipeline, tmp_path, "run", settings=BatchSettings())
    assert summary.completed_count == 1
    payload = json.loads((tmp_path / "predictions" / "sample.json").read_text(encoding="utf-8"))
    assert payload["predictions"][0]["selected"] is True
    assert payload["predictions"][0]["mask_path"].endswith("sample.npy")
    assert (tmp_path / "masks" / "sample.npy").is_file()
    resumed = run_batch(FakeDataset([item]), pipeline, tmp_path, "run", settings=BatchSettings())
    assert resumed.resumed_count == 1
    assert resumed.completed_count == 0
    assert pipeline.calls == 1
    assert load_batch_predictions(tmp_path)[0]["sample_id"] == "sample"


def test_run_batch_records_per_sample_errors(tmp_path):
    class BrokenPipeline(FakePipeline):
        def predict(self, image, expression, **kwargs):
            raise RuntimeError("boom")

    item = SampleRecord(
        sample_id="broken",
        image_path="image.jpg",
        expression="object",
        target_box=[0, 0, 2, 2],
        image_width=4,
        image_height=4,
    )
    summary = run_batch(FakeDataset([item]), BrokenPipeline(), tmp_path, "run")
    assert summary.error_count == 1
    payload = json.loads((tmp_path / "predictions" / "broken.json").read_text(encoding="utf-8"))
    assert payload["error"]["message"] == "boom"
