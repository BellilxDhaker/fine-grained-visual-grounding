"""Resumable batch inference with one durable output file per sample."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from fvg.data.dataset import RefCOCODDataset
from fvg.schemas import SampleRecord

from .grounding_pipeline import GroundingPipeline


@dataclass(frozen=True)
class BatchSettings:
    box_threshold: float = 0.25
    text_threshold: float = 0.25
    max_candidates: int | None = 100
    clip_batch_size: int = 16
    segment_all: bool = False
    mask_threshold: float | None = None
    save_masks: bool = True


@dataclass
class BatchSummary:
    run_id: str
    sample_count: int
    completed_count: int
    resumed_count: int
    error_count: int
    elapsed_seconds: float
    output_dir: str
    errors: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def _predict_one(
    dataset: RefCOCODDataset,
    pipeline: GroundingPipeline,
    record: SampleRecord,
    settings: BatchSettings,
    mask_dir: Path | None,
) -> dict:
    image = dataset.load_image(record)
    predictions = pipeline.predict(
        image,
        record.expression,
        box_threshold=settings.box_threshold,
        text_threshold=settings.text_threshold,
        max_candidates=settings.max_candidates,
        segment_all=settings.segment_all,
        clip_batch_size=settings.clip_batch_size,
        mask_threshold=settings.mask_threshold,
    )
    rows = []
    for prediction in predictions:
        row = prediction.to_record()
        if prediction.mask is not None and mask_dir is not None:
            mask_path = mask_dir / f"{record.sample_id}.npy"
            mask_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(mask_path, prediction.mask.astype(bool))
            row["mask_path"] = str(mask_path)
        rows.append(row)
    return {
        "sample_id": record.sample_id,
        "expression": record.expression,
        "target_box": list(record.target_box),
        "target_mask_path": record.target_mask_path,
        "condition": record.condition,
        "original_coco_id": record.original_coco_id,
        "image_path": record.image_path,
        "predictions": rows,
        "error": None,
    }


def run_batch(
    dataset: RefCOCODDataset,
    pipeline: GroundingPipeline,
    output_dir: str | Path,
    run_id: str,
    settings: BatchSettings | None = None,
    resume: bool = True,
    fail_fast: bool = False,
) -> BatchSummary:
    settings = settings or BatchSettings()
    output = Path(output_dir)
    prediction_dir = output / "predictions"
    mask_dir = output / "masks" if settings.save_masks else None
    started = time.time()
    completed = resumed = 0
    errors = []
    records = list(dataset)
    for record in records:
        path = prediction_dir / f"{record.sample_id}.json"
        if resume and path.is_file():
            resumed += 1
            continue
        try:
            payload = _predict_one(dataset, pipeline, record, settings, mask_dir)
        except Exception as exc:
            error = {"sample_id": record.sample_id, "error_type": type(exc).__name__, "message": str(exc)}
            errors.append(error)
            if fail_fast:
                raise
            payload = {
                "sample_id": record.sample_id,
                "expression": record.expression,
                "target_box": list(record.target_box),
                "target_mask_path": record.target_mask_path,
                "condition": record.condition,
                "original_coco_id": record.original_coco_id,
                "image_path": record.image_path,
                "predictions": [],
                "error": error,
            }
        _write_json(path, payload)
        completed += 1
    return BatchSummary(
        run_id=run_id,
        sample_count=len(records),
        completed_count=completed,
        resumed_count=resumed,
        error_count=len(errors),
        elapsed_seconds=time.time() - started,
        output_dir=str(output),
        errors=errors,
    )


def load_batch_predictions(output_dir: str | Path) -> list[dict]:
    prediction_dir = Path(output_dir) / "predictions"
    if not prediction_dir.is_dir():
        raise FileNotFoundError(f"Prediction directory does not exist: {prediction_dir}")
    rows = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(prediction_dir.glob("*.json"))]
    if not rows:
        raise ValueError(f"No prediction records found in {prediction_dir}")
    return rows
