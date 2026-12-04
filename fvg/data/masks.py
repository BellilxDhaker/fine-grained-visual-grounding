"""Ground-truth mask derivation from COCO instance annotations."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from fvg.schemas import SampleRecord

CocoIndex = dict[int, list[dict]]


def _xywh_to_xyxy(box: list[float]) -> list[float]:
    x, y, width, height = box
    return [x, y, x + width, y + height]


def _box_iou(left: list[float], right: list[float]) -> float:
    x1, y1 = max(left[0], right[0]), max(left[1], right[1])
    x2, y2 = min(left[2], right[2]), min(left[3], right[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    left_area = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    right_area = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    union = left_area + right_area - intersection
    return intersection / union if union else 0.0


def load_coco_instances(path: str | Path) -> list[dict]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    annotations = payload.get("annotations")
    if not isinstance(annotations, list) or not annotations:
        raise ValueError(f"COCO annotation file contains no instances: {path}")
    return annotations


def index_coco_annotations(annotations: Sequence[dict]) -> CocoIndex:
    index: CocoIndex = {}
    for annotation in annotations:
        index.setdefault(int(annotation["image_id"]), []).append(annotation)
    return index


def _candidates_for_image(annotations: Sequence[dict] | CocoIndex, image_id: int) -> Sequence[dict]:
    if isinstance(annotations, Mapping):
        return annotations.get(image_id, [])
    return [item for item in annotations if int(item.get("image_id", -1)) == image_id]


def match_coco_annotation(
    annotations: Sequence[dict] | CocoIndex,
    original_coco_id: int | str,
    target_box: list[float],
    threshold: float = 0.9,
) -> dict:
    image_id = int(original_coco_id)
    best = None
    best_iou = 0.0
    for annotation in _candidates_for_image(annotations, image_id):
        candidate = _xywh_to_xyxy([float(value) for value in annotation["bbox"]])
        overlap = _box_iou(candidate, target_box)
        if overlap > best_iou:
            best, best_iou = annotation, overlap
    if best is None or best_iou < threshold:
        raise ValueError(f"No COCO mask matched image {image_id} at IoU >= {threshold}: {best_iou:.3f}")
    return best


def mask_from_coco_annotation(annotation: dict, height: int, width: int) -> np.ndarray:
    segmentation = annotation.get("segmentation")
    if isinstance(segmentation, list):
        image = Image.new("L", (width, height), 0)
        draw = ImageDraw.Draw(image)
        for polygon in segmentation:
            points = list(zip(polygon[0::2], polygon[1::2], strict=True))
            if len(points) >= 3:
                draw.polygon(points, fill=1)
        return np.asarray(image, dtype=bool)
    if isinstance(segmentation, dict):
        try:
            from pycocotools import mask as mask_utils
        except ImportError as exc:
            raise ImportError("Decoding COCO RLE masks requires pycocotools.") from exc
        decoded = mask_utils.decode(segmentation)
        return np.asarray(decoded, dtype=bool)
    raise ValueError("COCO annotation has no usable segmentation field.")


@dataclass
class MaskPreparationResult:
    records: list[SampleRecord] = field(default_factory=list)
    manifest: dict[str, str] = field(default_factory=dict)
    failures: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mask_count": len(self.manifest),
            "failure_count": len(self.failures),
            "failures": self.failures,
            "records": [record.to_dict() for record in self.records],
        }


def _resolve_artifact(path: str | Path, root: Path | None = None) -> Path:
    candidate = Path(path).expanduser()
    if candidate.is_absolute() or root is None:
        return candidate
    return root / candidate


def _stored_path(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return str(path)


def save_mask_manifest(manifest: dict[str, str], path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return destination


def load_mask_manifest(path: str | Path) -> dict[str, str]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not all(
        isinstance(key, str) and isinstance(value, str) for key, value in payload.items()
    ):
        raise ValueError(f"Invalid mask manifest: {path}")
    return payload


def validate_mask_manifest(manifest: dict[str, str], root: str | Path | None = None) -> list[str]:
    project_root = Path(root).resolve() if root is not None else None
    issues = []
    for sample_id, value in manifest.items():
        path = _resolve_artifact(value, project_root)
        if not path.is_file():
            issues.append(f"Missing target mask for {sample_id}: {path}")
    return issues


def validate_target_masks(
    records: Sequence[SampleRecord],
    manifest: dict[str, str],
    root: str | Path | None = None,
) -> list[str]:
    issues = validate_mask_manifest(manifest, root)
    project_root = Path(root).resolve() if root is not None else None
    for record in records:
        value = manifest.get(record.sample_id)
        if value is None:
            continue
        path = _resolve_artifact(value, project_root)
        if not path.is_file():
            continue
        with Image.open(path) as image:
            mask = np.asarray(image.convert("L")) > 0
        expected = (record.image_height, record.image_width)
        if mask.shape != expected:
            issues.append(f"Mask shape {mask.shape} for {record.sample_id} differs from {expected}.")
        elif not mask.any():
            issues.append(f"Empty target mask for {record.sample_id}.")
    return issues


def apply_mask_manifest(
    records: Sequence[SampleRecord],
    manifest: dict[str, str],
    root: str | Path | None = None,
    strict: bool = True,
) -> list[SampleRecord]:
    project_root = Path(root).resolve() if root is not None else None
    updated = []
    for record in records:
        value = manifest.get(record.sample_id)
        if value is None:
            updated.append(record)
            continue
        path = _resolve_artifact(value, project_root)
        if not path.is_file() and strict:
            raise FileNotFoundError(f"Target mask for {record.sample_id} does not exist: {path}")
        updated.append(replace(record, target_mask_path=value))
    return updated


def prepare_target_masks(
    records: Sequence[SampleRecord],
    coco_annotations: Sequence[dict] | CocoIndex,
    output_dir: str | Path,
    project_root: str | Path,
    threshold: float = 0.9,
    overwrite: bool = True,
    strict: bool = False,
) -> MaskPreparationResult:
    root = Path(project_root).resolve()
    destination = Path(output_dir)
    if not destination.is_absolute():
        destination = root / destination
    destination.mkdir(parents=True, exist_ok=True)
    index = (
        coco_annotations
        if isinstance(coco_annotations, Mapping)
        else index_coco_annotations(coco_annotations)
    )
    result = MaskPreparationResult()
    for record in records:
        mask_path = destination / f"{record.sample_id}.png"
        if mask_path.is_file() and not overwrite:
            stored = _stored_path(mask_path, root)
            result.records.append(replace(record, target_mask_path=stored))
            result.manifest[record.sample_id] = stored
            continue
        try:
            if record.original_coco_id is None:
                raise ValueError(f"Record has no original_coco_id: {record.sample_id}")
            annotation = match_coco_annotation(
                index, record.original_coco_id, list(record.target_box), threshold
            )
            mask = mask_from_coco_annotation(annotation, record.image_height, record.image_width)
            Image.fromarray(mask.astype(np.uint8) * 255, mode="L").save(mask_path)
        except Exception as exc:
            failure = {
                "sample_id": record.sample_id,
                "error_type": type(exc).__name__,
                "message": str(exc),
            }
            if strict:
                raise
            result.failures.append(failure)
            continue
        stored = _stored_path(mask_path, root)
        result.records.append(replace(record, target_mask_path=stored))
        result.manifest[record.sample_id] = stored
    return result


def derive_target_masks(
    records: Sequence[SampleRecord],
    coco_annotations: Sequence[dict] | CocoIndex,
    output_dir: str | Path,
    project_root: str | Path,
    threshold: float = 0.9,
) -> list[SampleRecord]:
    result = prepare_target_masks(
        records,
        coco_annotations,
        output_dir,
        project_root,
        threshold=threshold,
        strict=True,
    )
    return result.records
