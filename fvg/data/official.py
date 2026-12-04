"""RefCOCO-Degraded official annotation and split loading."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

from fvg.schemas import SampleRecord

from .split import SplitDefinition

CONDITIONS = (
    "clean",
    "fog_0.25",
    "fog_0.5",
    "fog_0.75",
    "fog_1.0",
    "smoke_0.25",
    "smoke_0.5",
    "smoke_0.75",
    "smoke_1.0",
    "thermal_0.25",
    "thermal_0.5",
    "thermal_0.75",
    "thermal_1.0",
)

OFFICIAL_ANNOTATIONS = Path("datasets/raw/refcoco_d/refcoco_degraded_benchmark/annotations/annotations.json")
OFFICIAL_SPLIT = Path("datasets/raw/refcoco_d/refcoco_degraded_benchmark/annotations/val_split.json")
OFFICIAL_IMAGES = Path("datasets/raw/refcoco_d/refcoco_degraded_benchmark/images")
DEFAULT_GROUPED_SPLIT = Path("datasets/processed/refcoco_d/official_grouped_split.json")


def load_annotations(path: str | Path) -> list[dict]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    annotations = payload.get("annotations")
    if not isinstance(annotations, list) or not annotations:
        raise ValueError(f"Annotation file contains no records: {path}")
    return annotations


def load_official_split(path: str | Path) -> dict:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("split") != "val":
        raise ValueError(f"Unsupported RefCOCO-D split: {payload.get('split')!r}")
    ids = payload.get("sample_ids", [])
    if not ids or len(ids) != payload.get("num_samples"):
        raise ValueError("Official split sample ids are missing or inconsistent.")
    return payload


def _xyxy(annotation: dict) -> list[float]:
    if "bbox_xyxy" in annotation:
        return [float(value) for value in annotation["bbox_xyxy"]]
    x, y, width, height = (float(value) for value in annotation["bbox"])
    return [x, y, x + width, y + height]


def official_records(
    annotations: list[dict],
    project_root: str | Path,
    condition: str = "clean",
    limit: int | None = None,
) -> list[SampleRecord]:
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown condition: {condition}")
    root = Path(project_root).resolve()
    images_dir = root / OFFICIAL_IMAGES / condition
    records = []
    for annotation in annotations[:limit]:
        sample_id = int(annotation["id"])
        image_path = images_dir / annotation["filename"]
        try:
            stored_path = image_path.relative_to(root).as_posix()
        except ValueError:
            stored_path = str(image_path)
        records.append(
            SampleRecord(
                sample_id=f"refcoco_{condition}_{sample_id:06d}",
                image_path=stored_path,
                expression=str(annotation["expression"]),
                target_box=_xyxy(annotation),
                image_width=int(annotation["image_width"]),
                image_height=int(annotation["image_height"]),
                ref_id=annotation.get("ref_id"),
                original_coco_id=annotation.get("original_coco_id"),
                condition=condition,
                distractor_expressions=list(annotation.get("all_expressions", [])),
            )
        )
    return records


def build_grouped_split(
    records: list[SampleRecord],
    dev_fraction: float = 0.2,
    seed: int = 42,
    name: str = "official_grouped_dev_test",
) -> SplitDefinition:
    if not 0 < dev_fraction < 1:
        raise ValueError("dev_fraction must be between 0 and 1.")
    groups: dict[int | str, list[SampleRecord]] = defaultdict(list)
    for record in records:
        if record.original_coco_id is None:
            raise ValueError(f"Record has no original_coco_id: {record.sample_id}")
        groups[record.original_coco_id].append(record)
    image_ids = list(groups)
    random.Random(seed).shuffle(image_ids)
    dev_count = max(1, min(len(image_ids) - 1, round(len(image_ids) * dev_fraction)))
    dev_images = image_ids[:dev_count]
    test_images = image_ids[dev_count:]
    dev_ids = [record.sample_id for image_id in dev_images for record in groups[image_id]]
    test_ids = [record.sample_id for image_id in test_images for record in groups[image_id]]
    return SplitDefinition(
        name=name,
        seed=seed,
        dev_fraction=dev_fraction,
        dev_sample_ids=dev_ids,
        test_sample_ids=test_ids,
        dev_image_ids=dev_images,
        test_image_ids=test_images,
        provenance={
            "grouping_key": "original_coco_id",
            "dev_images": len(dev_images),
            "test_images": len(test_images),
            "dev_samples": len(dev_ids),
            "test_samples": len(test_ids),
        },
    )


def official_split_issues(annotations: list[dict], split: dict) -> list[str]:
    annotation_ids = {int(annotation["id"]) for annotation in annotations}
    split_ids = {int(sample_id) for sample_id in split.get("sample_ids", [])}
    issues = []
    if missing := sorted(split_ids - annotation_ids):
        issues.append(f"Split references missing annotation ids: {missing[:5]}")
    if extra := sorted(annotation_ids - split_ids):
        issues.append(f"Annotations absent from the official split: {extra[:5]}")
    if len(annotation_ids) != len(split_ids):
        issues.append(f"Annotation count {len(annotation_ids)} differs from split count {len(split_ids)}.")
    return issues
