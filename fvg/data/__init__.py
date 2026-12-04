"""Dataset records, official splits, validation, and provenance."""

from .dataset import RefCOCODDataset, load_image
from .manifest import load_sample_manifest, save_sample_manifest, validate_sample_records
from .masks import (
    MaskPreparationResult,
    apply_mask_manifest,
    derive_target_masks,
    index_coco_annotations,
    load_coco_instances,
    load_mask_manifest,
    mask_from_coco_annotation,
    match_coco_annotation,
    prepare_target_masks,
    save_mask_manifest,
    validate_mask_manifest,
    validate_target_masks,
)
from .official import (
    CONDITIONS,
    build_grouped_split,
    load_annotations,
    load_official_split,
    official_records,
)
from .split import SplitDefinition

__all__ = [
    "CONDITIONS",
    "MaskPreparationResult",
    "RefCOCODDataset",
    "SplitDefinition",
    "apply_mask_manifest",
    "build_grouped_split",
    "derive_target_masks",
    "index_coco_annotations",
    "load_annotations",
    "load_coco_instances",
    "load_image",
    "load_mask_manifest",
    "load_official_split",
    "load_sample_manifest",
    "mask_from_coco_annotation",
    "match_coco_annotation",
    "official_records",
    "prepare_target_masks",
    "save_mask_manifest",
    "save_sample_manifest",
    "validate_mask_manifest",
    "validate_sample_records",
    "validate_target_masks",
]
