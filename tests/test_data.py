import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from fvg.data import download as download_module
from fvg.data.dataset import RefCOCODDataset, sha256_file
from fvg.data.manifest import load_sample_manifest, save_sample_manifest, validate_sample_records
from fvg.data.masks import (
    apply_mask_manifest,
    derive_target_masks,
    index_coco_annotations,
    load_mask_manifest,
    mask_from_coco_annotation,
    match_coco_annotation,
    prepare_target_masks,
    save_mask_manifest,
    validate_mask_manifest,
    validate_target_masks,
)
from fvg.data.official import build_grouped_split, official_records
from fvg.schemas import SampleRecord


def record(sample_id="refcoco_clean_000000", coco_id=1):
    return SampleRecord(
        sample_id=sample_id,
        image_path="image.jpg",
        expression="the object",
        target_box=[1.0, 1.0, 3.0, 3.0],
        image_width=4,
        image_height=4,
        original_coco_id=coco_id,
        condition="clean",
    )


def test_manifest_roundtrip_and_validation(tmp_path):
    path = tmp_path / "manifest.json"
    save_sample_manifest([record()], path, metadata={"source": "test"})
    loaded = load_sample_manifest(path)
    assert loaded[0].sample_id == "refcoco_clean_000000"
    assert validate_sample_records(loaded) == []
    duplicate = [record(), record()]
    assert "Duplicate sample_id" in validate_sample_records(duplicate)[0]


def test_dataset_validation_reports_missing_images_and_checksums(tmp_path):
    image = tmp_path / "image.jpg"
    Image.new("RGB", (4, 4)).save(image)
    item = record()
    dataset = RefCOCODDataset([item], tmp_path)
    assert dataset.validate(checksum=True).ok
    assert sha256_file(image) == dataset.validate(checksum=True).image_checksums[item.sample_id]
    (tmp_path / "image.jpg").unlink()
    result = dataset.validate()
    assert not result.ok
    assert "missing image" in result.issues[0]


def test_official_records_and_grouped_split_are_image_disjoint(tmp_path):
    annotations = [
        {
            "id": 0,
            "ref_id": 10,
            "original_coco_id": 100,
            "filename": "000000.jpg",
            "expression": "left one",
            "all_expressions": ["left one", "the left"],
            "bbox_xyxy": [1, 2, 3, 4],
            "image_width": 10,
            "image_height": 10,
        },
        {
            "id": 1,
            "ref_id": 11,
            "original_coco_id": 100,
            "filename": "000000.jpg",
            "expression": "right one",
            "all_expressions": ["right one"],
            "bbox": [2, 3, 4, 5],
            "image_width": 10,
            "image_height": 10,
        },
        {
            "id": 2,
            "ref_id": 12,
            "original_coco_id": 200,
            "filename": "000001.jpg",
            "expression": "other",
            "all_expressions": ["other"],
            "bbox_xyxy": [0, 0, 5, 5],
            "image_width": 10,
            "image_height": 10,
        },
    ]
    records = official_records(annotations, tmp_path, limit=2)
    assert [item.sample_id for item in records] == [
        "refcoco_clean_000000",
        "refcoco_clean_000001",
    ]
    split = build_grouped_split(records, dev_fraction=0.5)
    assert set(split.dev_image_ids).isdisjoint(split.test_image_ids)
    assert set(split.dev_sample_ids).isdisjoint(split.test_sample_ids)
    assert len(split.dev_sample_ids) + len(split.test_sample_ids) == 2


def test_polygon_mask_derivation_matches_target_box(tmp_path):
    annotation = {
        "image_id": 1,
        "bbox": [1, 1, 2, 2],
        "segmentation": [[1, 1, 3, 1, 3, 3, 1, 3]],
    }
    matched = match_coco_annotation([annotation], 1, [1, 1, 3, 3])
    mask = mask_from_coco_annotation(matched, 4, 4)
    assert mask.shape == (4, 4)
    assert mask[2, 2]
    assert not mask[0, 0]
    updated = derive_target_masks(
        [record()],
        [annotation],
        tmp_path / "masks",
        tmp_path,
    )
    assert updated[0].target_mask_path == "masks/refcoco_clean_000000.png"
    assert (tmp_path / "masks" / "refcoco_clean_000000.png").is_file()
    assert json.loads(json.dumps(updated[0].to_dict()))["condition"] == "clean"
    stored = tmp_path / updated[0].target_mask_path
    np.testing.assert_array_equal(mask, np.asarray(Image.open(stored)) > 0)


def test_official_split_issues_detects_mismatches():
    from fvg.data.official import official_split_issues

    assert official_split_issues([{"id": 0}, {"id": 1}], {"sample_ids": [0, 1]}) == []
    issues = official_split_issues([{"id": 0}], {"sample_ids": [1]})
    assert len(issues) == 2


def test_indexed_mask_matching_and_manifest_roundtrip(tmp_path):
    annotation = {
        "image_id": 1,
        "bbox": [1, 1, 2, 2],
        "segmentation": [[1, 1, 3, 1, 3, 3, 1, 3]],
    }
    index = index_coco_annotations([{"image_id": 2, "bbox": [0, 0, 1, 1]}, annotation])
    matched = match_coco_annotation(index, 1, [1, 1, 3, 3])
    assert matched is annotation
    result = prepare_target_masks([record()], index, tmp_path / "masks", tmp_path)
    manifest_path = tmp_path / "manifest.json"
    save_mask_manifest(result.manifest, manifest_path)
    manifest = load_mask_manifest(manifest_path)
    assert manifest == {"refcoco_clean_000000": "masks/refcoco_clean_000000.png"}
    assert validate_mask_manifest(manifest, tmp_path) == []
    assert validate_target_masks(result.records, manifest, tmp_path) == []
    assert (
        apply_mask_manifest([record()], manifest, tmp_path)[0].target_mask_path
        == manifest["refcoco_clean_000000"]
    )


def test_prepare_target_masks_collects_failures(tmp_path):
    result = prepare_target_masks([record(coco_id=99)], [], tmp_path / "masks", tmp_path)
    assert result.records == []
    assert result.manifest == {}
    assert result.failures[0]["sample_id"] == "refcoco_clean_000000"


def test_clean_image_download_nested_paths_resume_and_retry(tmp_path, monkeypatch):
    class FakeApi:
        def __init__(self):
            self.calls = []
            self.failures = 1

        def dataset_list_files(self, dataset):
            assert dataset == "armelyara/refcoco-d"
            names = ["refcoco_degraded_benchmark/images/clean/000000.jpg"]
            return SimpleNamespace(files=[SimpleNamespace(name=name) for name in names])

        def dataset_download_file(self, dataset, name, path, force, unzip):
            self.calls.append((name, path, force, unzip))
            if self.failures:
                self.failures -= 1
                raise OSError("transient")
            target = Path(path) / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"image")
            return True

    api = FakeApi()
    monkeypatch.setattr(download_module, "_kaggle_api", lambda: api)
    monkeypatch.setattr(download_module.time, "sleep", lambda _: None)
    paths = download_module.download_clean_images(tmp_path, limit=1)
    expected = tmp_path / "datasets/raw/refcoco_d/refcoco_degraded_benchmark/images/clean/000000.jpg"
    assert paths == [expected]
    assert expected.is_file()
    assert len(api.calls) == 2
    assert api.calls[0][3] is True
    resumed = download_module.download_clean_images(tmp_path, limit=1)
    assert resumed == [expected]
    assert len(api.calls) == 2
