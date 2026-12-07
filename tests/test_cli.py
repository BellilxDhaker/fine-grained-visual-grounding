import json
from argparse import Namespace
from pathlib import Path

from PIL import Image

from fvg.cli.main import _apply_infer_overrides, main
from fvg.config import load_config


def make_project(tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'test'\n", encoding="utf-8")
    (tmp_path / "configs" / "model.yaml").write_text("clip: {}\n", encoding="utf-8")
    (tmp_path / "configs" / "inference.yaml").write_text("{}\n", encoding="utf-8")
    (tmp_path / "configs" / "evaluation.yaml").write_text("metrics: {}\n", encoding="utf-8")
    image = tmp_path / "image.jpg"
    Image.new("RGB", (4, 4)).save(image)
    manifest = {
        "records": [
            {
                "sample_id": "sample",
                "image_path": "image.jpg",
                "expression": "object",
                "target_box": [0, 0, 2, 2],
                "image_width": 4,
                "image_height": 4,
            }
        ]
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def test_cli_validate_data_returns_json_and_success(tmp_path, capsys):
    manifest = make_project(tmp_path)
    assert main(["--root", str(tmp_path), "validate-data", "--manifest", str(manifest)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["sample_count"] == 1
    assert payload["valid_sample_count"] == 1
    assert payload["issue_count"] == 0


def make_official_project(tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'test'\n", encoding="utf-8")
    (tmp_path / "configs" / "model.yaml").write_text("clip: {}\n", encoding="utf-8")
    (tmp_path / "configs" / "inference.yaml").write_text("{}\n", encoding="utf-8")
    (tmp_path / "configs" / "evaluation.yaml").write_text("metrics: {}\n", encoding="utf-8")
    annotations_dir = tmp_path / "datasets/raw/refcoco_d/refcoco_degraded_benchmark/annotations"
    images_dir = tmp_path / "datasets/raw/refcoco_d/refcoco_degraded_benchmark/images/clean"
    annotations_dir.mkdir(parents=True)
    images_dir.mkdir(parents=True)
    Image.new("RGB", (4, 4)).save(images_dir / "000000.jpg")
    (annotations_dir / "annotations.json").write_text(
        json.dumps(
            {
                "annotations": [
                    {
                        "id": 0,
                        "ref_id": 1,
                        "original_coco_id": 1,
                        "filename": "000000.jpg",
                        "expression": "object",
                        "all_expressions": ["object"],
                        "bbox_xyxy": [1, 1, 3, 3],
                        "image_width": 4,
                        "image_height": 4,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (annotations_dir / "val_split.json").write_text(
        json.dumps({"split": "val", "sample_ids": [0], "num_samples": 1}),
        encoding="utf-8",
    )
    (tmp_path / "coco.json").write_text(
        json.dumps(
            {
                "annotations": [
                    {
                        "image_id": 1,
                        "bbox": [1, 1, 2, 2],
                        "segmentation": [[1, 1, 3, 1, 3, 3, 1, 3]],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )


def test_cli_prepare_masks_and_validate_target_masks(tmp_path, capsys):
    make_official_project(tmp_path)
    assert (
        main(
            [
                "--root",
                str(tmp_path),
                "prepare-masks",
                "--official",
                "--coco-annotations",
                "coco.json",
                "--strict",
            ]
        )
        == 0
    )
    capsys.readouterr()
    manifest = tmp_path / "datasets/processed/refcoco_d/target_masks.json"
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    assert payload["refcoco_clean_000000"] == "datasets/processed/refcoco_d/masks/refcoco_clean_000000.png"
    assert (
        main(
            [
                "--root",
                str(tmp_path),
                "validate-data",
                "--official",
                "--target-mask-manifest",
                str(manifest),
            ]
        )
        == 0
    )


def test_cli_sam2_overrides_enable_segmentation(tmp_path):
    make_project(tmp_path)
    config = load_config(tmp_path)
    updated = _apply_infer_overrides(
        config,
        Namespace(
            sam2_config="configs/sam2.1/sam2.1_hiera_t.yaml",
            sam2_checkpoint=Path("checkpoints/sam2.1_hiera_tiny.pt"),
            segment_all=True,
        ),
    )
    assert updated.model.sam2.enabled is True
    assert updated.model.sam2.config == "configs/sam2.1/sam2.1_hiera_t.yaml"
    assert Path(updated.model.sam2.checkpoint or "").as_posix() == "checkpoints/sam2.1_hiera_tiny.pt"
    assert updated.model.sam2.segment_all is True
