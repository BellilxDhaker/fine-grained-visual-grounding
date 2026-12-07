from pathlib import Path

import pytest

from fvg.config import ConfigError, load_config


def make_project(root: Path) -> None:
    (root / "configs").mkdir()
    (root / "pyproject.toml").write_text("[project]\nname = 'test'\n", encoding="utf-8")
    model_yaml = (
        "clip:\n  model_id: local-clip\nsam2:\n  enabled: true\n  config: tiny.yaml\n  checkpoint: model.pt\n"
    )
    (root / "configs" / "model.yaml").write_text(model_yaml, encoding="utf-8")
    (root / "configs" / "inference.yaml").write_text(
        "seed: 7\ndevice: cpu\ngrounding:\n  box_threshold: 0.4\n", encoding="utf-8"
    )
    (root / "configs" / "evaluation.yaml").write_text(
        "metrics:\n  box_iou_thresholds: [0.5]\n  mask_iou_thresholds: [0.5, 0.75]\n",
        encoding="utf-8",
    )


def test_load_config_builds_typed_project_config(tmp_path):
    make_project(tmp_path)
    config = load_config(tmp_path)
    assert config.root == tmp_path
    assert config.model.clip.model_id == "local-clip"
    assert config.model.sam2.enabled is True
    assert config.inference.seed == 7
    assert config.evaluation.box_iou_thresholds == (0.5,)
    assert config.evaluation.mask_iou_thresholds == (0.5, 0.75)


def test_load_config_rejects_unknown_keys_and_missing_files(tmp_path):
    make_project(tmp_path)
    (tmp_path / "configs" / "inference.yaml").write_text("bogus: true\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="Unknown keys"):
        load_config(tmp_path)
    (tmp_path / "configs" / "inference.yaml").unlink()
    with pytest.raises(ConfigError, match="does not exist"):
        load_config(tmp_path)
