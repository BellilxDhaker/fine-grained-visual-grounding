import pytest

from fvg.config import ModelConfig, SAM2Config
from fvg.models.factory import build_segmenter, resolve_device


def test_factory_resolves_explicit_device_without_torch():
    assert resolve_device("cpu") == "cpu"


def test_factory_skips_disabled_sam2_and_requires_configuration(tmp_path):
    assert build_segmenter(ModelConfig(), tmp_path, "cpu") is None
    enabled = ModelConfig(sam2=SAM2Config(enabled=True))
    with pytest.raises(ValueError, match="config or checkpoint"):
        build_segmenter(enabled, tmp_path, "cpu")
