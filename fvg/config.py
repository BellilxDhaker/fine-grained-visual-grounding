"""Typed project configuration loaded from YAML files."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised when a project configuration file is invalid."""


def _check_keys(path: Path, value: dict[str, Any], allowed: set[str]) -> None:
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ConfigError(f"Unknown keys in {path}: {', '.join(unknown)}")


def _data(cls, value: dict[str, Any]):
    known = {item.name for item in fields(cls)}
    unknown = sorted(set(value) - known)
    if unknown:
        raise ConfigError(f"Unknown keys for {cls.__name__}: {', '.join(unknown)}")
    try:
        return cls(**value)
    except TypeError as exc:
        raise ConfigError(f"Invalid {cls.__name__} configuration: {exc}") from exc


@dataclass(frozen=True)
class GroundingConfig:
    box_threshold: float = 0.25
    text_threshold: float = 0.25
    max_candidates: int | None = 100


@dataclass(frozen=True)
class ClipInferenceConfig:
    batch_size: int = 16


@dataclass(frozen=True)
class GroundingDINOConfig:
    model_id: str = "IDEA-Research/grounding-dino-tiny"


@dataclass(frozen=True)
class ClipModelConfig:
    model_id: str = "openai/clip-vit-base-patch32"


@dataclass(frozen=True)
class SAM2Config:
    enabled: bool = False
    config: str | None = None
    checkpoint: str | None = None
    multimask_output: bool = True
    segment_all: bool = False
    mask_threshold: float = 0.0


@dataclass(frozen=True)
class ModelConfig:
    clip: ClipModelConfig = field(default_factory=ClipModelConfig)
    grounding_dino: GroundingDINOConfig = field(default_factory=GroundingDINOConfig)
    sam2: SAM2Config = field(default_factory=SAM2Config)


@dataclass(frozen=True)
class InferenceConfig:
    seed: int = 42
    device: str = "auto"
    grounding: GroundingConfig = field(default_factory=GroundingConfig)
    clip: ClipInferenceConfig = field(default_factory=ClipInferenceConfig)


@dataclass(frozen=True)
class EvaluationConfig:
    box_iou_thresholds: tuple[float, ...] = (0.5, 0.75)
    mask_iou_thresholds: tuple[float, ...] = (0.5, 0.75)


@dataclass(frozen=True)
class ProjectConfig:
    model: ModelConfig
    inference: InferenceConfig
    evaluation: EvaluationConfig
    root: Path

    @property
    def configs_dir(self) -> Path:
        return self.root / "configs"

    @property
    def datasets_dir(self) -> Path:
        return self.root / "datasets"

    @property
    def outputs_dir(self) -> Path:
        return self.root / "outputs"

    @property
    def checkpoints_dir(self) -> Path:
        return self.root / "checkpoints"


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"Configuration file does not exist: {path}")
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {path}: {exc}") from exc
    if payload is None:
        return {}
    if not isinstance(payload, dict):
        raise ConfigError(f"Configuration root must be a mapping: {path}")
    return payload


def _find_project_root(start: Path | None = None) -> Path:
    current = (start or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / "configs").is_dir() and (candidate / "pyproject.toml").is_file():
            return candidate
    raise ConfigError("Could not locate project root containing configs/ and pyproject.toml.")


def load_config(root: str | Path | None = None) -> ProjectConfig:
    project_root = _find_project_root(Path(root) if root else None)
    configs = project_root / "configs"
    model_payload = _read_yaml(configs / "model.yaml")
    inference_payload = _read_yaml(configs / "inference.yaml")
    evaluation_payload = _read_yaml(configs / "evaluation.yaml")
    _check_keys(configs / "model.yaml", model_payload, {"clip", "grounding_dino", "sam2"})
    _check_keys(configs / "inference.yaml", inference_payload, {"seed", "device", "grounding", "clip"})
    _check_keys(configs / "evaluation.yaml", evaluation_payload, {"metrics"})

    model = ModelConfig(
        clip=_data(ClipModelConfig, model_payload.get("clip", {})),
        grounding_dino=_data(GroundingDINOConfig, model_payload.get("grounding_dino", {})),
        sam2=_data(SAM2Config, model_payload.get("sam2", {})),
    )
    inference = InferenceConfig(
        seed=int(inference_payload.get("seed", 42)),
        device=str(inference_payload.get("device", "auto")),
        grounding=_data(GroundingConfig, inference_payload.get("grounding", {})),
        clip=_data(ClipInferenceConfig, inference_payload.get("clip", {})),
    )
    evaluation_data = _data(EvaluationConfig, evaluation_payload.get("metrics", {}))
    evaluation = EvaluationConfig(
        box_iou_thresholds=tuple(evaluation_data.box_iou_thresholds),
        mask_iou_thresholds=tuple(evaluation_data.mask_iou_thresholds),
    )
    return ProjectConfig(model=model, inference=inference, evaluation=evaluation, root=project_root)
