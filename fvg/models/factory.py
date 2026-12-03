"""Factories that assemble models and the end-to-end pipeline from config."""

from __future__ import annotations

from pathlib import Path

from ..config import ModelConfig, ProjectConfig
from ..pipeline import GroundingPipeline
from ..utils.device import get_device
from ..utils.paths import model_root as default_model_root
from ..utils.paths import resolve_model, resolve_path
from .clip_encoder import CLIPEncoder
from .grounding_dino import GroundingDINODetector
from .sam2_segmenter import SAM2Segmenter


def resolve_device(preference: str) -> str:
    return preference if preference != "auto" else get_device(preference)


def _local_id(model_id: str) -> str:
    return model_id.rsplit("/", 1)[-1]


def build_detector(config: ModelConfig, root: Path, device: str) -> GroundingDINODetector:
    model_id = resolve_model(
        default_model_root(root), _local_id(config.grounding_dino.model_id), config.grounding_dino.model_id
    )
    return GroundingDINODetector(model_id=model_id, device=device)


def build_clip_encoder(config: ModelConfig, root: Path, device: str) -> CLIPEncoder:
    model_id = resolve_model(default_model_root(root), _local_id(config.clip.model_id), config.clip.model_id)
    return CLIPEncoder(model_id=model_id, device=device)


def build_segmenter(config: ModelConfig, root: Path, device: str) -> SAM2Segmenter | None:
    sam2 = config.sam2
    if not sam2.enabled:
        return None
    if not sam2.config or not sam2.checkpoint:
        raise ValueError("SAM 2 is enabled but config or checkpoint is missing.")
    checkpoint = resolve_path(sam2.checkpoint, root)
    return SAM2Segmenter(config=sam2.config, checkpoint=str(checkpoint), device=device)


def build_pipeline(config: ProjectConfig, device: str | None = None) -> GroundingPipeline:
    selected_device = resolve_device(device or config.inference.device)
    return GroundingPipeline(
        detector=build_detector(config.model, config.root, selected_device),
        clip_encoder=build_clip_encoder(config.model, config.root, selected_device),
        segmenter=build_segmenter(config.model, config.root, selected_device),
    )
