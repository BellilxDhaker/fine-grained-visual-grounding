"""Model adapters for CLIP, Grounding DINO, and SAM 2."""

from .clip_encoder import CLIPEncoder
from .factory import build_clip_encoder, build_detector, build_pipeline, build_segmenter, resolve_device
from .grounding_dino import GroundingDINODetector
from .protocols import Detector, Scorer, Segmenter
from .sam2_segmenter import SAM2Segmenter

__all__ = [
    "CLIPEncoder",
    "Detector",
    "GroundingDINODetector",
    "SAM2Segmenter",
    "Scorer",
    "Segmenter",
    "build_clip_encoder",
    "build_detector",
    "build_pipeline",
    "build_segmenter",
    "resolve_device",
]
