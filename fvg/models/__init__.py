"""Model adapters for CLIP, Grounding DINO, and SAM 2."""

from .clip_encoder import CLIPEncoder
from .grounding_dino import GroundingDINODetector
from .sam2_segmenter import SAM2Segmenter

__all__ = ["CLIPEncoder", "GroundingDINODetector", "SAM2Segmenter"]
