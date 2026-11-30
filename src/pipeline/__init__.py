"""End-to-end grounding pipeline."""

from .grounding_pipeline import GroundingPipeline
from .prediction import CandidatePrediction

__all__ = ["GroundingPipeline", "CandidatePrediction"]
