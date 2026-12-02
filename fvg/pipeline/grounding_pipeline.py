"""Candidate-preserving CLIP + Grounding DINO + SAM 2 baseline."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image

from .prediction import CandidatePrediction
from ..processing.region_extractor import crop_regions


def _is_finite_score(value) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


class GroundingPipeline:
    """Run detection, region ranking and optional segmentation without early filtering."""

    def __init__(self, detector, clip_encoder=None, segmenter=None):
        self.detector = detector
        self.clip_encoder = clip_encoder
        self.segmenter = segmenter

    def predict(
        self,
        image: Image.Image,
        expression: str,
        box_threshold: float = 0.25,
        text_threshold: float = 0.25,
        max_candidates: int | None = 100,
        segment_all: bool = False,
        clip_batch_size: int = 16,
    ) -> list[CandidatePrediction]:
        candidates = self.detector.detect(
            image, expression, box_threshold, text_threshold, max_candidates
        )
        predictions = [CandidatePrediction(**candidate) for candidate in candidates]

        if self.clip_encoder is not None and predictions:
            regions = crop_regions(image, [item.box for item in predictions])
            scores = list(self.clip_encoder.score_regions(regions, expression, batch_size=clip_batch_size))
            if len(scores) != len(predictions):
                raise ValueError("CLIP returned a different number of scores than candidates.")
            if any(not _is_finite_score(score) for score in scores):
                raise ValueError("CLIP returned a non-finite similarity score.")
            for prediction, score in zip(predictions, scores):
                prediction.clip_score = float(score)

        if predictions:
            ranking_scores = [
                prediction.clip_score
                if prediction.clip_score is not None
                else prediction.detection_score
                for prediction in predictions
            ]
            if any(not _is_finite_score(score) for score in ranking_scores):
                raise ValueError("Candidate ranking scores must be finite.")
            chosen = max(range(len(predictions)), key=lambda index: ranking_scores[index])
            predictions[chosen].selected = True

        if self.segmenter is not None:
            for prediction in predictions:
                if segment_all or prediction.selected:
                    masks, scores = self.segmenter.predict(image, prediction.box)
                    mask_array = np.asarray(masks)
                    score_array = np.asarray(scores, dtype=float)
                    if mask_array.ndim < 3 or len(mask_array) != len(score_array):
                        raise ValueError("SAM 2 returned inconsistent masks and scores.")
                    if not score_array.size or not np.isfinite(score_array).all():
                        raise ValueError("SAM 2 returned no valid mask scores.")
                    best = int(np.argmax(score_array))
                    prediction.mask = mask_array[best]
                    prediction.mask_score = float(score_array[best])
        return predictions
