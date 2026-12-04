"""Candidate-preserving CLIP + Grounding DINO + SAM 2 baseline."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image

from ..processing.region_extractor import crop_regions
from .prediction import CandidatePrediction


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
        mask_threshold: float | None = None,
    ) -> list[CandidatePrediction]:
        candidates = self.detector.detect(image, expression, box_threshold, text_threshold, max_candidates)
        predictions = [CandidatePrediction(**candidate) for candidate in candidates]

        if self.clip_encoder is not None and predictions:
            regions = crop_regions(image, [item.box for item in predictions])
            scores = list(self.clip_encoder.score_regions(regions, expression, batch_size=clip_batch_size))
            if len(scores) != len(predictions):
                raise ValueError("CLIP returned a different number of scores than candidates.")
            if any(not _is_finite_score(score) for score in scores):
                raise ValueError("CLIP returned a non-finite similarity score.")
            for prediction, score in zip(predictions, scores, strict=True):
                prediction.clip_score = float(score)

        if predictions:
            ranking_scores = [
                prediction.clip_score if prediction.clip_score is not None else prediction.detection_score
                for prediction in predictions
            ]
            if any(not _is_finite_score(score) for score in ranking_scores):
                raise ValueError("Candidate ranking scores must be finite.")
            chosen = max(range(len(predictions)), key=lambda index: ranking_scores[index])
            predictions[chosen].selected = True

        if self.segmenter is not None:
            segmented = [prediction for prediction in predictions if segment_all or prediction.selected]
            if segmented:
                results = self.segmenter.predict_boxes(image, [item.box for item in segmented])
                if len(results) != len(segmented):
                    raise ValueError("SAM 2 returned a different number of results than prompts.")
                for prediction, (masks, scores) in zip(segmented, results, strict=True):
                    mask_array = np.asarray(masks)
                    score_array = np.asarray(scores, dtype=float)
                    if mask_array.ndim < 3 or len(mask_array) != len(score_array):
                        raise ValueError("SAM 2 returned inconsistent masks and scores.")
                    if not score_array.size or not np.isfinite(score_array).all():
                        raise ValueError("SAM 2 returned no valid mask scores.")
                    best = int(np.argmax(score_array))
                    mask = mask_array[best]
                    prediction.mask = (
                        np.asarray(mask) > mask_threshold if mask_threshold is not None else mask
                    )
                    prediction.mask_score = float(score_array[best])
        return predictions
