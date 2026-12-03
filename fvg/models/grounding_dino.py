"""Hugging Face Grounding DINO text-conditioned detection adapter."""

from __future__ import annotations

import inspect
from typing import Any

from PIL import Image


def _as_list(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().tolist()
    if hasattr(value, "tolist"):
        return value.tolist()
    return list(value)


def _normalize_prompt(expression: str) -> str:
    prompt = expression.strip()
    return prompt if prompt.endswith(".") else f"{prompt}."


class GroundingDINODetector:
    """Produce all thresholded candidate boxes for a referring expression."""

    def __init__(self, model_id: str = "IDEA-Research/grounding-dino-tiny", device: str = "cpu"):
        try:
            import torch
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        except ImportError as exc:
            raise ImportError("GroundingDINODetector requires torch and transformers.") from exc

        self.torch = torch
        self.device = torch.device(device)
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(self.device).eval()
        self.model_id = model_id

    def detect(
        self,
        image: Image.Image,
        expression: str,
        box_threshold: float = 0.25,
        text_threshold: float = 0.25,
        max_candidates: int | None = 100,
    ) -> list[dict]:
        if not isinstance(expression, str) or not expression.strip():
            raise ValueError("expression must be a non-empty string.")
        if not 0 <= box_threshold <= 1 or not 0 <= text_threshold <= 1:
            raise ValueError("Detection thresholds must be between 0 and 1.")
        if max_candidates is not None and (
            isinstance(max_candidates, bool) or not isinstance(max_candidates, int) or max_candidates < 0
        ):
            raise ValueError("max_candidates must be None or a non-negative integer.")
        rgb = image.convert("RGB")
        prompt = _normalize_prompt(expression)
        inputs = self.processor(images=rgb, text=prompt, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with self.torch.inference_mode():
            outputs = self.model(**inputs)
        input_ids = inputs["input_ids"]
        input_ids = input_ids.cpu() if hasattr(input_ids, "cpu") else input_ids
        post_process = self.processor.post_process_grounded_object_detection
        parameters = inspect.signature(post_process).parameters
        threshold_key = "threshold" if "threshold" in parameters else "box_threshold"
        detections = post_process(
            outputs,
            input_ids,
            text_threshold=text_threshold,
            target_sizes=[(rgb.height, rgb.width)],
            **{threshold_key: box_threshold},
        )[0]
        boxes = _as_list(detections["boxes"])
        scores = _as_list(detections["scores"])
        raw_labels = detections.get("text_labels")
        if raw_labels is None:
            raw_labels = detections.get("labels", [""] * len(boxes))
        labels = _as_list(raw_labels)
        if not len(boxes) == len(scores) == len(labels):
            raise ValueError("Grounding DINO returned inconsistent boxes, scores, and labels.")
        candidates: list[dict[str, Any]] = [
            {"box": [float(value) for value in box], "detection_score": float(score), "label": str(label)}
            for box, score, label in zip(boxes, scores, labels, strict=True)
        ]
        candidates.sort(key=lambda item: item["detection_score"], reverse=True)
        return candidates if max_candidates is None else candidates[:max_candidates]
