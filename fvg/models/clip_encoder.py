"""Hugging Face CLIP image/text encoding and candidate-region scoring."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import numpy as np
from PIL import Image


def _pooled_features(output):
    features = getattr(output, "pooler_output", None)
    return output if features is None else features


class CLIPEncoder:
    """Encode image/text inputs and compute cosine similarity scores."""

    def __init__(self, model_id: str = "openai/clip-vit-base-patch32", device: str = "cpu"):
        try:
            import torch
            from transformers import CLIPModel, CLIPProcessor
        except ImportError as exc:
            raise ImportError("CLIPEncoder requires torch and transformers.") from exc

        self.torch = torch
        self.device = torch.device(device)
        self.processor = CLIPProcessor.from_pretrained(model_id)
        model = cast(Any, CLIPModel.from_pretrained(model_id))
        self.model = model.to(self.device).eval()
        self.model_id = model_id

    def encode_image(self, image: Image.Image) -> np.ndarray:
        inputs = self.processor(images=image.convert("RGB"), return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with self.torch.inference_mode():
            features = _pooled_features(self.model.get_image_features(**inputs))
            features = self.torch.nn.functional.normalize(features, dim=-1)
        return features[0].detach().cpu().numpy()

    def encode_text(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        inputs = self.processor(text=list(texts), padding=True, truncation=True, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with self.torch.inference_mode():
            features = _pooled_features(self.model.get_text_features(**inputs))
            features = self.torch.nn.functional.normalize(features, dim=-1)
        return features.detach().cpu().numpy()

    def score_regions(self, regions: Sequence[Image.Image], text: str, batch_size: int = 16) -> np.ndarray:
        """Return normalized image-text cosine similarities for each region."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive.")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string.")
        if not regions:
            return np.empty((0,), dtype=np.float32)
        text_features = self.encode_text([text])
        scores: list[float] = []
        for start in range(0, len(regions), batch_size):
            batch = [region.convert("RGB") for region in regions[start : start + batch_size]]
            inputs = self.processor(images=batch, return_tensors="pt")
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            with self.torch.inference_mode():
                image_features = _pooled_features(self.model.get_image_features(**inputs))
                image_features = self.torch.nn.functional.normalize(image_features, dim=-1)
            scores.extend((image_features.detach().cpu().numpy() @ text_features[0]).tolist())
        return np.asarray(scores, dtype=np.float32)
