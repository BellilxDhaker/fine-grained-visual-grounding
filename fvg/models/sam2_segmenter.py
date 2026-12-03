"""Optional SAM 2 image predictor adapter."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from PIL import Image

from ..processing.image_processor import clamp_box
from ..utils.checkpoint import require_checkpoint


class SAM2Segmenter:
    """Generate masks for box prompts using the official SAM 2 package."""

    def __init__(self, config: str, checkpoint: str, device: str = "cpu"):
        if not config or not checkpoint:
            raise ValueError("Provide both a SAM 2 model config and checkpoint path.")
        checkpoint_path = require_checkpoint(checkpoint)
        try:
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
        except ImportError as exc:
            raise ImportError(
                "SAM 2 requires the official facebookresearch/sam2 package; see README.md."
            ) from exc

        model = build_sam2(config, str(checkpoint_path), device=device)
        self.predictor = SAM2ImagePredictor(model)

    @staticmethod
    def _prompt_box(image: Image.Image, box: Sequence[float]) -> np.ndarray:
        if len(box) != 4 or not all(math.isfinite(float(value)) for value in box):
            raise ValueError("A box prompt must contain four finite coordinates.")
        prompt_box = clamp_box(list(map(float, box)), image.width, image.height)
        if prompt_box[2] <= prompt_box[0] or prompt_box[3] <= prompt_box[1]:
            raise ValueError("A box prompt must have a positive area inside the image.")
        return np.asarray(prompt_box, dtype=np.float32)

    def _predict_prompt(self, prompt_box: np.ndarray, multimask_output: bool):
        masks, scores, _ = self.predictor.predict(box=prompt_box, multimask_output=multimask_output)
        mask_array = np.asarray(masks)
        score_array = np.asarray(scores, dtype=float)
        if not mask_array.size or len(mask_array) != len(score_array):
            raise ValueError("SAM 2 returned inconsistent masks and scores.")
        if not np.isfinite(score_array).all():
            raise ValueError("SAM 2 returned a non-finite mask score.")
        return mask_array, score_array

    def set_image(self, image: Image.Image) -> None:
        rgb = image.convert("RGB")
        self.predictor.set_image(np.asarray(rgb))

    def predict_boxes(
        self,
        image: Image.Image,
        boxes: Sequence[Sequence[float]],
        multimask_output: bool = True,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        if not boxes:
            return []
        rgb = image.convert("RGB")
        prompts = [self._prompt_box(rgb, box) for box in boxes]
        self.set_image(rgb)
        return [self._predict_prompt(prompt, multimask_output) for prompt in prompts]

    def predict(
        self, image: Image.Image, box: Sequence[float], multimask_output: bool = True
    ) -> tuple[np.ndarray, np.ndarray]:
        results = self.predict_boxes(image, [box], multimask_output=multimask_output)
        return results[0]
