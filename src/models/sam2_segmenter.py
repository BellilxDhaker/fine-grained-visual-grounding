"""Optional SAM 2 image predictor adapter."""

from __future__ import annotations

import math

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

    def predict(self, image: Image.Image, box: list[float], multimask_output: bool = True):
        if len(box) != 4 or not all(math.isfinite(float(value)) for value in box):
            raise ValueError("A box prompt must contain four finite coordinates.")
        rgb = image.convert("RGB")
        prompt_box = clamp_box(list(map(float, box)), rgb.width, rgb.height)
        if prompt_box[2] <= prompt_box[0] or prompt_box[3] <= prompt_box[1]:
            raise ValueError("A box prompt must have a positive area inside the image.")
        self.predictor.set_image(np.asarray(rgb))
        masks, scores, _ = self.predictor.predict(
            box=np.asarray(prompt_box, dtype=np.float32),
            multimask_output=multimask_output,
        )
        mask_array = np.asarray(masks)
        score_array = np.asarray(scores, dtype=float)
        if not mask_array.size or len(mask_array) != len(score_array):
            raise ValueError("SAM 2 returned inconsistent masks and scores.")
        if not np.isfinite(score_array).all():
            raise ValueError("SAM 2 returned a non-finite mask score.")
        return mask_array, score_array
