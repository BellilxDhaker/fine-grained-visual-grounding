"""Segmentation mask visualization."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def plot_mask_overlay(image: Image.Image, mask, title: str, save_path: str | Path):
    rgb = image.convert("RGB")
    mask_array = np.asarray(mask, dtype=bool)
    if mask_array.shape != (rgb.height, rgb.width):
        raise ValueError(f"Mask shape {mask_array.shape} does not match image {(rgb.height, rgb.width)}")
    fig, axis = plt.subplots(figsize=(10, 7))
    axis.imshow(rgb)
    axis.imshow(np.ma.masked_where(~mask_array, mask_array), cmap="spring", alpha=0.45)
    axis.set_title(title)
    axis.axis("off")
    fig.tight_layout()
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    return fig
