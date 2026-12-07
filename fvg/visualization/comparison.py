"""Side-by-side input, localization, and segmentation views."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image


def plot_pipeline_comparison(image: Image.Image, candidates: list[dict], title: str, save_path: str | Path):
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    rgb = image.convert("RGB")
    axes[0].imshow(rgb)
    axes[0].set_title("Input")
    axes[1].imshow(rgb)
    for candidate in candidates:
        x1, y1, x2, y2 = candidate["box"]
        selected = candidate.get("selected", False)
        axes[1].add_patch(
            Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                fill=False,
                edgecolor="lime" if selected else "orange",
                linewidth=2,
            )
        )
    axes[1].set_title("Candidates (selected in green)")
    axes[2].imshow(rgb)
    selected = next((item for item in candidates if item.get("selected")), None)
    if selected is not None and selected.get("mask") is not None:
        mask = np.asarray(selected["mask"], dtype=bool)
        if mask.shape != (rgb.height, rgb.width):
            raise ValueError(f"Mask shape {mask.shape} does not match image {(rgb.height, rgb.width)}")
        axes[2].imshow(np.ma.masked_where(~mask, mask), cmap="spring", alpha=0.45)
        axes[2].set_title("Selected target mask")
    else:
        axes[2].set_title("No selected mask")
    for axis in axes:
        axis.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    return fig
