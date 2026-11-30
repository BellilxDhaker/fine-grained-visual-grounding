"""Image loading and box validation helpers."""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image


def load_rgb_image(path: str | Path) -> Image.Image:
    """Load an image as RGB and detach it from the underlying file handle."""
    image_path = Path(path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")
    with Image.open(image_path) as image:
        return image.convert("RGB").copy()


def clamp_box(box: list[float], width: int, height: int) -> list[float]:
    if len(box) != 4:
        raise ValueError("A box must contain [x_min, y_min, x_max, y_max].")
    coordinates = list(map(float, box))
    if not all(math.isfinite(value) for value in coordinates):
        raise ValueError("Box coordinates must be finite.")
    x1, y1, x2, y2 = coordinates
    x1, x2 = sorted((max(0.0, min(width, x1)), max(0.0, min(width, x2))))
    y1, y2 = sorted((max(0.0, min(height, y1)), max(0.0, min(height, y2))))
    return [x1, y1, x2, y2]
