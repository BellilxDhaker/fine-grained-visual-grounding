"""Extract bounded image regions for candidate-level CLIP ranking."""

from __future__ import annotations

from PIL import Image

from .image_processor import clamp_box


def crop_regions(image: Image.Image, boxes: list[list[float]]) -> list[Image.Image]:
    rgb = image.convert("RGB")
    regions = []
    for box in boxes:
        x1, y1, x2, y2 = clamp_box(box, rgb.width, rgb.height)
        left, top = int(round(x1)), int(round(y1))
        right, bottom = int(round(x2)), int(round(y2))
        if right <= left or bottom <= top:
            raise ValueError(f"Degenerate candidate box: {box}")
        regions.append(rgb.crop((left, top, right, bottom)))
    return regions
