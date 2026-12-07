"""Candidate bounding-box rendering."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image


def plot_candidates(image: Image.Image, candidates: list[dict], title: str, save_path: str | Path):
    fig, axis = plt.subplots(figsize=(10, 7))
    axis.imshow(image.convert("RGB"))
    for index, candidate in enumerate(candidates):
        x1, y1, x2, y2 = candidate["box"]
        selected = candidate.get("selected", False)
        color = "lime" if selected else "orange"
        axis.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, color=color, linewidth=2))
        score = candidate.get("clip_score")
        score_label = f"CLIP {score:.3f}" if score is not None else f"det {candidate['detection_score']:.3f}"
        axis.text(
            x1,
            y1,
            f"{index}: {score_label}",
            color="black",
            fontsize=9,
            bbox={"facecolor": color, "alpha": 0.8, "pad": 2},
        )
    axis.set_title(title)
    axis.axis("off")
    fig.tight_layout()
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    return fig
