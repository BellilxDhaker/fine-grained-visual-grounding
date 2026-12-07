"""Render the system architecture diagram used in documentation."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def save_architecture_diagram(save_path: str | Path):
    fig, axis = plt.subplots(figsize=(12, 4))
    axis.set_xlim(0, 12)
    axis.set_ylim(0, 4)
    axis.axis("off")
    nodes = [
        (0.25, 1.4, 1.8, 1.1, "Image +\nreferring expression"),
        (2.65, 1.4, 2.0, 1.1, "Grounding DINO\ncandidate boxes"),
        (5.25, 1.4, 2.0, 1.1, "CLIP region\nsimilarity ranking"),
        (7.85, 1.4, 1.8, 1.1, "Selected\ntarget"),
        (10.15, 1.4, 1.6, 1.1, "SAM 2\nmask"),
    ]
    for x, y, width, height, label in nodes:
        axis.add_patch(
            FancyBboxPatch(
                (x, y),
                width,
                height,
                boxstyle="round,pad=0.12",
                facecolor="#e8f1fb",
                edgecolor="#315a7d",
                linewidth=1.5,
            )
        )
        axis.text(x + width / 2, y + height / 2, label, ha="center", va="center", fontsize=10)
    for start, end in [(2.05, 2.65), (4.65, 5.25), (7.25, 7.85), (9.65, 10.15)]:
        axis.annotate(
            "",
            xy=(end, 1.95),
            xytext=(start, 1.95),
            arrowprops={"arrowstyle": "->", "lw": 1.5, "color": "#315a7d"},
        )
    axis.text(3.65, 0.75, "retain all candidates", ha="center", fontsize=9, color="#315a7d")
    axis.text(6.25, 0.75, "scores kept alongside detections", ha="center", fontsize=9, color="#315a7d")
    axis.set_title("Fine-Grained Visual Grounding Baseline", fontsize=15, pad=12)
    fig.tight_layout()
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    return fig
