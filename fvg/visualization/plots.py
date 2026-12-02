"""Evaluation chart helpers."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt


def save_iou_distribution(values, save_path: str | Path, title: str = "IoU distribution"):
    scores = [float(value) for value in values]
    if not all(math.isfinite(value) and 0 <= value <= 1 for value in scores):
        raise ValueError("IoU values must be finite and between 0 and 1.")
    fig, axis = plt.subplots(figsize=(8, 5))
    axis.hist(scores, bins=20, range=(0, 1), edgecolor="black")
    axis.set(xlabel="IoU", ylabel="Sample count", title=title)
    fig.tight_layout()
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    return fig


def save_latency_comparison(names, seconds, save_path: str | Path):
    labels = list(names)
    timings = [float(value) for value in seconds]
    if len(labels) != len(timings):
        raise ValueError("Each experiment name must have a latency value.")
    if not all(math.isfinite(value) and value >= 0 for value in timings):
        raise ValueError("Latency values must be finite and non-negative.")
    fig, axis = plt.subplots(figsize=(8, 5))
    axis.bar(labels, timings)
    axis.set(xlabel="Experiment", ylabel="Inference time (seconds)", title="Inference latency")
    axis.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    return fig
