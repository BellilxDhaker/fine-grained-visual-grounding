import matplotlib.pyplot as plt
import numpy as np
import pytest
from PIL import Image

from fvg.visualization.architecture import save_architecture_diagram
from fvg.visualization.bounding_boxes import plot_candidates
from fvg.visualization.comparison import plot_pipeline_comparison
from fvg.visualization.plots import save_iou_distribution, save_latency_comparison
from fvg.visualization.segmentation import plot_mask_overlay


def make_image():
    return Image.new("RGB", (8, 8), "white")


def test_plot_candidates_writes_figure(tmp_path):
    path = tmp_path / "candidates.png"
    fig = plot_candidates(
        make_image(),
        [{"box": [1, 1, 4, 4], "detection_score": 0.9, "selected": True}],
        "Candidates",
        path,
    )
    assert path.is_file()
    plt.close(fig)


def test_plot_mask_overlay_validates_mask_shape(tmp_path):
    mask = np.zeros((8, 8), dtype=bool)
    mask[1:3, 1:3] = True
    path = tmp_path / "mask.png"
    fig = plot_mask_overlay(make_image(), mask, "Mask", path)
    assert path.is_file()
    plt.close(fig)
    with pytest.raises(ValueError, match="does not match"):
        plot_mask_overlay(make_image(), np.zeros((4, 4), dtype=bool), "Mask", path)


def test_plot_pipeline_comparison_writes_figure(tmp_path):
    mask = np.zeros((8, 8), dtype=bool)
    mask[1:3, 1:3] = True
    candidates = [
        {
            "box": [1, 1, 4, 4],
            "detection_score": 0.9,
            "selected": True,
            "mask": mask,
        }
    ]
    path = tmp_path / "comparison.png"
    fig = plot_pipeline_comparison(make_image(), candidates, "Baseline", path)
    assert path.is_file()
    plt.close(fig)


def test_evaluation_plots_write_figures(tmp_path):
    iou_path = tmp_path / "iou.png"
    latency_path = tmp_path / "latency.png"
    iou_fig = save_iou_distribution([0.2, 0.8], iou_path)
    latency_fig = save_latency_comparison(["baseline"], [1.25], latency_path)
    assert iou_path.is_file()
    assert latency_path.is_file()
    plt.close(iou_fig)
    plt.close(latency_fig)


def test_save_architecture_diagram_writes_figure(tmp_path):
    path = tmp_path / "architecture.png"
    fig = save_architecture_diagram(path)
    assert path.is_file()
    plt.close(fig)
