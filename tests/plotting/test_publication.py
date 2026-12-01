"""The publication save path: legend placement, size limits, and file formats."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from PIL import Image

from ibd_biom_glycoda.plotting.publication import (
    FIGURE_WIDTH,
    JOURNAL,
    legend_overlaps_data,
    move_overlapping_legends,
    save_publication_figure,
)


def _figure(width: str, height: float):
    """A constrained-layout figure at a journal column width."""
    return plt.figure(figsize=(FIGURE_WIDTH[width], height), layout="constrained")


def _figure_with_legend(loc: str):
    fig = _figure("single", 2.0)
    ax = fig.add_subplot()
    x = np.linspace(0, 1, 50)
    ax.plot(x, x, label="rising")
    ax.plot(x, 1 - x, label="falling")
    ax.legend(loc=loc)
    return fig, ax


def test_a_legend_on_the_data_is_moved_to_the_right():
    fig, ax = _figure_with_legend("center")
    fig.draw_without_rendering()
    assert legend_overlaps_data(ax)

    moved = move_overlapping_legends(fig)

    assert moved == [ax]
    renderer = fig.canvas.get_renderer()
    assert (
        ax.get_legend().get_window_extent(renderer).x0
        >= ax.get_window_extent(renderer).x1
    )
    plt.close(fig)


def test_a_legend_in_an_empty_corner_stays():
    fig = _figure("single", 2.0)
    ax = fig.add_subplot()
    ax.plot([0, 0.3], [0, 0.3], label="low corner")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.legend(loc="upper right")

    assert move_overlapping_legends(fig) == []
    plt.close(fig)


def test_reference_lines_do_not_count_as_data():
    fig = _figure("single", 2.0)
    ax = fig.add_subplot()
    ax.plot([0, 0.2], [0, 0.2], label="data")
    ax.axhline(0.9, color="0.6")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.legend(loc="upper right")
    fig.draw_without_rendering()

    assert not legend_overlaps_data(ax)
    plt.close(fig)


def test_save_writes_vector_pdf_flat_tiff_and_preview(tmp_path):
    fig, _ = _figure_with_legend("lower right")

    paths = save_publication_figure(fig, "example", tmp_path, formats=("pdf", "tiff"))

    assert [p.name for p in paths] == ["example.pdf", "example.tif", "example.png"]
    with Image.open(tmp_path / "example.tif") as image:
        assert image.mode == "RGB"
        assert round(image.info["dpi"][0]) == JOURNAL.raster_dpi
    plt.close(fig)


def test_save_rejects_png_as_a_submission_format(tmp_path):
    fig, _ = _figure_with_legend("lower right")
    with pytest.raises(ValueError, match="does not accept"):
        save_publication_figure(fig, "example", tmp_path, formats=("png",))
    plt.close(fig)


def test_save_rejects_a_figure_wider_than_the_page(tmp_path):
    fig = plt.figure(figsize=(FIGURE_WIDTH["double"] + 3, 2), layout="constrained")
    fig.add_subplot().plot([0, 1], [0, 1])
    with pytest.raises(ValueError, match="exceeds"):
        save_publication_figure(fig, "wide", tmp_path)
    plt.close(fig)


def test_a_legend_with_no_room_on_the_right_goes_below_the_panel(tmp_path):
    fig = _figure("double", 2.0)
    axes = fig.subplots(1, 3)
    x = np.linspace(0, 1, 50)
    for ax in axes:
        ax.plot(x, x)
    for k in range(8):
        axes[-1].plot(x, x * (k + 1) / 8, label=f"series name {k}")
    axes[-1].legend(loc="center", ncol=4)

    save_publication_figure(fig, "crowded", tmp_path, preview=False)

    renderer = fig.canvas.get_renderer()
    legend = axes[-1].get_legend().get_window_extent(renderer)
    assert legend.y1 <= axes[-1].get_window_extent(renderer).y0
    plt.close(fig)


def test_a_legend_is_not_moved_onto_a_neighboring_panel(tmp_path):
    fig = _figure("double", 2.5)
    left, right = fig.subplots(1, 2)
    x = np.linspace(0, 1, 50)
    for k in range(5):
        left.plot(x, x * (k + 1) / 5, label=f"a long legend entry {k}")
    right.plot(x, x)
    left.legend(loc="center")

    save_publication_figure(fig, "neighbors", tmp_path, preview=False)

    renderer = fig.canvas.get_renderer()
    legend = left.get_legend().get_window_extent(renderer)
    assert not legend.overlaps(right.get_tightbbox(renderer))
    plt.close(fig)
