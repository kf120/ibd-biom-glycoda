"""Publication figure settings: one journal specification, one save function.

Every notebook styles figures with :func:`rcparams_publication`, sizes them with
:data:`FIGURE_WIDTH`, and writes them with :func:`save_publication_figure`, so a
change of target journal is a change to :data:`JOURNAL` alone.
"""

import io
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.figure import Figure
from matplotlib.transforms import Bbox, offset_copy
from PIL import Image

from ibd_biom_glycoda.plotting.colors import create_rgb_palette

logger = logging.getLogger(__name__)

MM = 1 / 25.4


@dataclass(frozen=True)
class JournalSpec:
    """Figure requirements of one journal; widths and heights in millimeters."""

    name: str
    widths_mm: dict[str, float]
    max_height_mm: float
    font: str
    font_size: float
    panel_label_size: float
    raster_dpi: int
    submission_formats: tuple[str, ...] = ("pdf",)
    preview_dpi: int = 300
    accepted_formats: tuple[str, ...] = field(default=("pdf", "tiff", "eps", "jpeg"))


CELL_SYSTEMS = JournalSpec(
    name="Cell Systems",
    widths_mm={"single": 85, "one_and_half": 114, "double": 174},
    max_height_mm=225,
    font="Arial",
    font_size=7,
    panel_label_size=9,
    # Line art and combination figures: 1,000 dpi at final size.
    raster_dpi=1000,
)
JOURNAL = CELL_SYSTEMS
"""The journal every figure is prepared for."""

FIGURE_WIDTH = {name: mm * MM for name, mm in JOURNAL.widths_mm.items()}
"""Column widths in inches."""
MAX_FIGURE_HEIGHT = JOURNAL.max_height_mm * MM


def rcparams_publication(palette: str = "okabe_ito") -> None:
    """Set matplotlib for the journal: its font and sizes, thin lines, embedded fonts."""
    mpl.style.use("default")
    colors = [mpl.colors.rgb2hex(c) for c in create_rgb_palette(palette)]
    plt.rcParams["axes.prop_cycle"] = plt.cycler(color=colors)
    size = JOURNAL.font_size
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [JOURNAL.font, "Helvetica", "DejaVu Sans"],
            "font.size": size,
            "axes.titlesize": size,
            "axes.titleweight": "normal",
            "axes.labelsize": size,
            "xtick.labelsize": size - 0.5,
            "ytick.labelsize": size - 0.5,
            "legend.fontsize": size - 0.5,
            "legend.title_fontsize": size,
            "legend.frameon": False,
            "legend.handlelength": 1.2,
            "legend.borderaxespad": 0.3,
            "axes.linewidth": 0.6,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.labelpad": 2,
            "axes.titlepad": 3,
            "axes.grid": False,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.major.pad": 1.5,
            "ytick.major.pad": 1.5,
            "lines.linewidth": 1.0,
            "lines.markersize": 3.5,
            "errorbar.capsize": 1.5,
            "patch.linewidth": 0.5,
            # Embed TrueType fonts so text stays editable and renders as the journal font.
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "figure.dpi": 150,
            "figure.facecolor": "white",
            "savefig.transparent": False,
        }
    )


def add_panel_labels(
    axes, labels: str | None = None, x: float = -14, y: float = 4
) -> None:
    """Label panels A, B, C... at their top-left corners.

    ``x`` and ``y`` are offsets in points from each axes' top-left corner, so the
    labels keep their place whatever the panel size.
    """
    axes = list(np.atleast_1d(axes).ravel())
    labels = labels or "ABCDEFGHIJKLMNOP"[: len(axes)]
    for ax, text in zip(axes, labels, strict=True):
        ax.annotate(
            text,
            xy=(0, 1),
            xycoords="axes fraction",
            xytext=(x, y),
            textcoords="offset points",
            fontsize=JOURNAL.panel_label_size,
            fontweight="bold",
            ha="right",
            va="bottom",
        )


def _renderer(fig):
    """The figure's renderer; the Agg canvases used for saving all provide one."""
    return fig.canvas.get_renderer()  # type: ignore[attr-defined]


def _densify(points: np.ndarray, steps: int = 12) -> np.ndarray:
    """Points along a polyline, so a segment that only crosses a box is still seen."""
    if len(points) < 2:
        return points
    fractions = np.linspace(0, 1, steps)[:, None, None]
    segments = points[:-1][None] + fractions * (points[1:] - points[:-1])[None]
    return segments.reshape(-1, 2)


def _data_bboxes(ax: Axes, renderer) -> tuple[np.ndarray, list[Bbox]]:
    """Display-space points of the plotted data, and boxes of bars and in-axes text.

    Reference lines drawn in axes coordinates (``axhline``, ``axvline``) and
    shaded backgrounds are not data, so a legend may sit over them.
    """
    points = [np.empty((0, 2))]
    boxes: list[Bbox] = []
    for line in ax.lines:
        if line.get_transform() is not ax.transData or not line.get_visible():
            continue
        xy = np.asarray(line.get_xydata(), dtype=float)
        xy = xy[np.isfinite(xy).all(axis=1)]
        if len(xy):
            drawn = line.get_transform().transform(xy)
            points.append(
                _densify(drawn) if line.get_linestyle() not in ("None", "") else drawn
            )
    for collection in ax.collections:
        if not collection.get_visible() or collection.get_zorder() < 0:
            continue
        if isinstance(collection, LineCollection):
            for segment in collection.get_segments():
                if len(segment):
                    points.append(
                        _densify(collection.get_transform().transform(segment))
                    )
        elif isinstance(collection, PolyCollection):
            # Filled bands (confidence regions) count; full-height shading does not.
            for path in collection.get_paths():
                vertices = collection.get_transform().transform(path.vertices)
                points.append(vertices[np.isfinite(vertices).all(axis=1)])
        else:
            offsets = np.asarray(collection.get_offsets(), dtype=float)
            if len(offsets):
                points.append(collection.get_offset_transform().transform(offsets))
    for patch in ax.patches:
        if patch.get_visible() and patch.get_zorder() >= 0:
            boxes.append(patch.get_window_extent(renderer))
    for text in ax.texts:
        if text.get_visible() and text.get_text().strip():
            boxes.append(text.get_window_extent(renderer))
    return np.vstack(points), boxes


def legend_overlaps_data(ax: Axes, renderer=None) -> bool:
    """Whether the axes' legend sits on plotted data, bars, or in-axes text."""
    legend = ax.get_legend()
    if legend is None or not legend.get_visible():
        return False
    renderer = renderer or _renderer(ax.figure)
    box = legend.get_window_extent(renderer)
    if not box.overlaps(ax.get_window_extent(renderer)):
        return False
    points, boxes = _data_bboxes(ax, renderer)
    inside = (
        (points[:, 0] > box.x0)
        & (points[:, 0] < box.x1)
        & (points[:, 1] > box.y0)
        & (points[:, 1] < box.y1)
    )
    return bool(inside.any()) or any(box.overlaps(other) for other in boxes)


def _fits_page(fig: Figure) -> bool:
    fig.draw_without_rendering()
    return fig.get_tightbbox(_renderer(fig)).width <= max(FIGURE_WIDTH.values()) + 0.05


def _panel_below(ax: Axes, renderer) -> bool:
    """Whether another panel sits underneath ``ax`` and overlaps it horizontally."""
    box = ax.get_window_extent(renderer)
    for other in ax.figure.axes:
        if other is ax or not other.get_visible():
            continue
        candidate = other.get_window_extent(renderer)
        if candidate.y1 <= box.y0 and candidate.x0 < box.x1 and candidate.x1 > box.x0:
            return True
    return False


def _covers_other_panel(ax: Axes) -> bool:
    """Whether the axes' legend overlaps any other panel, including its tick labels."""
    renderer = _renderer(ax.figure)
    legend = ax.get_legend()
    assert legend is not None
    box = legend.get_window_extent(renderer)
    for other in ax.figure.axes:
        if other is ax or not other.get_visible():
            continue
        tight = other.get_tightbbox(renderer)
        if tight is not None and box.overlaps(tight):
            return True
    return False


def move_overlapping_legends(fig: Figure) -> list[Axes]:
    """Move every legend that covers its panel's data off the data.

    The legend goes to the panel's right side. If that would push the figure
    past the widest journal column, it goes below the panel when nothing sits
    underneath, and otherwise to the least crowded spot inside the panel.
    """
    fig.draw_without_rendering()
    renderer = _renderer(fig)
    moved = []
    for ax in fig.axes:
        if not legend_overlaps_data(ax, renderer):
            continue
        legend = ax.get_legend()
        assert legend is not None  # legend_overlaps_data found one
        legend.set_loc("upper left")
        legend.set_bbox_to_anchor((1.02, 1.0), transform=ax.transAxes)
        if not _fits_page(fig) or _covers_other_panel(ax):
            renderer = _renderer(fig)
            if _panel_below(ax, renderer):
                legend.set_bbox_to_anchor(None)
                legend.set_loc("best")
            else:
                # Fixed points below the tick labels; outside the layout so the
                # panel keeps its size, and the saved file grows downwards.
                tight = ax.get_tightbbox(renderer)
                assert tight is not None
                gap = (ax.get_window_extent(renderer).y0 - tight.y0) * 72 / fig.dpi + 3
                legend.set_in_layout(False)
                legend.set_loc("upper right")
                legend.set_bbox_to_anchor(
                    (1.0, 0.0),
                    transform=offset_copy(
                        ax.transAxes, fig=fig, y=-gap, units="points"
                    ),
                )
        moved.append(ax)
    if moved:
        fig.draw_without_rendering()
    return moved


def _save_tiff(fig: Figure, path: Path, dpi: int) -> None:
    """Flattened RGB TIFF with LZW compression; journals reject alpha channels."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.02)
    buffer.seek(0)
    with Image.open(buffer) as image:
        image.convert("RGB").save(
            path, format="TIFF", compression="tiff_lzw", dpi=(dpi, dpi)
        )


def save_publication_figure(
    fig: Figure,
    name: str,
    directory: str | Path,
    formats: Sequence[str] | None = None,
    preview: bool = True,
) -> list[Path]:
    """Check size, clear legends off the data, and save the figure for the journal.

    ``formats`` defaults to the journal's submission formats (vector PDF);
    ``"tiff"`` adds a flattened raster at the journal's line-art resolution. A
    PNG preview at screen resolution is also written unless ``preview`` is
    False; it is for viewing only and is not a submission format.

    Raises
    ------
    ValueError
        If the figure is wider than the widest column or taller than the page,
        or a format is not accepted by the journal.
    """
    formats = tuple(formats or JOURNAL.submission_formats)
    rejected = sorted(set(formats) - set(JOURNAL.accepted_formats))
    if rejected:
        raise ValueError(
            f"{JOURNAL.name} does not accept {rejected}; use {JOURNAL.accepted_formats}."
        )
    moved = move_overlapping_legends(fig)
    if moved:
        logger.info("%s: moved %d legend(s) off the data", name, len(moved))
    renderer = _renderer(fig)
    width, height = (
        fig.get_tightbbox(renderer).width,
        fig.get_tightbbox(renderer).height,
    )
    widest = max(FIGURE_WIDTH.values())
    if width > widest + 0.05 or height > MAX_FIGURE_HEIGHT + 0.05:
        raise ValueError(
            f"{name}: {width:.2f} x {height:.2f} in exceeds {JOURNAL.name}'s "
            f"{widest:.2f} x {MAX_FIGURE_HEIGHT:.2f} in."
        )
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for fmt in formats:
        path = directory / f"{name}.{'tif' if fmt == 'tiff' else fmt}"
        if fmt == "tiff":
            _save_tiff(fig, path, JOURNAL.raster_dpi)
        else:
            fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
        paths.append(path)
    if preview:
        path = directory / f"{name}.png"
        fig.savefig(path, dpi=JOURNAL.preview_dpi, bbox_inches="tight", pad_inches=0.02)
        paths.append(path)
    return paths
