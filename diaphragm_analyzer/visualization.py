"""
Visualization for flexible diaphragm analysis results.

Produces matplotlib figures suitable for Jupyter notebook display and
base64 embedding in HTML reports.

Conventions:
  - Shear diagrams: positive shear above the baseline (structural convention)
  - Moment diagrams: positive moment plotted downward (tension side for beams)
  - All diagrams use a clean, engineering-report style
"""
from __future__ import annotations

from typing import List, Optional

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from .analysis import SubDiaphragmResult
from .geometry import Diaphragm
from .shear_walls import ShearWallSchedule


# ---------------------------------------------------------------------------
# Style constants
# ---------------------------------------------------------------------------
FILL_ALPHA = 0.25
WALL_COLOR = "#2c5f8a"
SHEAR_COLOR = "#1f77b4"
MOMENT_COLOR = "#d62728"
UNIT_SHEAR_COLOR = "#2ca02c"
DIAPHRAGM_FILL = "#e8f4f8"
DIAPHRAGM_EDGE = "#2c5f8a"


def _annotate_max(ax: plt.Axes, x: np.ndarray, y: np.ndarray,
                  label_fmt: str = "{:.2f}", unit: str = "") -> None:
    """Annotate the point with maximum absolute value on an axes."""
    idx = int(np.argmax(np.abs(y)))
    x_max, y_max = x[idx], y[idx]
    ax.annotate(
        f"{label_fmt.format(y_max)} {unit}",
        xy=(x_max, y_max),
        xytext=(x_max, y_max * 1.15 if y_max != 0 else 0.1),
        ha="center",
        fontsize=8,
        color="black",
        arrowprops=dict(arrowstyle="->", color="gray", lw=0.8),
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="gray", lw=0.5),
    )


def plot_diaphragm_geometry(
    diaphragm: Diaphragm,
    ax: Optional[plt.Axes] = None,
    show_labels: bool = True,
) -> plt.Figure:
    """
    Draw a plan-view schematic of the diaphragm.

    Shows sub-diaphragm outlines, shear wall locations, dimensions,
    and re-entrant corner markers.

    Parameters
    ----------
    diaphragm : Diaphragm
    ax : optional existing Axes to draw on
    show_labels : bool  If True, annotate sub-diaphragm labels and dimensions.

    Returns
    -------
    matplotlib Figure
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 5))
    else:
        fig = ax.figure

    for sub in diaphragm.sub_diaphragms:
        rect = patches.Rectangle(
            (sub.origin_x, sub.origin_y),
            sub.span,
            sub.depth,
            linewidth=1.5,
            edgecolor=DIAPHRAGM_EDGE,
            facecolor=DIAPHRAGM_FILL,
        )
        ax.add_patch(rect)

        if show_labels:
            cx = sub.origin_x + sub.span / 2
            cy = sub.origin_y + sub.depth / 2
            ax.text(
                cx, cy, sub.label,
                ha="center", va="center",
                fontsize=8, color="#1a3a50", fontweight="bold",
            )
            # Span dimension annotation
            ax.annotate(
                "", xy=(sub.origin_x + sub.span, sub.origin_y - 2),
                xytext=(sub.origin_x, sub.origin_y - 2),
                arrowprops=dict(arrowstyle="<->", color="gray", lw=1),
            )
            ax.text(
                cx, sub.origin_y - 3.5, f"{sub.span:.0f} ft",
                ha="center", va="top", fontsize=7, color="gray",
            )

        # Draw shear walls as thick vertical lines
        for wall in sub.walls:
            y0, y1 = sub.origin_y, sub.origin_y + sub.depth
            ax.plot(
                [wall.position, wall.position], [y0, y1],
                color=WALL_COLOR, linewidth=4, solid_capstyle="butt",
            )
            if show_labels:
                ax.text(
                    wall.position, sub.origin_y - 5, wall.label,
                    ha="center", va="top", fontsize=7,
                    color=WALL_COLOR, rotation=30,
                )

        # Mark re-entrant corner with an X
        if sub.reentrant_corner_dimension > 0:
            corner_x = sub.origin_x + sub.reentrant_corner_dimension
            corner_y = sub.origin_y + sub.depth
            ax.plot(corner_x, corner_y, "rx", markersize=12, markeredgewidth=2)
            ax.text(
                corner_x + 0.5, corner_y + 0.5,
                f"Re-entrant\na={sub.reentrant_corner_dimension:.0f} ft",
                fontsize=7, color="red",
            )

    # Load arrow annotation
    all_x = [s.origin_x + s.span / 2 for s in diaphragm.sub_diaphragms]
    all_y = [s.origin_y + s.depth + 2 for s in diaphragm.sub_diaphragms]
    mid_y = max(all_y) + 2
    mid_x = np.mean([s.origin_x for s in diaphragm.sub_diaphragms])
    ax.annotate(
        "Lateral Load →",
        xy=(mid_x + 5, mid_y),
        xytext=(mid_x, mid_y),
        fontsize=9,
        color="darkred",
        arrowprops=dict(arrowstyle="->", color="darkred", lw=1.5),
    )

    ax.set_aspect("equal")
    ax.autoscale()
    ax.set_xlabel("Span (ft)", fontsize=9)
    ax.set_ylabel("Depth (ft)", fontsize=9)
    ax.set_title(f"Diaphragm Plan: {diaphragm.label}", fontsize=10, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.tick_params(labelsize=8)

    return fig


def plot_shear_diagram(
    result: SubDiaphragmResult,
    ax: Optional[plt.Axes] = None,
    highlight_max: bool = True,
) -> plt.Figure:
    """
    Plot V(x) for one sub-diaphragm.

    Parameters
    ----------
    result : SubDiaphragmResult
    ax : optional existing Axes
    highlight_max : bool  Annotate peak shear values.

    Returns
    -------
    matplotlib Figure
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 3))
    else:
        fig = ax.figure

    x, V = result.x_array, result.V_array
    ax.plot(x, V, color=SHEAR_COLOR, linewidth=2)
    ax.fill_between(x, 0, V, where=(V >= 0), alpha=FILL_ALPHA, color=SHEAR_COLOR)
    ax.fill_between(x, 0, V, where=(V < 0), alpha=FILL_ALPHA, color=SHEAR_COLOR)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")

    if highlight_max:
        _annotate_max(ax, x, V, label_fmt="{:.2f}", unit="kips")

    ax.set_xlabel("Position (ft)", fontsize=8)
    ax.set_ylabel("Shear (kips)", fontsize=8)
    ax.set_title(f"Shear Diagram\n{result.label}", fontsize=8, fontweight="bold")
    ax.tick_params(labelsize=7)
    ax.grid(True, linestyle="--", alpha=0.3)

    return fig


def plot_moment_diagram(
    result: SubDiaphragmResult,
    ax: Optional[plt.Axes] = None,
    highlight_max: bool = True,
) -> plt.Figure:
    """
    Plot M(x) for one sub-diaphragm.

    Positive moment plotted below the zero line (tension-side convention).

    Parameters
    ----------
    result : SubDiaphragmResult
    ax : optional existing Axes
    highlight_max : bool  Annotate peak moment.

    Returns
    -------
    matplotlib Figure
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 3))
    else:
        fig = ax.figure

    x, M = result.x_array, result.M_array
    ax.plot(x, M, color=MOMENT_COLOR, linewidth=2)
    ax.fill_between(x, 0, M, alpha=FILL_ALPHA, color=MOMENT_COLOR)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")

    if highlight_max:
        _annotate_max(ax, x, M, label_fmt="{:.2f}", unit="kip-ft")

    ax.set_xlabel("Position (ft)", fontsize=8)
    ax.set_ylabel("Moment (kip-ft)", fontsize=8)
    ax.set_title(f"Moment Diagram\n{result.label}", fontsize=8, fontweight="bold")
    ax.tick_params(labelsize=7)
    ax.grid(True, linestyle="--", alpha=0.3)

    return fig


def plot_unit_shear_diagram(
    result: SubDiaphragmResult,
    ax: Optional[plt.Axes] = None,
) -> plt.Figure:
    """
    Plot v(x) = V(x)/b across the span.

    Parameters
    ----------
    result : SubDiaphragmResult
    ax : optional existing Axes

    Returns
    -------
    matplotlib Figure
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 3))
    else:
        fig = ax.figure

    x, v = result.x_array, result.v_array
    ax.plot(x, v * 1000, color=UNIT_SHEAR_COLOR, linewidth=2)  # convert to plf
    ax.fill_between(x, 0, v * 1000, where=(v >= 0), alpha=FILL_ALPHA, color=UNIT_SHEAR_COLOR)
    ax.fill_between(x, 0, v * 1000, where=(v < 0), alpha=FILL_ALPHA, color=UNIT_SHEAR_COLOR)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")

    _annotate_max(ax, x, v * 1000, label_fmt="{:.0f}", unit="plf")

    ax.set_xlabel("Position (ft)", fontsize=8)
    ax.set_ylabel("Unit Shear (plf)", fontsize=8)
    ax.set_title(f"Unit Shear v(x)\n{result.label}", fontsize=8, fontweight="bold")
    ax.tick_params(labelsize=7)
    ax.grid(True, linestyle="--", alpha=0.3)

    return fig


def plot_all_results(
    results: List[SubDiaphragmResult],
    diaphragm: Diaphragm,
) -> plt.Figure:
    """
    Compose a multi-panel figure for the full analysis.

    Layout:
      Row 0: Plan-view geometry (full width)
      Rows 1..N: [Shear | Moment | Unit Shear] for each sub-diaphragm

    Parameters
    ----------
    results : List[SubDiaphragmResult]
    diaphragm : Diaphragm

    Returns
    -------
    matplotlib Figure
    """
    n = len(results)
    n_rows = 1 + n
    fig = plt.figure(figsize=(14, 4 + 3 * n))
    import matplotlib.gridspec as gridspec
    gs = gridspec.GridSpec(n_rows, 3, figure=fig, hspace=0.55, wspace=0.4)

    # Row 0: plan view geometry
    ax_plan = fig.add_subplot(gs[0, :])
    plot_diaphragm_geometry(diaphragm, ax=ax_plan)

    # Rows 1..N: diagrams per sub
    for i, result in enumerate(results):
        ax_v = fig.add_subplot(gs[i + 1, 0])
        ax_m = fig.add_subplot(gs[i + 1, 1])
        ax_u = fig.add_subplot(gs[i + 1, 2])
        plot_shear_diagram(result, ax=ax_v)
        plot_moment_diagram(result, ax=ax_m)
        plot_unit_shear_diagram(result, ax=ax_u)

    fig.suptitle(
        f"Flexible Diaphragm Analysis — {diaphragm.label}",
        fontsize=12, fontweight="bold", y=1.01,
    )
    return fig


def plot_wall_load_bar_chart(
    schedule: ShearWallSchedule,
    ax: Optional[plt.Axes] = None,
) -> plt.Figure:
    """
    Horizontal bar chart of total lateral load per shear wall.

    Parameters
    ----------
    schedule : ShearWallSchedule
    ax : optional existing Axes

    Returns
    -------
    matplotlib Figure
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 3))
    else:
        fig = ax.figure

    labels = list(schedule.wall_loads.keys())
    values = [schedule.wall_loads[k] for k in labels]

    colors = plt.cm.Blues(np.linspace(0.4, 0.8, len(labels)))
    bars = ax.barh(labels, values, color=colors)

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_width() + max(values) * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f} kips",
            va="center", fontsize=8,
        )

    ax.set_xlabel("Total Lateral Load (kips)", fontsize=9)
    ax.set_title("Shear Wall Load Distribution", fontsize=10, fontweight="bold")
    ax.tick_params(labelsize=8)
    ax.grid(True, axis="x", linestyle="--", alpha=0.4)

    return fig
