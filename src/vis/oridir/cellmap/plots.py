"""Field plots and histograms of orientation / direction selectivity.

MATLAB equivalents: ``+vis/+oridir/+cellmap/`` plotField.m, plotSymbols.m,
drawBarsAndArrows.m, angleColors.m, cumulativeHistogram.m

Drawing is done with matplotlib. Image coordinates are MATLAB's: x is the
column, y is the row, y increases downward, and the centre of the first pixel
is (1, 1) -- the coordinates in which NDI stores the positions of cells (see
``ndi.fun.plot.fieldImage``).
"""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
import pandas as pd

from .tables import fieldData

__all__ = [
    "angleColors",
    "cumulativeHistogram",
    "drawBarsAndArrows",
    "plotField",
    "plotSymbols",
]

ColorBy = Literal["direction", "orientation", "depth", "none"]


def _hsv(n: int) -> np.ndarray:
    """MATLAB's hsv(n): n fully saturated colors around the hue circle."""
    from matplotlib.colors import hsv_to_rgb

    h = np.arange(n) / n
    return hsv_to_rgb(np.column_stack([h, np.ones(n), np.ones(n)]))


def angleColors(  # noqa: N802
    angles: Any,
    period: float = 360,
    *,
    NumColors: int = 256,  # noqa: N803
    ColorMap: np.ndarray | None = None,  # noqa: N803
) -> tuple[np.ndarray, np.ndarray]:
    """Colors for angles, from a circular color map.

    Returns ``(colors, cmap)``: one RGB row per angle in ``angles``, taken
    from a color map that repeats every ``period`` degrees (360 for
    directions, 180 for orientations), and the color map used. NaN angles are
    black.

    Args:
        angles: Angles in degrees.
        period: The period of the color map, in degrees.
        NumColors: The number of colors of the default map.
        ColorMap: An ``(n, 3)`` color map to use instead of the default
            (MATLAB's ``hsv``).

    MATLAB equivalent: vis.oridir.cellmap.angleColors
    """
    if period <= 0:
        raise ValueError("period must be positive.")
    angles = np.asarray(angles, dtype=float).reshape(-1)
    cmap = _hsv(int(NumColors)) if ColorMap is None else np.asarray(ColorMap, dtype=float)
    n = cmap.shape[0]
    colors = np.zeros((angles.size, 3))
    good = ~np.isnan(angles)
    index = np.minimum(np.floor(np.mod(angles[good], period) / period * n).astype(int), n - 1)
    colors[good] = cmap[index]
    return colors, cmap


def drawBarsAndArrows(  # noqa: N802
    ax: Any,
    x: Any,
    y: Any,
    directionAngle: Any,  # noqa: N803
    hasArrow: Any,  # noqa: N803
    colors: Any,
    *,
    SymbolSize: float = 12,  # noqa: N803
    ArrowLength: Any = None,  # noqa: N803
    LineWidth: float = 1.5,  # noqa: N803
) -> list[Any]:
    """Draw a bar at each cell's preferred orientation and an arrow for its direction.

    For each cell at (``x``, ``y``), draws a bar of half-length
    ``SymbolSize`` along its preferred orientation -- at right angles to its
    preferred direction of motion ``directionAngle`` -- and, where
    ``hasArrow`` is true, an arrow from the centre toward the preferred
    direction. Angles are compass degrees in the image: 0 is up, 90 is right.
    Cells with a NaN position or angle are skipped.

    Args:
        ax: A matplotlib Axes whose y axis increases downward.
        x, y: The centres of the cells.
        directionAngle: The preferred direction of each cell, in degrees.
        hasArrow: Whether each cell gets an arrow.
        colors: One RGB row per cell.
        SymbolSize: The half-length of the bars, in pixels.
        ArrowLength: The length of the arrows: a scalar or one per cell.
            Default: ``SymbolSize``.
        LineWidth: The width of the lines.

    Returns:
        The list of matplotlib lines drawn: a bar per cell, followed by its
        arrow if it has one.

    MATLAB equivalent: vis.oridir.cellmap.drawBarsAndArrows
    """
    if SymbolSize <= 0 or LineWidth <= 0:
        raise ValueError("SymbolSize and LineWidth must be positive.")
    x = np.asarray(x, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    angle = np.asarray(directionAngle, dtype=float).reshape(-1)
    has_arrow = np.asarray(hasArrow, dtype=bool).reshape(-1)
    colors = np.asarray(colors, dtype=float).reshape(-1, 3)
    n = x.size
    if ArrowLength is None:
        arrow_length = np.full(n, float(SymbolSize))
    else:
        arrow_length = np.asarray(ArrowLength, dtype=float).reshape(-1)
        if arrow_length.size == 1:
            arrow_length = np.repeat(arrow_length, n)

    L = float(SymbolSize)  # noqa: N806
    head_length = 0.4  # as a fraction of the arrow
    head_angle = math.radians(25)
    h: list[Any] = []
    for i in range(n):
        if np.isnan(x[i]) or np.isnan(y[i]) or np.isnan(angle[i]):
            continue
        a = math.radians(angle[i])
        u = np.array([math.sin(a), -math.cos(a)])  # direction of motion, in image coordinates
        v = np.array([math.cos(a), math.sin(a)])  # along the bar
        (bar,) = ax.plot(
            x[i] + L * v[0] * np.array([-1, 1]),
            y[i] + L * v[1] * np.array([-1, 1]),
            "-",
            color=colors[i],
            linewidth=LineWidth,
        )
        h.append(bar)
        if has_arrow[i]:
            tip = np.array([x[i], y[i]]) + arrow_length[i] * u
            back = math.pi + math.atan2(u[1], u[0])
            b1 = tip + head_length * arrow_length[i] * np.array(
                [math.cos(back + head_angle), math.sin(back + head_angle)]
            )
            b2 = tip + head_length * arrow_length[i] * np.array(
                [math.cos(back - head_angle), math.sin(back - head_angle)]
            )
            (arrow,) = ax.plot(
                [x[i], tip[0], np.nan, b1[0], tip[0], b2[0]],
                [y[i], tip[1], np.nan, b1[1], tip[1], b2[1]],
                "-",
                color=colors[i],
                linewidth=LineWidth,
            )
            h.append(arrow)
    return h


def plotSymbols(  # noqa: N802
    ax: Any,
    T: pd.DataFrame,  # noqa: N803
    *,
    PThreshold: float = 0.05,  # noqa: N803
    DirectionIndexThreshold: float = 0.5,  # noqa: N803
    ScaleArrowByIndex: bool = False,  # noqa: N803
    ColorBy: ColorBy = "direction",  # noqa: N803
    OrientationColor: tuple[float, float, float] = (0.7, 0.7, 0.7),  # noqa: N803
    DirectionColor: tuple[float, float, float] = (1, 1, 0),  # noqa: N803
    SymbolSize: float = 12,  # noqa: N803
    LineWidth: float = 1.5,  # noqa: N803
    ShowColorbar: bool = True,  # noqa: N803
) -> tuple[pd.DataFrame, Any]:
    """Draw the orientation bars and direction arrows of a table of cells.

    ``T`` needs the columns ``'x'``, ``'y'``, ``'directionPreference'``,
    ``'directionIndex'`` and ``'visualResponseP'`` (and ``'depth'`` for
    ``ColorBy="depth"``). A cell is plotted if it is visually responsive
    (``visualResponseP <= PThreshold``) and has a position and a preferred
    direction; it gets an arrow if its direction index is at least
    ``DirectionIndexThreshold``.

    Returns ``(T, colorbar)``: a copy of ``T`` with the boolean columns
    ``'plotted'`` and ``'hasArrow'`` added, and the matplotlib colorbar (or
    None).

    Args:
        ax: A matplotlib Axes.
        T: The table of cells.
        PThreshold: The largest p value of a visually responsive cell.
        DirectionIndexThreshold: The smallest direction index that gets an
            arrow.
        ScaleArrowByIndex: Make each arrow's length proportional to the
            direction index (clipped to 0..1).
        ColorBy: ``"direction"`` colors the cells with arrows by preferred
            direction; ``"orientation"`` colors every cell by preferred
            direction modulo 180; ``"depth"`` colors by depth; ``"none"``
            uses the two fixed colors.
        OrientationColor: The color of cells without an arrow.
        DirectionColor: The color of cells with an arrow, for
            ``ColorBy="none"``.
        SymbolSize: The half-length of the bars, in pixels.
        LineWidth: The width of the lines.
        ShowColorbar: Add a color bar when the colors mean something.

    MATLAB equivalent: vis.oridir.cellmap.plotSymbols

    Python-specific Notes:
        The depth color map is matplotlib's ``viridis``; MATLAB's is
        ``parula``, which matplotlib does not have.
    """
    if ColorBy not in ("direction", "orientation", "depth", "none"):
        raise ValueError('ColorBy must be "direction", "orientation", "depth" or "none".')
    T = T.copy()  # noqa: N806
    direction = np.asarray(T["directionPreference"], dtype=float)
    plotted = (
        (np.asarray(T["visualResponseP"], dtype=float) <= PThreshold)
        & ~np.isnan(direction)
        & ~np.isnan(np.asarray(T["x"], dtype=float))
    )
    has_arrow = plotted & (np.asarray(T["directionIndex"], dtype=float) >= DirectionIndexThreshold)
    T["plotted"] = plotted
    T["hasArrow"] = has_arrow

    P = T.loc[plotted]  # noqa: N806
    p_dir = np.asarray(P["directionPreference"], dtype=float)
    p_arrow = np.asarray(P["hasArrow"], dtype=bool)
    colors = np.tile(np.asarray(OrientationColor, dtype=float), (len(P), 1))
    cmap = None
    colorbar_label = ""
    color_limits = (0.0, 1.0)
    if ColorBy == "direction":
        c, cmap = angleColors(p_dir, 360)
        colors[p_arrow] = c[p_arrow]
        colorbar_label = "Preferred direction (compass degrees)"
        color_limits = (0.0, 360.0)
    elif ColorBy == "orientation":
        colors, cmap = angleColors(p_dir, 180)
        colorbar_label = "Preferred direction modulo 180 (compass degrees)"
        color_limits = (0.0, 180.0)
    elif ColorBy == "depth":
        depth = np.asarray(P["depth"], dtype=float)
        known = ~np.isnan(depth)
        if known.any():
            import matplotlib

            cmap = matplotlib.colormaps["viridis"](np.linspace(0, 1, 256))[:, :3]
            lo, hi = float(depth[known].min()), float(depth[known].max())
            if hi <= lo:
                hi = lo + 1
            color_limits = (lo, hi)
            index = np.floor(255 * (depth[known] - lo) / (hi - lo) + 0.5).astype(int)
            colors[known] = cmap[index]
            colorbar_label = "Depth"
    else:  # "none"
        colors[p_arrow] = np.asarray(DirectionColor, dtype=float)

    arrow_length = np.full(len(P), float(SymbolSize))
    if ScaleArrowByIndex:
        arrow_length = SymbolSize * np.clip(np.asarray(P["directionIndex"], dtype=float), 0, 1)
    drawBarsAndArrows(
        ax,
        P["x"],
        P["y"],
        p_dir,
        p_arrow,
        colors,
        SymbolSize=SymbolSize,
        ArrowLength=arrow_length,
        LineWidth=LineWidth,
    )

    colorbar = None
    if cmap is not None and ShowColorbar:
        from matplotlib.cm import ScalarMappable
        from matplotlib.colors import ListedColormap, Normalize

        mappable = ScalarMappable(
            norm=Normalize(vmin=color_limits[0], vmax=color_limits[1]), cmap=ListedColormap(cmap)
        )
        colorbar = ax.figure.colorbar(mappable, ax=ax)
        if ColorBy != "depth":
            colorbar.set_ticks(np.linspace(color_limits[0], color_limits[1], 5))
        colorbar.set_label(colorbar_label)
    return T, colorbar


def plotField(  # noqa: N802
    S: Any,  # noqa: N803
    *,
    Epoch: str = "",  # noqa: N803
    ProbeReference: float | None = None,  # noqa: N803
    ImageEpoch: str = "",  # noqa: N803
    NumFrames: int = 50,  # noqa: N803
    Channel: int = 1,  # noqa: N803
    PThreshold: float = 0.05,  # noqa: N803
    DirectionIndexThreshold: float = 0.5,  # noqa: N803
    ScaleArrowByIndex: bool = False,  # noqa: N803
    ColorBy: ColorBy = "direction",  # noqa: N803
    OrientationColor: tuple[float, float, float] = (0.7, 0.7, 0.7),  # noqa: N803
    DirectionColor: tuple[float, float, float] = (1, 1, 0),  # noqa: N803
    SymbolSize: float = 12,  # noqa: N803
    LineWidth: float = 1.5,  # noqa: N803
    ShowOutlines: bool = False,  # noqa: N803
    ImageRange: tuple[float, float] = (1, 99.5),  # noqa: N803
) -> tuple[Any, pd.DataFrame, np.ndarray]:
    """Plot the orientation and direction preferences of the cells of an imaging field.

    Shows a reference image of one two-photon imaging field of the ndi
    session ``S`` (the mean of the first frames of the recording) and, on
    each visually responsive cell, a bar at its preferred orientation. Cells
    with a direction index of at least ``DirectionIndexThreshold`` also get
    an arrow that points in the preferred direction. Angles are as stored:
    for the Li et al. (2008) dataset, compass degrees relative to the animal
    (0 is up).

    Returns ``(fig, T, im)``: the matplotlib figure, the table of cells
    behind the plot (see :func:`vis.oridir.cellmap.fieldData`, with the
    columns ``'plotted'`` and ``'hasArrow'`` added), and the reference image.

    Args:
        S: The ndi session.
        Epoch: The recording whose fits are shown, e.g. ``'t00004'``.
        ProbeReference: Only consider the imaging probe with this reference
            number.
        ImageEpoch: The recording the reference image is read from. Default:
            the recording of the fits.
        NumFrames: The number of frames averaged for the reference image.
        Channel: The channel of the reference image, counted from 1.
        ShowOutlines: Also draw the outline of each cell.
        ImageRange: The percentiles of the image shown as black and white.

    The other options are those of :func:`plotSymbols`.

    MATLAB equivalent: vis.oridir.cellmap.plotField
    """
    import matplotlib.pyplot as plt
    from ndi.fun.data import meanImage
    from ndi.fun.plot import fieldImage, roiOutlines
    from ndi.fun.session import name as session_name

    T, probe, epoch = fieldData(S, Epoch=Epoch, ProbeReference=ProbeReference)  # noqa: N806

    image_epoch = ImageEpoch or epoch
    im = meanImage(probe, image_epoch, NumFrames=NumFrames, Channel=Channel)

    fig, ax = plt.subplots()
    fieldImage(ax, im, ImageRange=ImageRange)
    if ShowOutlines:
        roiOutlines(ax, T["verticesX"], T["verticesY"])
    T, _ = plotSymbols(  # noqa: N806
        ax,
        T,
        PThreshold=PThreshold,
        DirectionIndexThreshold=DirectionIndexThreshold,
        ScaleArrowByIndex=ScaleArrowByIndex,
        ColorBy=ColorBy,
        OrientationColor=OrientationColor,
        DirectionColor=DirectionColor,
        SymbolSize=SymbolSize,
        LineWidth=LineWidth,
    )
    ax.set_title(
        f"{session_name(S)}, {probe.name} | {probe.reference}, {epoch}: "
        f"{int(T['plotted'].sum())} of {len(T)} cells (p <= {PThreshold:g}), "
        f"{int(T['hasArrow'].sum())} with arrows (DI >= {DirectionIndexThreshold:g})",
        fontsize="small",
    )
    return fig, T, im


def cumulativeHistogram(  # noqa: N802
    ax: Any,
    values: Any,
    names: Any,
    *,
    XLabel: str = "",  # noqa: N803
    XLim: tuple[float, float] = (0, 1),  # noqa: N803
    LineWidth: float = 1.5,  # noqa: N803
) -> list[Any]:
    """Plot cumulative histograms of several groups of values.

    For each group, the curve shows the fraction of values at or below x.
    Values are clipped to ``XLim``; NaN values are left out, and a group with
    no values is skipped. The legend gives the number of values of each
    group.

    Args:
        ax: A matplotlib Axes.
        values: A sequence with one array of values per group.
        names: The name of each group.
        XLabel: The label of the x axis.
        XLim: The limits of the x axis.
        LineWidth: The width of the lines.

    Returns:
        The list of matplotlib lines, one per group drawn.

    MATLAB equivalent: vis.oridir.cellmap.cumulativeHistogram
    """
    if LineWidth <= 0:
        raise ValueError("LineWidth must be positive.")
    names = [names] if isinstance(names, str) else list(names)
    h: list[Any] = []
    labels: list[str] = []
    for g, group in enumerate(values):
        v = np.asarray(group, dtype=float).reshape(-1)
        v = np.sort(v[~np.isnan(v)])
        if v.size == 0:
            continue
        v = np.clip(v, XLim[0], XLim[1])
        f = np.arange(1, v.size + 1) / v.size
        (line,) = ax.step(
            np.concatenate([[XLim[0]], v, [XLim[1]]]),
            np.concatenate([[0], f, [1]]),
            where="post",
            linewidth=LineWidth,
        )
        h.append(line)
        labels.append(f"{names[g]} (n={v.size})")
    ax.set_xlim(XLim)
    ax.set_ylim(0, 1)
    ax.set_xlabel(XLabel)
    ax.set_ylabel("Fraction of cells")
    if h:
        ax.legend(h, labels, loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return h
