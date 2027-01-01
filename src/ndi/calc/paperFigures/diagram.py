"""The diagram of a processing pipeline.

MATLAB equivalents: ``+ndi/+calc/+paperFigures/`` triangleNode.m,
trianglePipeline.m
"""

# ruff: noqa: N803

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

__all__ = ["triangleNode", "trianglePipeline"]

CM = 1 / 2.54  # in inches


class triangleNode:  # noqa: N801
    """A node of a diagram: a triangle or rectangle with input and output lines.

    MATLAB equivalent: ndi.calc.paperFigures.triangleNode

    The node is drawn when it is made, and drawn again when one of the
    properties below is set.

    Args:
        width: The width.
        height: The height.
        numberOfInputs: The number of input lines.
        name: The title; a list of text has one line for each.
        titleLocation: ``'middle'``, ``'above'`` or ``'below'``.
        titleFontName: The font of the title.
        titleFontSize: Its size, in centimeters.
        show: Draw the node.
        shape: ``'triangle'`` or ``'rectangle'``.
        position: The x and y of the center.
        inputTerminalColor: The color of the input lines.
        outputTerminalColor: The color of the output line.
        fillColor: The color of the node. ``'none'``, for a new node, means
            light yellow for a triangle and light blue for a rectangle.
        chevron: ``'clockwise'`` or ``'counterclockwise'`` gives a rectangle a
            border with chevrons that point that way; ``'none'`` does not.
        chevronFlare: The width of that border.
        chevronSpacing: The distance between the chevrons.
        ax: The matplotlib axes to draw in. Default: the current axes.

    Attributes:
        inputPorts: The x and y where each input line meets the node, from
            the lowest to the highest, one row for each.
        outputPort: The x and y where the output line meets it.
        shapeHandle, chevronBorderHandle, chevronHandles, inputLines,
            outputLine, titleHandle: What is drawn; None or empty if it is not.

    Example:
        >>> node = triangleNode(name=["Select", "epoch"], position=(3, 0))
        >>> node.fillColor = "w"
    """

    _PROPERTIES = (
        "width",
        "height",
        "numberOfInputs",
        "name",
        "titleLocation",
        "titleFontName",
        "titleFontSize",
        "show",
        "shape",
        "position",
        "inputTerminalColor",
        "outputTerminalColor",
        "fillColor",
        "chevron",
        "chevronFlare",
        "chevronSpacing",
    )
    _CHOICES = {
        "titleLocation": ("middle", "above", "below"),
        "shape": ("triangle", "rectangle"),
        "chevron": ("none", "clockwise", "counterclockwise"),
    }

    def __init__(
        self,
        *,
        width: float = 3,
        height: float = 3,
        numberOfInputs: int = 2,
        name: str | Sequence[str] = "",
        titleLocation: str = "middle",
        titleFontName: str = "sans-serif",
        titleFontSize: float = 0.5,
        show: bool = True,
        shape: str = "triangle",
        position: Sequence[float] = (0, 0),
        inputTerminalColor: Any = (1, 0, 0),
        outputTerminalColor: Any = (0, 1, 0),
        fillColor: Any = "none",
        chevron: str = "none",
        chevronFlare: float = 0.2,
        chevronSpacing: float = 0.5,
        ax: Any = None,
    ):
        import matplotlib.pyplot as plt

        values = {name_: value for name_, value in locals().items() if name_ in self._PROPERTIES}
        for key, choices in self._CHOICES.items():
            if values[key] not in choices:
                raise ValueError(f"{key} must be one of {', '.join(choices)}.")
        if isinstance(fillColor, str) and fillColor == "none":
            values["fillColor"] = (1, 1, 0.9) if shape == "triangle" else (0.9, 0.9, 1)
        self.__dict__.update(values)
        self.axes = plt.gca() if ax is None else ax
        self.inputPorts = np.zeros((0, 2))
        self.outputPort = None
        self._forget()
        self._plot()

    def __setattr__(self, key: str, value: Any) -> None:
        object.__setattr__(self, key, value)
        if key in self._PROPERTIES:
            self._plot()

    def _forget(self) -> None:
        self.shapeHandle = self.chevronBorderHandle = self.titleHandle = None
        self.outputLine = self.chevronHandles = None
        self.inputLines: list[Any] = []

    @staticmethod
    def plot_hvh_line(
        start_point: Sequence[float],
        dest_node: triangleNode,
        input_index: int,
        color: Any,
        *,
        ax: Any = None,
    ) -> Any:
        """Connect a point to an input of a node: horizontal, vertical, horizontal.

        Args:
            start_point: The x and y of the point, such as an ``outputPort``.
            dest_node: The node.
            input_index: The number of the input, from 1, which is the lowest.
                The vertical part is further to the right for a higher one.
            color: The color of the line.
            ax: The axes to draw in. Default: those of the node.

        Returns:
            The line.
        """
        x0, y0 = start_point
        x1, y1 = dest_node.inputPorts[input_index - 1]
        x0, x1 = x0 + 0.1, x1 - 0.1
        n = dest_node.numberOfInputs
        fraction = 0.25 + 0.5 * (input_index - 1) / (n - 1) if n > 1 else 0.5
        middle = x0 + (x1 - x0) * fraction
        ax = dest_node.axes if ax is None else ax
        return ax.plot(
            [x0, middle, middle, x1], [y0, y0, y1, y1], color=color, linewidth=0.5, zorder=5
        )[0]

    def _plot(self) -> None:
        """Draw the node, in place of what was drawn before."""
        from matplotlib.patches import Polygon, Rectangle

        for artist in (
            self.shapeHandle,
            self.chevronBorderHandle,
            self.chevronHandles,
            self.titleHandle,
            self.outputLine,
            *self.inputLines,
        ):
            if artist is not None and artist.axes is not None:
                artist.remove()
        self._forget()
        if not self.show:
            return

        ax, w, h = self.axes, self.width, self.height
        x, y = self.position
        left, right, bottom = x - w / 2, x + w / 2, y - h / 2
        has_border = self.shape == "rectangle" and self.chevron != "none"
        style = {
            "facecolor": self.fillColor,
            "edgecolor": "none" if has_border else "k",
            "linewidth": 2,
            "zorder": 2,
        }
        if self.shape == "triangle":
            patch = Polygon([(left, bottom), (left, bottom + h), (right, y)], **style)
        else:
            patch = Rectangle((left, bottom), w, h, **style)
        self.shapeHandle = ax.add_patch(patch)
        if has_border:
            flare = self.chevronFlare
            self.chevronBorderHandle = ax.add_patch(
                Rectangle(
                    (left - flare, bottom - flare),
                    w + 2 * flare,
                    h + 2 * flare,
                    facecolor="w",
                    edgecolor="k",
                    linewidth=1,
                    zorder=1.5,
                )
            )
            self._draw_chevrons()

        n = self.numberOfInputs
        self.outputPort = np.array([right, y], dtype=float)
        self.inputPorts = np.column_stack(
            [np.full(n, left, dtype=float), np.linspace(bottom, bottom + h, n + 2)[1:-1]]
        )
        for px, py in self.inputPorts:
            self.inputLines += ax.plot(
                [px, px - w / 8], [py, py], color=self.inputTerminalColor, linewidth=2
            )
        (self.outputLine,) = ax.plot(
            [right, right + w / 8], [y, y], color=self.outputTerminalColor, linewidth=2
        )
        title_x = x - w / 6 if self.titleLocation == "middle" and self.shape == "triangle" else x
        title_y = {"middle": y, "above": y + 0.7 * h, "below": y - 0.7 * h}[self.titleLocation]
        self.titleHandle = ax.text(
            title_x,
            title_y,
            self.name if isinstance(self.name, str) else "\n".join(self.name),
            fontname=self.titleFontName,
            fontsize=self.titleFontSize * CM * 72,
            horizontalalignment="center",
            verticalalignment="center",
            parse_math=False,
            zorder=4,
        )

    def _draw_chevrons(self) -> None:
        """Draw the chevrons on each side of the border."""
        flare, spacing = self.chevronFlare, self.chevronSpacing
        half_w, half_h = self.width / 2 + flare, self.height / 2 + flare
        size = flare / 2
        down = np.array([[-size, 0, size], [size, 0, size]])

        def along(half: float) -> np.ndarray:
            n = int(np.floor((2 * half - 2 * spacing) / spacing + 1e-9)) + 1
            return -half + spacing * np.arange(1, n + 1)

        def turned(quarters: int) -> np.ndarray:
            """DOWN, turned counterclockwise."""
            cos, sin = ((1, 0), (0, 1), (-1, 0), (0, -1))[quarters % 4]
            return np.array([[cos, -sin], [sin, cos]]) @ down

        # quarters is for the top; the other sides follow from it
        quarters = 1 if self.chevron == "clockwise" else 3
        pieces = []
        for side, half in enumerate((half_w, half_h, half_w, half_h)):  # top, right, bottom, left
            shape = turned(quarters - side)
            for along_side in along(half):
                center = (
                    (along_side, half_h - size),
                    (half_w - size, along_side),
                    (along_side, -half_h + size),
                    (-half_w + size, along_side),
                )[side]
                pieces += [shape + np.reshape(center, (2, 1)), np.full((2, 1), np.nan)]
        if pieces:
            xs, ys = np.hstack(pieces) + np.reshape(self.position, (2, 1))
            (self.chevronHandles,) = self.axes.plot(xs, ys, "k-", linewidth=0.5, zorder=3)


def trianglePipeline(  # noqa: N802
    *,
    columnSpacing: float = 3,
    rowSpacing: float = 2,
    nodeWidth: float = 0.5,
    labelFontSize: float = 0.25,
    connectionColor: Any = (0, 0, 1),
    inputTerminalColor: Any = (1, 0, 0),
    outputTerminalColor: Any = (0, 1, 0),
) -> tuple[Any, list[triangleNode]]:
    """Draw the processing pipeline of the paper, from recorded spikes to plots and statistics.

    MATLAB equivalent: ndi.calc.paperFigures.trianglePipeline

    Args:
        columnSpacing: The horizontal distance between the centers of nodes,
            in centimeters, as all that follow.
        rowSpacing: The vertical distance between them.
        nodeWidth: A third of the width of the nodes.
        labelFontSize: The size of the titles of the nodes.
        connectionColor: The color of the lines between nodes.
        inputTerminalColor: The color of the input lines.
        outputTerminalColor: The color of the output lines.

    Returns:
        ``(fig, nodes)``: the figure, which is as large as the diagram needs,
        and the 17 nodes (:class:`triangleNode`), in the order in which they
        are drawn.
    """
    import matplotlib.pyplot as plt

    fig = plt.figure()
    ax = fig.add_axes((0.1, 0.1, 0.8, 0.8))
    nodes: list[triangleNode] = []

    def add(
        name: str | Sequence[str], column: float, row: float, inputs: int, **options: Any
    ) -> triangleNode:
        data = options.get("shape") == "rectangle"
        node = triangleNode(
            name=name,
            position=(column * columnSpacing, -row * rowSpacing),
            numberOfInputs=inputs,
            width=3 * nodeWidth,
            height=(2 if data else 3) * nodeWidth,
            titleFontSize=labelFontSize,
            inputTerminalColor=inputTerminalColor,
            outputTerminalColor=outputTerminalColor,
            ax=ax,
            **options,
        )
        nodes.append(node)
        return node

    def connect(source: triangleNode, destination: triangleNode, number: int) -> None:
        triangleNode.plot_hvh_line(source.outputPort, destination, number, connectionColor)

    data = {"shape": "rectangle"}
    chosen = {"shape": "rectangle", "chevron": "counterclockwise"}
    spikes = add("spikes", 0, 0, 0, **data)
    select_neurons = add(["Select", "neurons"], 1, 0, 2)
    select_epoch = add(["Select", "epoch"], 2, 0, 2)
    index = add("index_12345", 0, 1, 2, **chosen)
    epoch = add("epoch_xyz", 1, 1, 2, **chosen)
    stimulator = add("stimulator", 0, 2, 2, **data)
    select_stimuli = add(["Select", "epoch"], 1, 2, 2)
    connect(spikes, select_neurons, 1)
    connect(select_neurons, select_epoch, 1)
    connect(index, select_neurons, 2)
    connect(epoch, select_epoch, 2)
    connect(epoch, select_stimuli, 2)
    connect(stimulator, select_stimuli, 1)

    for number, row in ((1, 3), (2, 5)):
        sort = add(["Sort", "stimuli"], 2, row, 1)
        connect(select_stimuli, sort, 1)
        responses = add(["Stimulus", "Responses"], 3, row, 2)
        connect(select_epoch, responses, 1)
        connect(sort, responses, 2)
        fit = add([f"Prop {number}", "Fit"], 4, row, 1)
        connect(responses, fit, 1)
        connect(fit, add("Plot", 5, row - 0.5, 1), 1)
        connect(fit, add("Stats", 5, row + 0.5, 1), 1)

    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.autoscale_view()
    size = [abs(np.diff(limits)[0]) * CM / 0.8 for limits in (ax.get_xlim(), ax.get_ylim())]
    fig.set_size_inches(*size)
    return fig, nodes
