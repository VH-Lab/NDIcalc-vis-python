"""Plot the results of the calculators paper, stored or calculated again.

MATLAB equivalents: ``+ndi/+calc/+paperFigures/`` plotGrid.m, plotResults.m,
recomputeResults.m
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ndi.document import ndi_document
from ndi.query import ndi_query

from .dataset import _of_elements, exampleCells, findElements, lastHartley, openDataset

__all__ = ["plotGrid", "plotResults", "recomputeResults"]

GRID = (  # drawn in windows of 4 x 4 plots
    ("oridir_tuning", "oridirtuning_calc"),
    ("contrast_tuning", "contrasttuning_calc"),
    ("contrast_sensitivity", "contrastsensitivity_calc"),
    ("spatial_frequency_tuning", "spatial_frequency_tuning_calc"),
    ("temporal_frequency_tuning", "temporal_frequency_tuning_calc"),
)
WINDOWS = (("speed_tuning", "speedtuning_calc"), ("hartley", "hartley_calc"))  # one for each plot


def _calculator(name: str, S: Any, **options: Any) -> Any:  # noqa: N803
    from ndi.calc import vis

    return getattr(vis, name)(S, **options)


def _set_name(fig: Any, name: str) -> None:
    fig.set_label(name)
    if fig.canvas.manager is not None:
        fig.canvas.manager.set_window_title(name)


def plotGrid(  # noqa: N802
    c: Any, docs: Sequence[ndi_document], rows: int, cols: int, name: str = ""
) -> list[Any]:
    """Plot documents of a calculator in windows of ROWS x COLS axes.

    MATLAB equivalent: ndi.calc.paperFigures.plotGrid

    Args:
        c: The calculator. Its ``plot`` must draw in the current axes.
        docs: The documents, one for each axes.
        rows: The number of rows of axes in each window.
        cols: The number of columns.
        name: The name of the windows.

    Returns:
        The figures; none if there are no documents.
    """
    import matplotlib.pyplot as plt
    from vlt.plot.supersubplot import supersubplot

    if not docs:
        return []
    fig = plt.figure()
    for i, doc in enumerate(docs, 1):
        plt.sca(supersubplot(fig, rows, cols, i))
        c.plot(doc)
    figures = list(fig._supersubplot_figures.values())
    if name:
        for f in figures:
            _set_name(f, name)
    return figures


def plotResults(  # noqa: N802
    D: Any = None,  # noqa: N803
    *,
    doOridir: bool = True,  # noqa: N803
    doContrast: bool = True,  # noqa: N803
    doContrastSensitivity: bool = True,  # noqa: N803
    doSpatialFrequency: bool = True,  # noqa: N803
    doTemporalFrequency: bool = True,  # noqa: N803
    doSpeed: bool = True,  # noqa: N803
    doHartley: bool = True,  # noqa: N803
) -> list[Any]:
    """Plot the results that the paper shows, as they are stored in its dataset.

    MATLAB equivalent: ndi.calc.paperFigures.plotResults

    The results of the example cells (:func:`exampleCells`) are drawn by each
    calculator: those of the session from Griswold and Van Hooser in windows
    of 4 x 4 plots, and those of speed tuning and Hartley stimuli, from the
    session from Suarez Casanova et al., each in its own window. Only the last
    Hartley document of a cell is shown (:func:`lastHartley`).

    Args:
        D: The ndi dataset. Default: that of :func:`openDataset`, which
            downloads it if necessary.
        doOridir: Plot the results of ``ndi.calc.vis.oridir_tuning``.
        doContrast: Those of ``contrast_tuning``.
        doContrastSensitivity: Those of ``contrast_sensitivity``.
        doSpatialFrequency: Those of ``spatial_frequency_tuning``.
        doTemporalFrequency: Those of ``temporal_frequency_tuning``.
        doSpeed: Those of ``speed_tuning``.
        doHartley: Those of ``hartley``.

    Returns:
        The figures.

    Example:
        >>> figures = plotResults(openDataset(), doContrast=False)
    """
    import matplotlib.pyplot as plt

    D = openDataset() if D is None else D  # noqa: N806
    figures = []
    switches = (
        doOridir,
        doContrast,
        doContrastSensitivity,
        doSpatialFrequency,
        doTemporalFrequency,
    )
    if any(switches):
        S, _, of_cells = findElements(D, exampleCells("griswold"))  # noqa: N806
        for do, (name, doc_type) in zip(switches, GRID, strict=True):
            if do:
                docs = S.database_search(ndi_query("").isa(doc_type) & of_cells)
                figures += plotGrid(_calculator(name, S), docs, 4, 4)
    if doSpeed or doHartley:
        S, _, of_cells = findElements(D, exampleCells("suarezCasanova"))  # noqa: N806
        for do, (name, doc_type) in zip((doSpeed, doHartley), WINDOWS, strict=True):
            if not do:
                continue
            c = _calculator(name, S)
            docs = S.database_search(ndi_query("").isa(doc_type) & of_cells)
            for doc in lastHartley(S, docs) if name == "hartley" else docs:
                figures.append(plt.figure())
                c.plot(doc)
    return figures


def recomputeResults(  # noqa: N802
    D: Any = None,  # noqa: N803
    *,
    doOridir: bool = False,  # noqa: N803
    doContrast: bool = False,  # noqa: N803
    doContrastSensitivity: bool = False,  # noqa: N803
    doSpatialFrequency: bool = False,  # noqa: N803
    doTemporalFrequency: bool = False,  # noqa: N803
    doSpeed: bool = False,  # noqa: N803
    doHartley: bool = False,  # noqa: N803
    pixels_per_cm: float | None = None,
) -> tuple[list[Any], list[ndi_document]]:
    """Calculate the results that the paper shows again, and plot them.

    MATLAB equivalent: ndi.calc.paperFigures.recomputeResults

    Each calculator runs on the inputs of the stored results of the example
    cells. Of the Hartley results only the last of each cell is calculated.
    The new documents are plotted as in :func:`plotResults`, in windows named
    ``Recomputed: <calculator>``. They are not saved, and not compared with
    the stored ones: a fit starts from random points, so it can be slightly
    different each time.

    Args:
        D: The ndi dataset. Default: that of :func:`openDataset`, which
            downloads it if necessary. The recordings are also downloaded when
            they are needed.
        doOridir: Run ``ndi.calc.vis.oridir_tuning``. This and the others are
            off by default because they are slow.
        doContrast: Run ``contrast_tuning``.
        doContrastSensitivity: Run ``contrast_sensitivity``.
        doSpatialFrequency: Run ``spatial_frequency_tuning``.
        doTemporalFrequency: Run ``temporal_frequency_tuning``.
        doSpeed: Run ``speed_tuning``.
        doHartley: Run ``hartley``. It takes minutes for each cell.
        pixels_per_cm: The scale of the monitor that showed the Hartley
            stimuli, which ``hartley`` needs.

    Returns:
        ``(figures, docs)``: the figures and the new documents.

    Example:
        >>> figures, docs = recomputeResults(openDataset(), doOridir=True)
    """
    import matplotlib.pyplot as plt

    D = openDataset() if D is None else D  # noqa: N806
    figures: list[Any] = []
    docs: list[ndi_document] = []
    switches = (
        doOridir,
        doContrast,
        doContrastSensitivity,
        doSpatialFrequency,
        doTemporalFrequency,
        doSpeed,
        doHartley,
    )
    for do, (name, _) in zip(switches, GRID + WINDOWS, strict=True):
        if not do:
            continue
        in_grid = name in dict(GRID)
        S, element_ids, of_cells = findElements(  # noqa: N806
            D, exampleCells("griswold" if in_grid else "suarezCasanova")
        )
        options = {"pixels_per_cm": pixels_per_cm} if name == "hartley" else {}
        c = _calculator(name, S, **options)
        made = []
        if name == "hartley":
            inputs = _last_hartley_parameters(S, of_cells)
        else:
            inputs = c.search_for_input_parameters(_example_cell_search(c, element_ids))
        for parameters in inputs:
            stored = c.search_for_calculator_docs(parameters)
            if any(d.dependency_value("element_id") in element_ids for d in stored):
                made += c.calculate(parameters)
        docs += made

        title = f"Recomputed: ndi.calc.vis.{name}"
        if in_grid:
            figures += plotGrid(c, made, 4, 4, title)
            continue
        for doc in made:
            figures.append(plt.figure())
            _set_name(figures[-1], title)
            if name == "hartley":
                _plot_unsaved(c, S, doc)
            else:
                c.plot(doc)
    return figures, docs


def _example_cell_search(c: Any, element_ids: Sequence[str]) -> dict:
    """The search for the inputs of a calculator, but only for those of the example cells.

    Without this, contrast_sensitivity would find every document of the
    session as an element it could use.
    """
    parameters = c.default_search_for_input_parameters()
    ids = ndi_query.none()
    for element_id in element_ids:
        ids = ids | (ndi_query("base.id") == element_id)
    parameters["query"] = [
        {
            **q,
            "query": q["query"] & (ids if q["name"] == "element_id" else _of_elements(element_ids)),
        }
        for q in parameters["query"]
    ]
    return parameters


def _plot_unsaved(c: Any, S: Any, doc: ndi_document) -> None:  # noqa: N803
    """Plot a 'hartley_calc' document, which has to be in the database for that."""
    doc.set_session_id(S.id())
    S.database_add(doc)
    try:
        c.plot(doc)
    finally:
        S.database_rm(doc.id)


def _last_hartley_parameters(S: Any, of_cells: ndi_query) -> list[dict]:  # noqa: N803
    """The inputs that the last stored Hartley document of each cell was made from."""
    stored = lastHartley(S, S.database_search(ndi_query("").isa("hartley_calc") & of_cells))
    return [
        {
            "input_parameters": doc.document_properties["hartley_calc"]["input_parameters"],
            "depends_on": [
                {"name": name, "value": doc.dependency_value(name)}
                for name in ("element_id", "stimulus_presentation_id")
            ],
        }
        for doc in stored
    ]
