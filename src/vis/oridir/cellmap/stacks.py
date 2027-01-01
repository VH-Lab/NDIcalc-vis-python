"""The cells of all imaging fields of a stack, of one session or several.

MATLAB equivalents: ``+vis/+oridir/+cellmap/`` stackData.m, plotStack.m,
plotStackBySubject.m, exportCellTable.m
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd

from .bootstraps import bootstrapTable
from .plots import ColorBy, plotSymbols
from .tables import _referent_id, assembleFieldTable, fieldChoices, fitTable

__all__ = ["exportCellTable", "plotStack", "plotStackBySubject", "stackData"]

BOOTSTRAP_COLUMNS = [
    "bootstrapDirectionIndex",
    "bootstrapDirectionPreference",
    "bootstrapSignedDirectionIndex",
]


def stackData(  # noqa: N802
    S: Any,  # noqa: N803
    *,
    Epochs: str | Sequence[str] = (),  # noqa: N803
    ProbeReferences: float | Sequence[float] = (),  # noqa: N803
    DepthRange: tuple[float, float] = (-np.inf, np.inf),  # noqa: N803
    IncludeBootstrap: bool = True,  # noqa: N803
) -> tuple[pd.DataFrame, pd.DataFrame, list[Any]]:
    """Orientation and direction fits of the cells of all imaging fields of a stack.

    MATLAB equivalent: vis.oridir.cellmap.stackData

    Combines, from the ndi session ``S``, the cells of several imaging fields
    (the imaging locations of a stack, usually at different depths) into one
    table, with the positions of the cells in the coordinates of the stack.
    One recording is used for each imaging probe that has fits: by default the
    first, in alphabetical order.

    Args:
        S: The ndi session.
        Epochs: Use these recordings, for example those after training. Probes
            with no fits in them are left out.
        ProbeReferences: Only use the imaging probes with these reference
            numbers.
        DepthRange: Only use fields with a depth in this range. Fields with no
            known depth are kept only if the range is the default.
        IncludeBootstrap: Read the bootstrap simulations of each cell (see
            :func:`bootstrapTable`).

    Returns:
        ``(T, fields, probes)``. ``T`` has the columns of
        :func:`assembleFieldTable`, of which ``'depth'``,
        ``'probeReference'`` and ``'fieldEpochid'`` say which field a cell is
        from, and ``'subjectName'``, ``'ageDays'``, ``'numBootstrap'`` and
        three columns with an array per cell, one value per simulation:
        ``'bootstrapDirectionIndex'``, ``'bootstrapDirectionPreference'`` and
        ``'bootstrapSignedDirectionIndex'``. ``fields`` has one row per field
        used: the columns of :func:`fieldChoices` and ``'depth'``,
        ``'offsetX'``, ``'offsetY'`` and ``'registered'``, which is False if
        the recording has no 'imageFieldRegistration' document; its cells are
        then not shifted, and a warning is given. ``probes`` is the list that
        ``'probeIndex'`` counts in, from 0.

    Raises:
        ValueError: The session has no fits on a two-photon imaging probe, or
            no field matches the options.
    """
    from ndi.fun.doc_table import imageFieldRegistration, roiElement, subjectAge

    fitT = fitTable(S)  # noqa: N806
    roiT, probes = roiElement(S)  # noqa: N806
    regT = imageFieldRegistration(S)  # noqa: N806
    choices, _ = fieldChoices(S, fitT, roiT, probes)
    if choices.empty:
        raise ValueError(
            "The session has no orientation / direction fits on a two-photon imaging probe."
        )

    epochs = [Epochs] if isinstance(Epochs, str) else list(Epochs)
    if epochs:
        choices = choices[choices["epochid"].isin(epochs)]
    references = np.ravel(ProbeReferences)
    if references.size:
        choices = choices[choices["probeReference"].isin(references)]
    fields = choices.sort_values(["probeIndex", "epochid"])
    fields = fields.drop_duplicates("probeIndex").reset_index(drop=True)  # one recording per probe

    parts = []
    found = {"depth": [], "offsetX": [], "offsetY": [], "registered": []}
    for probe_index, epoch in zip(fields["probeIndex"], fields["epochid"], strict=True):
        probe = probes[probe_index]
        part = assembleFieldTable(S, fitT, roiT, regT, probe, probe_index, epoch, "stack")
        registered = part.attrs["registered"]
        depth, offset = np.nan, [np.nan, np.nan]
        if registered:
            here = (regT["probeId"] == _referent_id(probe)) & (regT["epochid"] == epoch)
            depth, offset = float(regT.loc[here, "depth"].iloc[0]), part.attrs["offset"]
        part.attrs = {}
        parts.append(part)
        for name, value in zip(found, (depth, *offset, registered), strict=True):
            found[name].append(value)
    fields = fields.assign(**found)

    if tuple(DepthRange) != (-np.inf, np.inf):
        keep = fields["depth"].between(*DepthRange)
        parts = [part for part, k in zip(parts, keep, strict=True) if k]
        fields = fields[keep].reset_index(drop=True)
    if not parts:
        raise ValueError("No imaging field matches the recordings, probes and depths asked for.")
    T = pd.concat(parts, ignore_index=True)  # noqa: N806

    subjects = subjectAge(S)
    names = dict(zip(subjects["subjectId"], subjects["subjectName"], strict=True))
    ages = dict(zip(subjects["subjectId"], subjects["ageDays"], strict=True))
    T["subjectName"] = [names.get(subject, "") for subject in T["subjectId"]]
    T["ageDays"] = [float(ages.get(subject, np.nan)) for subject in T["subjectId"]]

    bootstraps: dict[tuple[str, str], Any] = {}
    if IncludeBootstrap and len(T):
        table = bootstrapTable(
            S, Epochs=list(T["fieldEpochid"].unique()), ElementIds=list(T["elementId"].unique())
        )
        for row in table.to_dict("records"):
            bootstraps.setdefault((row["elementId"], row["epochid"]), row)
    none = {"numBootstrap": 0, **{name: np.zeros(0) for name in BOOTSTRAP_COLUMNS}}
    rows = [
        bootstraps.get(key, none) for key in zip(T["elementId"], T["fieldEpochid"], strict=True)
    ]
    T["numBootstrap"] = np.array([row["numBootstrap"] for row in rows], dtype=int)
    for name in BOOTSTRAP_COLUMNS:
        T[name] = pd.Series([row[name] for row in rows], dtype=object)

    missing = int((~fields["registered"]).sum())
    if missing:
        warnings.warn(
            f"{missing} of {len(fields)} fields have no imageFieldRegistration document, so "
            "their cells are not corrected for drift or offset.",
            stacklevel=2,
        )
    return T, fields, probes


def plotStack(  # noqa: N802
    S: Any,  # noqa: N803
    *,
    Epochs: str | Sequence[str] = (),  # noqa: N803
    ProbeReferences: float | Sequence[float] = (),  # noqa: N803
    DepthRange: tuple[float, float] = (-np.inf, np.inf),  # noqa: N803
    IncludeBootstrap: bool = True,  # noqa: N803
    BackgroundEpoch: str = "",  # noqa: N803
    CanvasSize: tuple[int, int] = (512, 512),  # noqa: N803
    NumFrames: int = 50,  # noqa: N803
    Channel: int = 1,  # noqa: N803
    ImageRange: tuple[float, float] = (1, 99.5),  # noqa: N803
    ShowOutlines: bool = False,  # noqa: N803
    PThreshold: float = 0.05,  # noqa: N803
    DirectionIndexThreshold: float = 0.5,  # noqa: N803
    ScaleArrowByIndex: bool = False,  # noqa: N803
    ColorBy: ColorBy = "direction",  # noqa: N803
    OrientationColor: tuple[float, float, float] = (0.7, 0.7, 0.7),  # noqa: N803
    DirectionColor: tuple[float, float, float] = (1, 1, 0),  # noqa: N803
    SymbolSize: float = 12,  # noqa: N803
    LineWidth: float = 1.5,  # noqa: N803
) -> tuple[Any, pd.DataFrame, pd.DataFrame]:
    """Plot orientation bars and direction arrows for all fields of a stack.

    MATLAB equivalent: vis.oridir.cellmap.plotStack

    Like :func:`plotField`, but with the cells of all of the imaging fields of
    the ndi session ``S`` in one plot, in the coordinates of the stack. This is
    how the field plots of Li et al. (2008) were made.

    Args:
        S: The ndi session.
        BackgroundEpoch: Draw the image of this recording behind the cells, in
            its place in the stack. Default: a black canvas.
        CanvasSize: The rows and columns of the black canvas.
        NumFrames: The number of frames averaged for the background image.
        Channel: The channel of the background image, counted from 1.
        ImageRange: The percentiles of the image shown as black and white.
        ShowOutlines: Also draw the outline of every cell.

    ``Epochs``, ``ProbeReferences``, ``DepthRange`` and ``IncludeBootstrap``
    are those of :func:`stackData`, and the other options those of
    :func:`plotSymbols`.

    Returns:
        ``(fig, T, fields)``: the matplotlib figure, and the tables of cells
        and of fields of :func:`stackData`, with the columns ``'plotted'`` and
        ``'hasArrow'`` added to ``T``.

    Raises:
        ValueError: As :func:`stackData`, or the background recording has no
            'imageFieldRegistration' document.

    Example:
        >>> fig, T, fields = plotStack(S, ColorBy="depth")
    """
    import matplotlib.pyplot as plt
    from ndi.fun.data import meanImage
    from ndi.fun.doc_table import imageFieldRegistration
    from ndi.fun.plot import fieldImage, roiOutlines
    from ndi.fun.session import name as session_name

    T, fields, probes = stackData(  # noqa: N806
        S,
        Epochs=Epochs,
        ProbeReferences=ProbeReferences,
        DepthRange=DepthRange,
        IncludeBootstrap=IncludeBootstrap,
    )

    image, image_options = np.zeros(CanvasSize), {"ImageRange": (0, 100)}
    if BackgroundEpoch:
        # the imaging probe of the background recording and its place in the stack
        regT = imageFieldRegistration(S)  # noqa: N806
        probe_of_id = {_referent_id(probe): probe for probe in probes}
        regT = regT[  # noqa: N806
            (regT["epochid"] == BackgroundEpoch) & regT["probeId"].isin(list(probe_of_id))
        ]
        if regT.empty:
            raise ValueError(
                f"Recording {BackgroundEpoch} has no imageFieldRegistration document, so its "
                "image cannot be placed."
            )
        place = regT.iloc[0]
        image = meanImage(
            probe_of_id[place["probeId"]], BackgroundEpoch, NumFrames=NumFrames, Channel=Channel
        )
        image_options = {"ImageRange": ImageRange, "Offset": (place["offsetX"], place["offsetY"])}

    fig, ax = plt.subplots()
    fieldImage(ax, image, **image_options)
    ax.margins(0)  # no space around the image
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

    shown = T[T["plotted"]]
    if len(shown):  # every cell in view
        margin = 2 * SymbolSize
        left, right = ax.get_xlim()
        bottom, top = ax.get_ylim()  # y increases downward
        ax.set_xlim(min(left, shown["x"].min() - margin), max(right, shown["x"].max() + margin))
        ax.set_ylim(max(bottom, shown["y"].max() + margin), min(top, shown["y"].min() - margin))
    ax.set_facecolor("black")

    depths = ""
    if fields["depth"].notna().any():
        depths = f", depths {fields['depth'].min():g} to {fields['depth'].max():g}"
    ax.set_title(
        f"{session_name(S)}, {len(fields)} fields{depths}: "
        f"{int(T['plotted'].sum())} of {len(T)} cells (p <= {PThreshold:g}), "
        f"{int(T['hasArrow'].sum())} with arrows (DI >= {DirectionIndexThreshold:g})",
        fontsize="small",
        parse_math=False,
    )
    return fig, T, fields


def plotStackBySubject(  # noqa: N802
    sessions: Any,
    *,
    MinAge: float = -np.inf,  # noqa: N803
    MaxAge: float = np.inf,  # noqa: N803
    MinDaysEyesOpen: float = -np.inf,  # noqa: N803
    MakePlots: bool = True,  # noqa: N803
    PlotArguments: dict[str, Any] | None = None,  # noqa: N803
) -> tuple[pd.DataFrame, pd.DataFrame, list[Any]]:
    """Plot the orientation / direction stack of each subject that meets criteria.

    MATLAB equivalent: vis.oridir.cellmap.plotStackBySubject

    Finds the sessions whose subject meets the criteria and makes the plot of
    :func:`plotStack` for each. With no criteria, every session is used. The
    ages are those of ``ndi.fun.doc_table.subjectAge``. The table of subjects
    is printed. A session that fails gives a warning and is left out.

    Args:
        sessions: An ndi dataset, or a list of ndi sessions.
        MinAge: Use subjects at least this many days old.
        MaxAge: Use subjects no older than this many days.
        MinDaysEyesOpen: Use subjects whose eyes had been open for at least
            this many days. Li et al. (2008) called an animal experienced if
            its eyes had been open for more than 2 days: use 3.
        MakePlots: If False, only the tables are made, with the default options
            of :func:`stackData`.
        PlotArguments: Options for :func:`plotStack`, such as
            ``{"ColorBy": "depth"}``.

    Returns:
        ``(T, subjects, figs)``. ``T`` has the cells of all the sessions used:
        the table of :func:`plotStack` with ``'sessionName'`` and
        ``'sessionId'`` added. ``subjects`` is the table of
        ``ndi.fun.doc_table.subjectAgeAcrossSessions`` for all the sessions,
        with ``'selected'`` added. ``figs`` is the list of figures; the label
        of each (``fig.get_label()``) is the name of its session.

    Example:
        >>> T, subjects, figs = plotStackBySubject(dataset, MinDaysEyesOpen=3)
        >>> exportCellTable(T, "olderAnimals")
    """
    from ndi.fun.dataset import sessions as open_sessions
    from ndi.fun.doc_table import subjectAgeAcrossSessions
    from ndi.fun.session import name as session_name

    sessions = open_sessions(sessions)
    subjects = subjectAgeAcrossSessions(sessions)
    selected = pd.Series(True, index=subjects.index)
    if np.isfinite(MinAge):
        selected &= subjects["ageDays"] >= MinAge
    if np.isfinite(MaxAge):
        selected &= subjects["ageDays"] <= MaxAge
    if np.isfinite(MinDaysEyesOpen):
        selected &= subjects["daysEyesOpen"] >= MinDaysEyesOpen
    subjects["selected"] = selected
    shown = ["sessionName", "subjectName", "subjectId", "dateOfBirth", "experimentDate"]
    shown += ["ageDays", "daysEyesOpen", "selected"]
    print(subjects[shown].to_string(index=False))

    tables, figs = [], []
    for i in sorted(subjects.loc[selected, "sessionIndex"].unique()):
        S = sessions[i]  # noqa: N806
        name = session_name(S)
        try:
            if MakePlots:
                fig, t, _ = plotStack(S, **(PlotArguments or {}))
                fig.set_label(name)
                figs.append(fig)
            else:
                t, _, _ = stackData(S)
        except Exception as err:  # noqa: BLE001
            warnings.warn(f"{name}: {err}", stacklevel=2)
            continue
        tables.append(t.assign(sessionName=name, sessionId=S.id()))
    if not tables:
        return pd.DataFrame(), subjects, figs
    T = pd.concat(tables, ignore_index=True)  # noqa: N806
    first = ["sessionName", "subjectName", "subjectId", "ageDays", "elementName", "elementId"]
    return T[first + [c for c in T.columns if c not in first]], subjects, figs


def exportCellTable(  # noqa: N802
    T: pd.DataFrame,  # noqa: N803
    fileBase: str,  # noqa: N803
    *,
    Format: Literal["parquet", "csv"] = "parquet",  # noqa: N803
) -> list[str]:
    """Write a table of cells so that MATLAB and Python can both read it.

    MATLAB equivalent: vis.oridir.cellmap.exportCellTable

    Writes two files with plain columns. Join them on ``'sessionId'``,
    ``'elementId'`` and ``'fieldEpochid'``:

    - ``<fileBase>_cells``: one row per cell and recording, with every column
      of ``T`` that has one value per row
    - ``<fileBase>_bootstrap``: one row per cell and bootstrap simulation, with
      those three columns, ``'simulation'`` (counted from 1) and the three
      bootstrap columns of :func:`stackData`. Not written if there are none.

    The outlines of the cells are left out.

    Args:
        T: The table of :func:`plotStackBySubject` or :func:`stackData`.
        fileBase: The start of the file names, with the folder.
        Format: ``"parquet"``, which keeps the types of the columns (read it
            with ``pandas.read_parquet``, or ``parquetread`` in MATLAB), or
            ``"csv"``. Parquet needs the package ``pyarrow``.

    Returns:
        The names of the files written.
    """
    if Format not in ("parquet", "csv"):
        raise ValueError('Format must be "parquet" or "csv".')
    is_list = [any(isinstance(v, (list, tuple, np.ndarray)) for v in T[name]) for name in T.columns]
    tables = {"cells": T.loc[:, [not v for v in is_list]]}

    lists = [name for name in BOOTSTRAP_COLUMNS if name in T.columns]
    if set(BOOTSTRAP_COLUMNS[:2]) <= set(lists):
        n = [len(v) for v in T[lists[0]]]
        if sum(n):
            key = [c for c in ("sessionId", "elementId", "fieldEpochid") if c in T.columns]
            boot = T.loc[:, key].iloc[np.repeat(np.arange(len(T)), n)].reset_index(drop=True)
            boot["simulation"] = np.concatenate([np.arange(1, k + 1) for k in n])
            for name in lists:
                boot[name] = np.concatenate([np.ravel(v) for v in T[name]])
            tables["bootstrap"] = boot

    files = []
    for name, table in tables.items():
        files.append(f"{fileBase}_{name}.{Format}")
        if Format == "parquet":
            table.to_parquet(files[-1], index=False)
        else:  # True and False as 1 and 0, and NaN as NaN, as MATLAB writes them
            logical = table.select_dtypes(bool).columns
            table.astype(dict.fromkeys(logical, int)).to_csv(files[-1], index=False, na_rep="NaN")
    return files
