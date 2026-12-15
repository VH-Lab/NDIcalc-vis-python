"""Tables of the orientation / direction fits of a session's imaging fields.

MATLAB equivalents: ``+vis/+oridir/+cellmap/`` fitTable.m, tuningCurveEpochs.m,
epochConditions.m, fieldChoices.m, fieldData.m, chooseField.m,
assembleFieldTable.m
"""

from __future__ import annotations

import warnings
from typing import Any, Literal

import numpy as np
import pandas as pd

__all__ = [
    "assembleFieldTable",
    "chooseField",
    "epochConditions",
    "fieldChoices",
    "fieldData",
    "fitTable",
    "tuningCurveEpochs",
]

FIT_COLUMNS = [
    "documentId",
    "elementId",
    "epochid",
    "directionPreference",
    "directionIndex",
    "orientationIndex",
    "visualResponseP",
    "acrossStimuliP",
]


def _props(doc: Any) -> dict[str, Any]:
    props = getattr(doc, "document_properties", doc)
    return props if isinstance(props, dict) else {}


def _doc_id(doc: Any) -> str:
    return str(_props(doc).get("base", {}).get("id", ""))


def _number(value: Any) -> float:
    """A stored number as a float.

    MATLAB writes a scalar either bare or as a one-element array, and NaN as
    JSON null; all three are read.
    """
    while isinstance(value, (list, tuple)):
        if not value:
            return float("nan")
        value = value[0]
    return float("nan") if value is None else float(value)


def _referent_id(obj: Any) -> str:
    """The id of an NDI object, whether ``id`` is a property or a method."""
    value = obj.id
    return str(value() if callable(value) else value)


def tuningCurveEpochs(S: Any) -> dict[str, str]:  # noqa: N802, N803
    """The recording that each tuning curve document of a session comes from.

    Returns a dict from the id of each 'stimulus_tuningcurve' document of the
    ndi session ``S`` to the id of the epoch (recording) of the element whose
    responses it holds. The epoch is that of the 'stimulus_response_scalar'
    document the tuning curve depends on.

    MATLAB equivalent: vis.oridir.cellmap.tuningCurveEpochs (a
    containers.Map there).
    """
    from ndi.fun.doc import dependencyValue
    from ndi.query import ndi_query

    srs_epoch: dict[str, str] = {}
    for doc in S.database_search(ndi_query("").isa("stimulus_response_scalar")):
        epoch = _props(doc).get("stimulus_response", {}).get("element_epochid", "")
        srs_epoch[_doc_id(doc)] = "" if epoch in (None, []) else str(epoch)
    m: dict[str, str] = {}
    for doc in S.database_search(ndi_query("").isa("stimulus_tuningcurve")):
        srs_id = dependencyValue(doc, "stimulus_response_scalar_id")
        if srs_id and srs_id in srs_epoch:
            m[_doc_id(doc)] = srs_epoch[srs_id]
    return m


def fitTable(S: Any) -> pd.DataFrame:  # noqa: N802, N803
    """All orientation / direction fits of a session, as a table.

    Reads every 'oridirtuning_calc' document of the ndi session ``S``. The
    result has one row per document, with the columns:

    - ``documentId``, ``elementId``: the fit document and the element it is of
    - ``epochid``: the recording the responses come from (``''`` if it cannot
      be traced)
    - ``directionPreference``: fit.direction_angle_preference
    - ``directionIndex``: fit.direction_preferred_null_ratio
    - ``orientationIndex``: fit.orientation_preferred_orthogonal_ratio
    - ``visualResponseP``: significance.visual_response_anova_p
    - ``acrossStimuliP``: significance.across_stimuli_anova_p

    Angles are as stored. For the Li et al. (2008) import they are compass
    degrees relative to the animal (0 is up, 90 is right).

    MATLAB equivalent: vis.oridir.cellmap.fitTable
    """
    from ndi.fun.doc import dependencyValue
    from ndi.query import ndi_query

    docs = S.database_search(ndi_query("").isa("oridirtuning_calc"))
    tc_epoch = tuningCurveEpochs(S)
    rows = []
    for doc in docs:
        d = _props(doc).get("orientation_direction_tuning", {})
        fit, significance = d.get("fit", {}), d.get("significance", {})
        rows.append(
            {
                "documentId": _doc_id(doc),
                "elementId": dependencyValue(doc, "element_id"),
                "epochid": tc_epoch.get(dependencyValue(doc, "stimulus_tuningcurve_id"), ""),
                "directionPreference": _number(fit.get("direction_angle_preference")),
                "directionIndex": _number(fit.get("direction_preferred_null_ratio")),
                "orientationIndex": _number(fit.get("orientation_preferred_orthogonal_ratio")),
                "visualResponseP": _number(significance.get("visual_response_anova_p")),
                "acrossStimuliP": _number(significance.get("across_stimuli_anova_p")),
            }
        )
    return pd.DataFrame(rows, columns=FIT_COLUMNS)


def epochConditions(S: Any) -> pd.DataFrame:  # noqa: N802, N803
    """Which recordings of a session were made before and after artificial visual stimulation.

    Reads the stimulus approach documents ('openminds_stimulus') of the ndi
    session ``S`` and returns a table with one row per epoch that has any,
    with the columns:

    - ``epochid``: the id of the epoch (recording)
    - ``approach``: the names of its approaches and purposes, separated by
      commas
    - ``isBefore``: True if it was made before artificial visual stimulation
      (training)
    - ``isAfter``: True if it was made after artificial visual stimulation
    - ``isDirection``: True if its purpose was assessing direction of motion
      tuning

    The table has no rows if the session has no stimulus approach documents.

    MATLAB equivalent: vis.oridir.cellmap.epochConditions (the version of
    VH-Lab/NDIcalc-vis-matlab#124, which reads the documents directly).
    """
    from ndi.query import ndi_query

    names_by_epoch: dict[str, list[str]] = {}
    for doc in S.database_search(ndi_query("").isa("openminds_stimulus")):
        p = _props(doc)
        fields = p.get("openminds", {}).get("fields", {})
        if "epochid" not in p or not isinstance(fields, dict) or "name" not in fields:
            continue
        epoch = str(p["epochid"].get("epochid", ""))
        name = str(fields["name"])
        names = names_by_epoch.setdefault(epoch, [])
        if name not in names:  # unique, in the order found
            names.append(name)
    epochid = sorted(names_by_epoch)
    approach = [",".join(names_by_epoch[e]) for e in epochid]
    low = [a.lower() for a in approach]
    return pd.DataFrame(
        {
            "epochid": epochid,
            "approach": approach,
            "isBefore": [("before artificial visual stimulation" in a) for a in low],
            "isAfter": [("after artificial visual stimulation" in a) for a in low],
            "isDirection": [("direction of motion tuning" in a) for a in low],
        },
        columns=["epochid", "approach", "isBefore", "isAfter", "isDirection"],
    ).astype({"isBefore": bool, "isAfter": bool, "isDirection": bool})


def fieldChoices(  # noqa: N802
    S: Any,  # noqa: N803
    fitT: pd.DataFrame | None = None,  # noqa: N803
    roiT: pd.DataFrame | None = None,  # noqa: N803
    probes: list[Any] | None = None,
) -> tuple[pd.DataFrame, list[Any]]:
    """The imaging fields of a session that have orientation / direction fits.

    An imaging field with fits is a two-photon imaging probe (a stack
    location) and a recording. Returns ``(choices, probes)``; ``choices`` has
    one row for each field, with the columns ``'probeIndex'`` (the index in
    the list ``probes``), ``'probeName'``, ``'probeReference'``,
    ``'epochid'`` and ``'numFits'``.

    ``fitT``, ``roiT`` and ``probes`` are the outputs of
    :func:`fitTable` and ``ndi.fun.doc_table.roiElement``; they are read if
    not given.

    MATLAB equivalent: vis.oridir.cellmap.fieldChoices

    Python-specific Notes:
        ``probeIndex`` is 0-based.
    """
    from ndi.fun.doc_table import roiElement

    if fitT is None or fitT.empty:
        fitT = fitTable(S)  # noqa: N806
    if (roiT is None or roiT.empty) and not probes:
        roiT, probes = roiElement(S)  # noqa: N806
    probes = list(probes or [])

    rows = []
    if fitT is not None and not fitT.empty and roiT is not None and not roiT.empty:
        probe_of_element = dict(zip(roiT["elementId"], roiT["probeIndex"], strict=True))
        fit_probe = fitT["elementId"].map(probe_of_element).fillna(-1).astype(int)
        for k, probe in enumerate(probes):
            here = (fit_probe == k) & (fitT["epochid"] != "")
            for epoch in sorted(fitT.loc[here, "epochid"].unique()):
                rows.append(
                    {
                        "probeIndex": k,
                        "probeName": str(probe.name),
                        "probeReference": probe.reference,
                        "epochid": epoch,
                        "numFits": int(((fit_probe == k) & (fitT["epochid"] == epoch)).sum()),
                    }
                )
    choices = pd.DataFrame(
        rows, columns=["probeIndex", "probeName", "probeReference", "epochid", "numFits"]
    )
    return choices, probes


def chooseField(  # noqa: N802
    choices: pd.DataFrame,
    *,
    Epoch: str = "",  # noqa: N803
    ProbeReference: float | None = None,  # noqa: N803
) -> int:
    """Pick one imaging field from a table of choices.

    ``choices`` is the table of :func:`fieldChoices`. Returns the row (a
    0-based position) that matches the options.

    Args:
        choices: The table of imaging fields.
        Epoch: Only consider this recording, e.g. ``'t00004'``.
        ProbeReference: Only consider the imaging probe with this reference
            number.

    Raises:
        ValueError: no field matches, or more than one does.

    MATLAB equivalent: vis.oridir.cellmap.chooseField

    Python-specific Notes:
        When more than one field matches, MATLAB shows a list dialog to
        choose from. There is no dialog here: the error lists the fields, to
        be singled out with ``Epoch`` and ``ProbeReference``.
    """
    keep = np.ones(len(choices), dtype=bool)
    if Epoch:
        keep &= (choices["epochid"] == Epoch).to_numpy()
    if ProbeReference is not None:
        keep &= (choices["probeReference"] == ProbeReference).to_numpy()
    rows = np.flatnonzero(keep)
    if rows.size == 0:
        raise ValueError("No imaging field matches the recording and probe that were asked for.")
    if rows.size > 1:
        labels = []
        for r in rows:
            c = choices.iloc[r]
            label = f"{c.probeName} | {c.probeReference}, {c.epochid}"
            if "numFits" in choices.columns:
                label += f" ({c.numFits} fits)"
            labels.append(label)
        raise ValueError(
            "More than one imaging field has fits. Choose one with the options "
            "Epoch and ProbeReference:\n  " + "\n  ".join(labels)
        )
    return int(rows[0])


def assembleFieldTable(  # noqa: N802
    S: Any,  # noqa: N803
    fitT: pd.DataFrame,  # noqa: N803
    roiT: pd.DataFrame,  # noqa: N803
    regT: pd.DataFrame,  # noqa: N803
    probe: Any,
    probeIndex: int,  # noqa: N803
    epoch: str,
    coordinates: Literal["image", "stack", "stored"] = "image",
) -> pd.DataFrame:
    """The fits and positions of the cells of one imaging field, from tables already read.

    Joins the fits of the recording ``epoch`` (``fitT``) with the ROI
    elements of the probe (``roiT``, ``probeIndex``) and their positions
    (``ndi.fun.doc_table.imageROI``), adds ``'depth'``, ``'probeReference'``
    and ``'fieldEpochid'``, and puts the positions in the asked coordinates
    using the registration table ``regT``.

    What was done is recorded in ``T.attrs``: ``'registered'``,
    ``'coordinates'``, ``'offset'`` and ``'drift'``.

    MATLAB equivalent: vis.oridir.cellmap.assembleFieldTable (the record is
    in T.Properties.UserData there).
    """
    from ndi.fun.doc_table import imageROI
    from ndi.fun.table import shiftPositions

    if coordinates not in ("image", "stack", "stored"):
        raise ValueError('coordinates must be "image", "stack" or "stored".')

    mine = roiT.loc[roiT["probeIndex"] == probeIndex, ["elementId", "elementName", "subjectId"]]
    T = fitT.loc[fitT["epochid"] == epoch].merge(mine, on="elementId", how="inner")  # noqa: N806
    posT = imageROI(S, probe, epoch)  # noqa: N806
    T = T.merge(  # noqa: N806
        posT[["elementId", "x", "y", "verticesX", "verticesY"]], on="elementId", how="left"
    )
    # a cell with no position: NaN centre and an empty outline
    for column in ("verticesX", "verticesY"):
        T[column] = [v if isinstance(v, np.ndarray) else np.zeros(0) for v in T[column]]
    T["depth"] = np.nan
    T["probeReference"] = probe.reference
    T["fieldEpochid"] = epoch

    registered = False
    drift_x = drift_y = offset_x = offset_y = 0.0
    probe_id = _referent_id(probe)
    match = regT.loc[(regT["probeId"] == probe_id) & (regT["epochid"] == epoch)]
    if len(match):
        registered = True
        r = match.iloc[0]
        T["depth"] = float(r["depth"])
        drift_x, drift_y = float(r["driftX"]), float(r["driftY"])
        offset_x, offset_y = float(r["offsetX"]), float(r["offsetY"])

    if coordinates == "image":
        T = shiftPositions(T, drift_x, drift_y)  # noqa: N806
    elif coordinates == "stack":
        T = shiftPositions(T, drift_x + offset_x, drift_y + offset_y)  # noqa: N806
    T.attrs = {
        "registered": registered,
        "coordinates": coordinates,
        "offset": [offset_x, offset_y],
        "drift": [drift_x, drift_y],
    }
    return T


def fieldData(  # noqa: N802
    S: Any,  # noqa: N803
    *,
    Epoch: str = "",  # noqa: N803
    ProbeReference: float | None = None,  # noqa: N803
    Coordinates: Literal["image", "stack", "stored"] = "image",  # noqa: N803
) -> tuple[pd.DataFrame, Any, str]:
    """Orientation and direction fits of the cells of one imaging field, with positions.

    Reads, from the ndi session ``S``, the orientation / direction fits of
    the ROI elements of one two-photon imaging probe for one recording, and
    the position of each cell.

    Returns ``(T, probe, epoch)``. ``T`` has one row per cell with a fit: the
    columns of :func:`fitTable` plus ``'elementName'``, ``'x'``, ``'y'``,
    ``'verticesX'`` and ``'verticesY'`` (see ``ndi.fun.doc_table.imageROI``),
    and ``'depth'`` (NaN if not known). ``probe`` is the imaging probe and
    ``epoch`` the id of the recording.

    Args:
        S: The ndi session.
        Epoch: The recording whose fits are read, e.g. ``'t00004'``.
        ProbeReference: Only consider the imaging probe with this reference
            number.
        Coordinates: The coordinates of the positions. ``"image"``: those of
            the first frames of the recording (the stored position minus the
            initial drift). ``"stack"``: those of the stack (also minus the
            offset of the imaging location). ``"stored"``: as in the
            'imageROI' documents. The corrections come from the
            'imageFieldRegistration' document of the recording; without one,
            a warning is given and the stored positions are returned.

    Raises:
        ValueError: the session has no fits on a two-photon imaging probe, or
            the options do not single out one imaging field (see
            :func:`chooseField`).

    MATLAB equivalent: vis.oridir.cellmap.fieldData
    """
    from ndi.fun.doc_table import imageFieldRegistration, roiElement

    fitT = fitTable(S)  # noqa: N806
    roiT, probes = roiElement(S)  # noqa: N806
    choices, _ = fieldChoices(S, fitT, roiT, probes)
    if choices.empty:
        raise ValueError(
            "The session has no orientation / direction fits on a two-photon imaging probe."
        )
    pick = chooseField(choices, Epoch=Epoch, ProbeReference=ProbeReference)
    probe_index = int(choices["probeIndex"].iloc[pick])
    probe = probes[probe_index]
    epoch = str(choices["epochid"].iloc[pick])

    regT = imageFieldRegistration(S)  # noqa: N806
    T = assembleFieldTable(  # noqa: N806
        S, fitT, roiT, regT, probe, probe_index, epoch, Coordinates
    )
    if not T.attrs["registered"] and Coordinates != "stored":
        warnings.warn(
            f"Recording {epoch} has no imageFieldRegistration document, so the positions "
            "of the cells are not corrected for drift or offset.",
            stacklevel=2,
        )
    return T, probe, epoch
