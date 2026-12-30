"""Direction index and preference of the stored bootstrap fits of each cell.

MATLAB equivalents: ``+vis/+oridir/+cellmap/`` bootstrapTable.m,
fitParams2indexes.m, readBinaryDoc.m
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from .tables import _doc_id, _number, _props, tuningCurveEpochs

__all__ = ["bootstrapTable", "fitParams2indexes", "readBinaryDoc"]

FITS_FILE = "oridir_tuning_bootstrap_fits.ngrid"
COLUMNS = [
    "bootstrapDocumentId",
    "elementId",
    "epochid",
    "numBootstrap",
    "bootstrapDirectionIndex",
    "bootstrapDirectionPreference",
    "bootstrapSignedDirectionIndex",
]


def readBinaryDoc(  # noqa: N802
    S: Any, doc: Any, filename: str, dataType: str = "double"  # noqa: N803
) -> np.ndarray:
    """All of a binary file of an ndi document, as a vector.

    MATLAB equivalent: vis.oridir.cellmap.readBinaryDoc

    Args:
        S: The ndi session.
        doc: The document.
        filename: The name of the file in the document.
        dataType: The type of the little-endian values in the file, by its
            MATLAB name, e.g. ``"double"`` or ``"single"``.
    """
    dtype = np.dtype({"double": "f8", "single": "f4"}.get(dataType, dataType)).newbyteorder("<")
    f = S.database_openbinarydoc(doc, filename)
    try:
        return np.frombuffer(f.read(), dtype=dtype).astype(float)
    finally:
        S.database_closebinarydoc(f)


def fitParams2indexes(  # noqa: N802
    params: Any, referencePreference: float = np.nan  # noqa: N803
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Direction index and preference from double gaussian fit parameters.

    MATLAB equivalent: vis.oridir.cellmap.fitParams2indexes

    Args:
        params: One row ``[Rsp, Rp, Op, sigma, Rn]`` per fit, as in
            'orientation_direction_tuning_bootstrap' documents. (Other
            functions of ``vis.oridir`` have Rn in third place.)
        referencePreference: A direction, in degrees, for the sign of the
            signed direction index.

    Returns:
        ``(directionIndex, directionPreference, signedDirectionIndex)``, with
        one value per fit. The index is (Rpref - Rnull) / Rpref of the fit
        evaluated at 0..359 degrees, and the preference is the angle where the
        fit is largest. The signed index is negative if the preference is more
        than 90 degrees from ``referencePreference``. Fits with a NaN give NaN;
        without ``referencePreference`` the signed index is NaN.
    """
    from vlt.neuro.vision.oridir.doublegaussianfunc import doublegaussianfunc
    from vlt.neuro.vision.oridir.index.fit2fitdi import fit2fitdi

    params = np.asarray(params, dtype=float)
    if params.ndim == 1 and params.size:
        params = params[np.newaxis, :]
    params = params.reshape(-1, 5) if params.size == 0 else params
    if params.shape[1] != 5:
        raise ValueError("params must have 5 columns: Rsp, Rp, Op, sigma, Rn.")
    di, preference = np.full((2, params.shape[0]), np.nan)
    angles = np.arange(360.0)
    for j, row in enumerate(params):
        if np.any(np.isnan(row)):
            continue
        r = doublegaussianfunc(angles, row[[0, 1, 4, 2, 3]])
        di[j] = fit2fitdi(np.vstack([angles, r]))
        preference[j] = angles[np.argmax(r)]
    if np.isnan(referencePreference):
        return di, preference, np.full(di.shape, np.nan)
    distance = np.abs(np.mod(preference - referencePreference + 180, 360) - 180)
    return di, preference, np.where(distance <= 90, di, -di)


def bootstrapTable(  # noqa: N802
    S: Any,  # noqa: N803
    *,
    Epochs: Sequence[str] = (),  # noqa: N803
    ElementIds: Sequence[str] = (),  # noqa: N803
) -> pd.DataFrame:
    """Direction index and preference of every bootstrap simulation, per cell.

    MATLAB equivalent: vis.oridir.cellmap.bootstrapTable

    Reads the 'orientation_direction_tuning_bootstrap' documents of the ndi
    session ``S``, each of which holds the double gaussian fits of the
    bootstrap simulations of one cell in one recording. The result has one row
    per document, with the columns ``bootstrapDocumentId``, ``elementId``,
    ``epochid``, ``numBootstrap``, ``bootstrapDirectionIndex``,
    ``bootstrapDirectionPreference`` and ``bootstrapSignedDirectionIndex``. The
    last three hold an array with one value per simulation (see
    :func:`fitParams2indexes`); the sign is relative to the direction
    preference of the fit to the real data.

    Args:
        S: The ndi session.
        Epochs: Only read the documents of these recordings.
        ElementIds: Only read the documents of these elements.

    Angles are as stored. For the Li et al. (2008) import they are compass
    degrees relative to the animal.
    """
    from ndi.fun.doc import dependencyValue
    from ndi.query import ndi_query

    epochs = [Epochs] if isinstance(Epochs, str) else list(Epochs)
    element_ids = [ElementIds] if isinstance(ElementIds, str) else list(ElementIds)
    tc_epoch = tuningCurveEpochs(S)
    rows = []
    for doc in S.database_search(ndi_query("").isa("orientation_direction_tuning_bootstrap")):
        element_id = dependencyValue(doc, "element_id")
        epoch = tc_epoch.get(dependencyValue(doc, "stimulus_tuningcurve_id"), "")
        if (epochs and epoch not in epochs) or (element_ids and element_id not in element_ids):
            continue
        p = _props(doc)
        params = readBinaryDoc(S, doc, FITS_FILE, "double").reshape(
            [int(n) for n in p["ngrid"]["data_dim"]], order="F"
        )
        estimate = p["orientation_direction_tuning_bootstrap"]["point_estimate"]
        di, preference, signed = fitParams2indexes(
            params, _number(estimate["direction_angle_preference"])
        )
        values = [_doc_id(doc), element_id, epoch, params.shape[0], di, preference, signed]
        rows.append(dict(zip(COLUMNS, values, strict=True)))
    return pd.DataFrame(rows, columns=COLUMNS)
