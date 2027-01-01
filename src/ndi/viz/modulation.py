"""The modulation index of cells, and the rows of a table it selects.

MATLAB equivalents: ``+ndi/+viz/`` modulationIndex.m,
selectRowsByModulationIndex.m
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np
import pandas as pd

__all__ = ["modulationIndex", "selectRowsByModulationIndex"]

INDEX_SUFFIX = ".TC.modulationIndex"
TYPE_SUFFIX = ".properties.response_type"


def _columns(T: pd.DataFrame, suffix: str) -> list[str]:  # noqa: N803
    """The columns of T that end in SUFFIX, in upper or lower case."""
    return [c for c in T.columns if str(c).lower().endswith(suffix.lower())]


def _column(T: pd.DataFrame, name: str, suffix: str) -> str:  # noqa: N803
    """NAME, if it is a column of T; if it is empty, the one column that ends in SUFFIX."""
    if name:
        if name not in T.columns:
            raise ValueError(f'The specified column "{name}" was not found in the table.')
        return name
    found = _columns(T, suffix)
    if len(found) > 1:
        raise ValueError(
            f'Found multiple columns ending in "{suffix}": {", ".join(found)}. Please specify one.'
        )
    if not found:
        raise ValueError(
            f'Could not automatically find a column ending in "{suffix}". '
            "Please specify the column name."
        )
    return found[0]


def _is_type(column: pd.Series, response_type: str) -> np.ndarray:
    return (column.astype(str).str.lower() == response_type.lower()).to_numpy()


def _modulation(mean: np.ndarray, f1: np.ndarray) -> float:
    """2 F1 / (F1 + mean), at the stimulus with the largest response of either type."""
    if np.all(np.isnan(mean)) or np.all(np.isnan(f1)):
        return np.nan
    i, j = int(np.nanargmax(mean)), int(np.nanargmax(f1))
    best = j if f1[j] > mean[i] else i
    total = f1[best] + mean[best]
    if total != 0:
        return float(2 * f1[best] / total)
    return 0.0 if mean[i] == 0 and f1[j] == 0 else np.nan


def modulationIndex(  # noqa: N802
    T: pd.DataFrame,  # noqa: N803
    *,
    restrictToZeroTwo: bool = True,  # noqa: N803
    responseTypeColumn: str = "",  # noqa: N803
    TuningCurveMeanColumn: str = "",  # noqa: N803
    rowPairConstantColumns: Sequence[str] = (  # noqa: N803
        "depends_on_element_id",
        "base.session_id",
        "document_class.class_name",
        "document_class.class_version",
    ),
) -> pd.DataFrame:
    """Add a column with the modulation index, 2 F1 / (F1 + mean).

    MATLAB equivalent: ndi.viz.modulationIndex

    The rows are grouped by ``rowPairConstantColumns``. In each group the row
    with 'mean' responses and the row with 'F1' responses that were made
    closest in time ('base.datestamp') are a pair, and both get the index. It
    is calculated at the stimulus with the largest response of either type. All
    other rows get NaN.

    Args:
        T: A table with one row per tuning curve, such as one made of
            ``ndi.document.to_table``. It is not changed.
        restrictToZeroTwo: Set an index below 0 to 0 and one above 2 to 2.
        responseTypeColumn: The column with 'mean' or 'F1'. Default: the one
            that ends in ``properties.response_type``.
        TuningCurveMeanColumn: The column with the responses, one array per
            row. Default: the one that ends in ``TC.mean``.
        rowPairConstantColumns: The columns that are equal in the two rows of
            a pair.

    Returns:
        The table with one more column, named as the responses but with
        ``.modulationIndex`` in place of ``.mean``.

    Raises:
        ValueError: If a column is missing, or more than one could be meant.
    """
    type_column = _column(T, responseTypeColumn, "properties.response_type")
    mean_column = _column(T, TuningCurveMeanColumn, "TC.mean")
    new_column = mean_column.replace(".mean", ".modulationIndex")
    if new_column == mean_column:
        raise ValueError(f'The name of the column "{mean_column}" does not have ".mean" in it.')
    if "base.datestamp" not in T.columns:
        raise ValueError('The required column "base.datestamp" is not present in the table.')
    missing = sorted(set(rowPairConstantColumns) - set(T.columns))
    if missing:
        raise ValueError(f"The grouping columns are missing from the table: {', '.join(missing)}")

    index = np.full(len(T), np.nan)
    is_mean, is_f1 = _is_type(T[type_column], "mean"), _is_type(T[type_column], "F1")
    keys = pd.Series(list(zip(*(T[c].astype(str) for c in rowPairConstantColumns), strict=True)))
    for key in keys.unique():
        here = (keys == key).to_numpy()
        means, f1s = np.flatnonzero(here & is_mean), np.flatnonzero(here & is_f1)
        if not means.size or not f1s.size:
            continue
        m, f = means[0], f1s[0]
        if means.size > 1 or f1s.size > 1:
            dates = {k: pd.Timestamp(T["base.datestamp"].iloc[k]) for k in (*means, *f1s)}
            m, f = min(
                ((m, f) for m in means for f in f1s), key=lambda p: abs(dates[p[0]] - dates[p[1]])
            )
        curves = [np.asarray(T[mean_column].iloc[k], dtype=float).ravel() for k in (m, f)]
        if not curves[0].size or not curves[1].size:
            continue
        mi = _modulation(*curves)
        index[[m, f]] = np.clip(mi, 0, 2) if restrictToZeroTwo else mi
    return T.assign(**{new_column: index})


def selectRowsByModulationIndex(  # noqa: N802
    T: pd.DataFrame,  # noqa: N803
    *,
    modulationIndexColumn: str = "",  # noqa: N803
    responseTypeColumn: str = "",  # noqa: N803
    allowMultipleModulationIndexFilters: bool = True,  # noqa: N803
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The rows with the F1 response of simple cells and the mean response of others.

    MATLAB equivalent: ndi.viz.selectRowsByModulationIndex

    Args:
        T: A table from :func:`modulationIndex`.
        modulationIndexColumn: The column with the index. Default: the one that
            ends in ``.TC.modulationIndex``.
        responseTypeColumn: The column with 'mean' or 'F1'. Default: the one
            that belongs to the column with the index.
        allowMultipleModulationIndexFilters: Use every column that ends in
            ``.TC.modulationIndex``, each with its own column of response
            types, and return the rows that any of them selects. The two
            arguments above are then ignored, with a warning.

    Returns:
        ``(T_out, T_F0, T_F1)``. ``T_out`` has the 'F1' rows where the index is
        1 or more and the 'mean' rows where it is less than 1. ``T_F0`` has
        the 'mean' rows and ``T_F1`` the 'F1' rows of every cell with an index,
        whatever its value.
    """
    if allowMultipleModulationIndexFilters:
        for name, value in (
            ("modulationIndexColumn", modulationIndexColumn),
            ("responseTypeColumn", responseTypeColumn),
        ):
            if value:
                warnings.warn(
                    f"{name} is ignored when allowMultipleModulationIndexFilters is True.",
                    stacklevel=2,
                )
        pairs = []
        for column in _columns(T, INDEX_SUFFIX):
            pairs.append((column, column.replace(INDEX_SUFFIX, TYPE_SUFFIX)))
            if pairs[-1][1] not in T.columns:
                raise ValueError(
                    f"Could not find response column {pairs[-1][1]} for modulation index "
                    f"column {column}."
                )
    else:
        column = _column(T, modulationIndexColumn, INDEX_SUFFIX)
        derived = column.replace(INDEX_SUFFIX, TYPE_SUFFIX)
        if not responseTypeColumn and derived in T.columns:
            responseTypeColumn = derived  # noqa: N806
        pairs = [(column, _column(T, responseTypeColumn, TYPE_SUFFIX))]

    out, f0, f1 = np.zeros((3, len(T)), dtype=bool)
    for index_column, type_column in pairs:
        mi = T[index_column].to_numpy(dtype=float)
        is_mean, is_f1 = _is_type(T[type_column], "mean"), _is_type(T[type_column], "F1")
        out |= ((mi >= 1) & is_f1) | ((mi < 1) & is_mean)
        f0 |= ~np.isnan(mi) & is_mean
        f1 |= ~np.isnan(mi) & is_f1
    return tuple(T[rows].reset_index(drop=True) for rows in (out, f0, f1))
