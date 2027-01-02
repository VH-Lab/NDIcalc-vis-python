"""Stimulus responses, tuning curves and fits, by the purpose of the stimulus.

MATLAB equivalents: ``+ndi/+viz/+fun/`` stimuluspurpose2stimulusresponse.m,
stimuluspurpose2stimulusresponsequery.m, stimuluspurpose2tuning.m
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from functools import reduce
from operator import or_
from typing import Any

import pandas as pd
from ndi.query import ndi_query

__all__ = [
    "stimuluspurpose2stimulusresponse",
    "stimuluspurpose2stimulusresponsequery",
    "stimuluspurpose2tuning",
]

TERMS = "https://openminds.ebrains.eu/controlledTerms/"


def _any(queries: Iterable[ndi_query]) -> ndi_query:
    """A query for what matches any of QUERIES; for nothing, if there are none."""
    queries = list(queries)
    return reduce(or_, queries) if queries else ndi_query.none()


def _list(value: str | Sequence[str]) -> list[str]:
    return [value] if isinstance(value, str) else list(value)


def _join(left: pd.DataFrame, right: pd.DataFrame, left_on: str, right_on: str) -> pd.DataFrame:
    """MATLAB's join: LEFT with the columns of the one matching row of RIGHT."""
    keys = right[right_on]
    if keys.duplicated().any():
        raise ValueError(f"More than one row has the same {right_on}.")
    missing = ~left[left_on].isin(keys)
    if missing.any():
        raise ValueError(f"Rows with no {right_on} for their {left_on}: {int(missing.sum())}.")
    return left.merge(right, left_on=left_on, right_on=right_on, how="left").drop(columns=right_on)


def stimuluspurpose2stimulusresponsequery(
    S: Any, stimulus_purpose: str | Sequence[str]  # noqa: N803
) -> ndi_query:
    """A query for the stimulus responses in epochs with a certain purpose.

    MATLAB equivalent: ndi.viz.fun.stimuluspurpose2stimulusresponsequery

    Args:
        S: The ndi session or dataset.
        stimulus_purpose: The name of the purpose or approach, as in the
            'openminds' documents of the stimulator's epochs. If it is a list,
            an epoch must have all of them.

    Returns:
        The query. If no epoch has the purpose it finds nothing.

    Example:
        >>> q = stimuluspurpose2stimulusresponsequery(S, "Purpose: Assessing contrast tuning")
    """
    purposes = _list(stimulus_purpose) if stimulus_purpose else []
    if not purposes:
        return ndi_query.none()
    docs = S.database_search(
        _any(ndi_query("openminds.fields.name", "exact_string", p, "") for p in purposes)
        & _any(
            ndi_query("openminds.openminds_type", "exact_string", TERMS + term, "")
            for term in ("StimulationApproach", "StimulationPurpose")
        )
    )
    found = [(d.document_properties["openminds"]["fields"]["name"], d) for d in docs]
    epochs = set.intersection(
        *(
            {d.document_properties["epochid"]["epochid"] for n, d in found if n == p}
            for p in purposes
        )
    )
    return _any(
        ndi_query("stimulus_response.stimulator_epochid", "exact_string", epoch, "")
        for epoch in sorted(epochs)
    )


def stimuluspurpose2stimulusresponse(
    S: Any, stimulus_purpose: str | Sequence[str]  # noqa: N803
) -> list[Any]:
    """The stimulus response documents in epochs with a certain purpose.

    MATLAB equivalent: ndi.viz.fun.stimuluspurpose2stimulusresponse

    See :func:`stimuluspurpose2stimulusresponsequery`.
    """
    return S.database_search(stimuluspurpose2stimulusresponsequery(S, stimulus_purpose))


def stimuluspurpose2tuning(
    S: Any,  # noqa: N803
    purpose: str | Sequence[str],
    purpose_short: str | Sequence[str],
    independent_var: str,
    tuning_class: str,
    acceptable_response_types: str | Sequence[str],
) -> pd.DataFrame:
    """A table of the stimulus responses of a purpose, with their tuning curves and fits.

    MATLAB equivalent: ndi.viz.fun.stimuluspurpose2tuning

    Args:
        S: The ndi session or dataset.
        purpose: See :func:`stimuluspurpose2stimulusresponsequery`.
        purpose_short: Names of columns to add, which have the value 1 in every
            row, to tell the rows apart from those of other purposes.
        independent_var: Text in the label of the independent variable of the
            tuning curves.
        tuning_class: The type of the documents with the fits, e.g.
            ``'oridirtuning_calc'``.
        acceptable_response_types: The response type, e.g. ``'mean'``. As in
            MATLAB, only the first of several is found.

    Returns:
        One row per 'stimulus_response_scalar' document, with the columns
        ``stim_resp_id``, ``stim_resp_element_id``, ``stim_resp_type``,
        ``stim_epoch``, ``stim_resp_doc_index``, ``stim_resp_doc``,
        ``tune_doc_id``, ``tune_doc_index``, ``tune_doc``, ``fit_doc_id``,
        ``fit_doc_index``, ``fit_doc`` and those of ``purpose_short``. The
        numbers in the columns ``_index`` count the documents found from 1.

    Raises:
        ValueError: If a response does not have exactly one tuning curve, or a
            tuning curve not exactly one fit.
    """

    def depending_on(name: str, docs: list[Any]) -> ndi_query:
        return _any(ndi_query("").depends_on(name, d.id) for d in docs)

    first, *others = _list(acceptable_response_types)
    of_type = ndi_query("stimulus_response_scalar.response_type", "exact_string", first, "")
    for other in others:
        # MATLAB has the name of the field wrong here ("response_types")
        of_type = of_type | ndi_query(
            "stimulus_response_scalar.response_types", "exact_string", other, ""
        )
    responses = S.database_search(stimuluspurpose2stimulusresponsequery(S, purpose) & of_type)
    label = "stimulus_tuningcurve.independent_variable_label"
    curves = S.database_search(
        ndi_query(label, "contains_string", independent_var, "")
        & depending_on("stimulus_response_scalar_id", responses)
    )
    fits = S.database_search(
        depending_on("stimulus_tuningcurve_id", curves) & ndi_query("").isa(tuning_class)
    )

    response_table = pd.DataFrame(
        [
            (
                d.id,
                d.dependency_value("element_id"),
                d.document_properties["stimulus_response_scalar"]["response_type"],
                d.document_properties["stimulus_response"]["stimulator_epochid"],
                i,
                d,
            )
            for i, d in enumerate(responses, 1)
        ],
        columns=[
            "stim_resp_id",
            "stim_resp_element_id",
            "stim_resp_type",
            "stim_epoch",
            "stim_resp_doc_index",
            "stim_resp_doc",
        ],
    )
    curve_table = pd.DataFrame(
        [
            (d.id, d.dependency_value("stimulus_response_scalar_id"), i, d)
            for i, d in enumerate(curves, 1)
        ],
        columns=["tune_doc_id", "tune_stim_resp_dependency", "tune_doc_index", "tune_doc"],
    )
    fit_table = pd.DataFrame(
        [
            (d.id, d.dependency_value("stimulus_tuningcurve_id"), i, d)
            for i, d in enumerate(fits, 1)
        ],
        columns=["fit_doc_id", "fit_tuning_doc_dependency", "fit_doc_index", "fit_doc"],
    )
    table = _join(response_table, curve_table, "stim_resp_id", "tune_stim_resp_dependency")
    table = _join(table, fit_table, "tune_doc_id", "fit_tuning_doc_dependency")
    return table.assign(**dict.fromkeys(_list(purpose_short), 1.0))
