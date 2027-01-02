"""Tables of elements, and of everything in a document.

MATLAB equivalents: ``+ndi/+viz/+bigtable/`` element_subject.m,
prependvarnames.m, stimtunefitT2features.m, tc_table.m
"""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
from typing import Any

import pandas as pd
from ndi.query import ndi_query

from ..fun.purpose import _join

__all__ = ["element_subject", "prependvarnames", "stimtunefitT2features", "tc_table"]


def _function(function: str | Callable) -> Callable:
    """FUNCTION, or the function with that full name."""
    if callable(function):
        return function
    module, _, name = function.rpartition(".")
    return getattr(import_module(module), name)


def element_subject(S: Any, element_type: str) -> pd.DataFrame:  # noqa: N803
    """A table of the elements of one type and their subjects.

    MATLAB equivalent: ndi.viz.bigtable.element_subject

    Args:
        S: The ndi session or dataset.
        element_type: The type of the elements, e.g. ``'spikes'``.

    Raises:
        ValueError: If a subject is not in the database.
    """
    elements = []
    for doc in S.database_search(ndi_query("element.type") == element_type):
        e = doc.document_properties
        elements.append(
            (
                f"{e['element']['name']} | {e['element']['reference']}",
                e["element"]["name"],
                e["element"]["reference"],
                e["element"]["ndi_element_class"],
                e["base"]["id"],
                e["element"]["type"],
                e["base"]["session_id"],
                doc.dependency_value("subject_id"),
            )
        )
    element_table = pd.DataFrame(
        elements,
        columns=[
            "element_full_name",
            "element_name",
            "element_reference",
            "element_class",
            "element_doc_id",
            "element_type",
            "element_session_id",
            "element_subject_id",
        ],
    )
    subject_table = pd.DataFrame(
        [
            (doc.document_properties["subject"]["local_identifier"], doc.id)
            for doc in S.database_search(ndi_query("").isa("subject"))
        ],
        columns=["subject_name", "subject_id"],
    )
    return _join(element_table, subject_table, "element_subject_id", "subject_id")


def prependvarnames(T: pd.DataFrame, prefix: str) -> pd.DataFrame:  # noqa: N803
    """The table T with PREFIX before the name of every column.

    MATLAB equivalent: ndi.viz.bigtable.prependvarnames
    """
    return T.add_prefix(prefix)


def stimtunefitT2features(  # noqa: N802
    stimtunefit_table: pd.DataFrame, tablefunc: str | Callable
) -> pd.DataFrame:
    """Add the results of the fits to a table of documents.

    MATLAB equivalent: ndi.viz.bigtable.stimtunefitT2features

    Args:
        stimtunefit_table: A table from ``ndi.viz.fun.stimuluspurpose2tuning``.
        tablefunc: The function that gives the results of one document, such as
            :func:`dir_struct` or :func:`contrast_struct`, or its full name.
            It is called with None for the F1 and F0 responses.
    """
    function = _function(tablefunc)
    rows = [
        function(row.fit_doc, row.stim_resp_doc, row.stim_resp_type, None)
        for row in stimtunefit_table.itertuples()
    ]
    return pd.concat([stimtunefit_table.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def tc_table(
    tuning_doc: Any,
    stimulus_response_doc: Any,
    response_type: str,
    f1f0_struct: dict[str, float],
    *,
    prefix: str = "",
    property_name: str = "",
    x_axis_name: str = "",
) -> pd.DataFrame:
    """Everything in a tuning document and its stimulus response document, in one row.

    MATLAB equivalent: ndi.viz.bigtable.tc_table

    Args:
        tuning_doc: The document with the results of a calculator.
        stimulus_response_doc: The 'stimulus_response_scalar' document it was
            made from. The names of its columns start with ``resp_``.
        response_type: Not used.
        f1f0_struct: A dict with ``f0``, ``f1``, ``f1f0_ratio`` and
            ``f1f0_2f1overf1f0``.
        prefix: Text to put before the name of every column.
        property_name: Not used.
        x_axis_name: Not used.
    """
    table = pd.concat(
        [
            tuning_doc.to_table(),
            stimulus_response_doc.to_table().add_prefix("resp_"),
            pd.DataFrame([f1f0_struct]),
        ],
        axis=1,
    )
    return table.add_prefix(prefix)
