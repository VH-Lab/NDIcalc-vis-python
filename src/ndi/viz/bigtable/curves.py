"""Tables of the tuning curves of cells, with one row per cell.

MATLAB equivalents: ``+ndi/+viz/+bigtable/`` tuning_curve.m, tuning_curve2.m,
tuning_curve_struct.m, and tuning_curve_dir.m, tuning_curve_sf.m and
tuning_curve_tf.m with their versions 2
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd
from ndi.query import ndi_query

from .structs import dir_struct, element_struct, freq_struct
from .tables import _function, tc_table

__all__ = [
    "tuning_curve",
    "tuning_curve2",
    "tuning_curve_dir",
    "tuning_curve_dir2",
    "tuning_curve_sf",
    "tuning_curve_sf2",
    "tuning_curve_struct",
    "tuning_curve_tf",
    "tuning_curve_tf2",
]

MEAN_AND_F1 = ("mean", "F1")


def tuning_curve_struct(
    S: Any,  # noqa: N803
    element_name: str,
    element_ref: int,
    *,
    tuning_curve_search_string: str = "Temporal Frequency",
    fit_doc_type: str = "temporal_frequency_tuning_calc",
    fit_type_property: str = "temporal_frequency_tuning",
    element_type: str = "spikes",
    search_query: ndi_query | None = None,
    acceptable_response_types: Sequence[str] = MEAN_AND_F1,
) -> dict[str, Any]:
    """Find the tuning documents of cells, and the best one of each cell.

    MATLAB equivalent: ndi.viz.bigtable.tuning_curve_struct

    Args:
        S: The ndi session or dataset.
        element_name: Text in the name of the elements.
        element_ref: The reference number of the elements.
        tuning_curve_search_string: Text in the label of the independent
            variable of the tuning curves.
        fit_doc_type: The type of the documents with the results.
        fit_type_property: The part of these documents with the results.
        element_type: The type of the elements.
        search_query: Another ndi query that these documents must match.
        acceptable_response_types: The response types to use.

    Returns:
        A dict with one entry per element that has a result in each of
        ``element_docs``; ``best_fit_docs``, the document with the largest mean
        response, and ``best_stimulus_response_scalar_docs``; ``f1f0``, the F0
        and F1 responses of the best one; and ``individual_fit_docs`` and
        ``individual_response_scalar_docs``, where ``[i][k]`` is that of
        element i and response type k (None if there is none). ``options``
        holds the arguments.

    Raises:
        ValueError: If there are no such elements.
    """
    from ndi.fun.stimulus import f0_f1_responses, tuning_curve_to_response_type

    types = list(acceptable_response_types)
    element_docs = S.database_search(
        (ndi_query("element.type") == element_type)
        & ndi_query("element.name", "contains_string", element_name, "")
        & (ndi_query("element.reference") == element_ref)
    )
    if not element_docs:
        raise ValueError(
            f"No elements of type {element_type} found with name {element_name} "
            f"and reference {element_ref}."
        )
    query = ndi_query("").isa(fit_doc_type)
    if search_query is not None:
        query = query & search_query
    label = "stimulus_tuningcurve.independent_variable_label"
    curves = {
        d.id: d
        for d in S.database_search(
            ndi_query(label, "contains_string", tuning_curve_search_string, "")
        )
    }
    fits = []
    for doc in S.database_search(query):
        curve = curves.get(doc.dependency_value("stimulus_tuningcurve_id"))
        if curve is None:
            continue
        response_type, scalar_doc = tuning_curve_to_response_type(S, curve)
        if response_type in types:
            fits.append((doc, scalar_doc, types.index(response_type)))

    found: dict[str, list[Any]] = {
        name: []
        for name in (
            "best_fit_docs",
            "best_stimulus_response_scalar_docs",
            "individual_response_scalar_docs",
            "individual_fit_docs",
            "f1f0",
            "element_docs",
        )
    }
    n_types = 0
    for element_doc in element_docs:
        best, best_value = None, -np.inf
        fit_docs, scalar_docs = [None] * len(types), [None] * len(types)
        for doc, scalar_doc, k in fits:
            if doc.dependency_value("element_id") != element_doc.id:
                continue
            fit_docs[k], scalar_docs[k] = doc, scalar_doc
            n_types = max(n_types, k + 1)
            mean = doc.document_properties[fit_type_property]["tuning_curve"]["mean"]
            value = np.fmax.reduce(np.asarray(mean, dtype=float).ravel(), initial=-np.inf)
            if value > best_value:
                best, best_value = (doc, scalar_doc), value
        if best is None:
            continue
        found["element_docs"].append(element_doc)
        found["best_fit_docs"].append(best[0])
        found["best_stimulus_response_scalar_docs"].append(best[1])
        found["individual_fit_docs"].append(fit_docs)
        found["individual_response_scalar_docs"].append(scalar_docs)
        f0, f1 = (np.float64(v) for v in f0_f1_responses(S, best[0])[:2])
        with np.errstate(divide="ignore", invalid="ignore"):
            found["f1f0"].append(
                {
                    "f0": float(f0),
                    "f1": float(f1),
                    "f1f0_ratio": float(f1 / f0),
                    "f1f0_2f1overf1f0": float(2 * f1 / (f0 + f1)),
                }
            )
    for name in ("individual_fit_docs", "individual_response_scalar_docs"):
        found[name] = [docs[:n_types] for docs in found[name]]
    return {
        **found,
        "options": {
            "fit_doc_type": fit_doc_type,
            "fit_type_property": fit_type_property,
            "tuning_curve_search_string": tuning_curve_search_string,
            "element_type": element_type,
            "search_query": search_query,
            "acceptable_response_types": types,
        },
    }


def _tuning_curve(
    S: Any,  # noqa: N803
    element_name: str,
    element_ref: int,
    table_func: str | Callable,
    property_name: str,
    x_axis_name: str,
    test_prefix: str,
    options: dict[str, Any],
) -> pd.DataFrame:
    function = _function(table_func)
    docs = tuning_curve_struct(S, element_name, element_ref, **options)
    if not docs["best_fit_docs"]:
        raise ValueError("No matching tuning curves.")

    def results(name: str, fit_doc: Any, scalar_doc: Any, f1f0: dict) -> pd.DataFrame:
        made = function(
            fit_doc,
            scalar_doc,
            scalar_doc.document_properties["stimulus_response_scalar"]["response_type"],
            f1f0,
            property_name=property_name,
            x_axis_name=x_axis_name,
            prefix=f"{name}_{test_prefix}_",
        )
        return made if isinstance(made, pd.DataFrame) else pd.DataFrame([made])

    rows = []
    for i, element_doc in enumerate(docs["element_docs"]):
        element = element_struct(S, element_doc)
        f1f0 = docs["f1f0"][i]
        parts = [
            pd.DataFrame([element]),
            results(
                "best",
                docs["best_fit_docs"][i],
                docs["best_stimulus_response_scalar_docs"][i],
                f1f0,
            ),
        ]
        for k, fit_doc in enumerate(docs["individual_fit_docs"][i]):
            response_type = docs["options"]["acceptable_response_types"][k]
            if fit_doc is None:
                raise ValueError(
                    f"{element['element_full_name']} has no {options['fit_doc_type']} document "
                    f"of its {response_type} responses."
                )
            scalar_doc = docs["individual_response_scalar_docs"][i][k]
            parts.append(results(response_type, fit_doc, scalar_doc, f1f0))
        rows.append(pd.concat(parts, axis=1))
    return pd.concat(rows, ignore_index=True)


def tuning_curve(
    S: Any,  # noqa: N803
    element_name: str,
    element_ref: int,
    table_func: str | Callable,
    *,
    property_name: str,
    x_axis_name: str,
    test_prefix: str,
    **options: Any,
) -> pd.DataFrame:
    """A table of selected tuning results, with one row per cell.

    MATLAB equivalent: ndi.viz.bigtable.tuning_curve

    Args:
        S: The ndi session or dataset.
        element_name: Text in the name of the cells.
        element_ref: The reference number of the cells.
        table_func: The function that gives the results of one document, such
            as :func:`dir_struct` or :func:`freq_struct`, or its full name.
        property_name: The part of the documents with the results.
        x_axis_name: The field with the stimulus values.
        test_prefix: Part of the names of the columns.
        options: The options of :func:`tuning_curve_struct`.

    Returns:
        The columns of :func:`element_struct`; the results of the document with
        the largest response, whose names start with ``best_<test_prefix>_``;
        and the results for each response type, whose names start with, e.g.,
        ``mean_<test_prefix>_`` and ``F1_<test_prefix>_``.

    Raises:
        ValueError: If there are no results, or a cell does not have those of
            a response type that other cells have.
    """
    return _tuning_curve(
        S, element_name, element_ref, table_func, property_name, x_axis_name, test_prefix, options
    )


def tuning_curve2(
    S: Any,  # noqa: N803
    element_name: str,
    element_ref: int,
    table_func: str | Callable,
    *,
    property_name: str,
    x_axis_name: str,
    test_prefix: str,
    **options: Any,
) -> pd.DataFrame:
    """A table of tuning results, with one row per cell, from a function that makes tables.

    MATLAB equivalent: ndi.viz.bigtable.tuning_curve2

    As :func:`tuning_curve`, for a ``table_func`` such as :func:`tc_table`.
    """
    return _tuning_curve(
        S, element_name, element_ref, table_func, property_name, x_axis_name, test_prefix, options
    )


DIRECTION = {
    "fit_doc_type": "oridirtuning_calc",
    "fit_type_property": "orientation_direction_tuning",
    "property_name": "orientation_direction_tuning",
    "x_axis_name": "direction",
    "test_prefix": "DIR",
}
SPATIAL_FREQUENCY = {
    "fit_doc_type": "spatial_frequency_tuning_calc",
    "fit_type_property": "spatial_frequency_tuning",
    "property_name": "spatial_frequency_tuning",
    "x_axis_name": "spatial_frequency",
    "test_prefix": "sf",
}
TEMPORAL_FREQUENCY = {
    "fit_doc_type": "temporal_frequency_tuning_calc",
    "fit_type_property": "temporal_frequency_tuning",
    "property_name": "temporal_frequency_tuning",
    "x_axis_name": "temporal_frequency",
    "test_prefix": "tf",
}


def _with_condition(table: pd.DataFrame, condition_name: str) -> pd.DataFrame:
    return pd.concat(
        [pd.DataFrame({"condition_name": [condition_name] * len(table)}), table], axis=1
    )


def tuning_curve_dir(
    S: Any,  # noqa: N803
    element_name: str,
    element_ref: int,
    condition_name: str,
    tuning_curve_search_string: str = "angle",
    element_type: str = "spikes",
    acceptable_response_types: Sequence[str] = MEAN_AND_F1,
) -> pd.DataFrame:
    """A table of selected direction tuning results, with one row per cell.

    MATLAB equivalent: ndi.viz.bigtable.tuning_curve_dir

    Args:
        S: The ndi session or dataset.
        element_name: Text in the name of the cells.
        element_ref: The reference number of the cells.
        condition_name: The experimental condition, for the first column,
            ``condition_name``.
        tuning_curve_search_string: Text in the label of the independent
            variable of the tuning curves.
        element_type: The type of the elements.
        acceptable_response_types: The response types to use.
    """
    table = tuning_curve(
        S,
        element_name,
        element_ref,
        dir_struct,
        tuning_curve_search_string=tuning_curve_search_string,
        element_type=element_type,
        acceptable_response_types=acceptable_response_types,
        **DIRECTION,
    )
    return _with_condition(table, condition_name)


def tuning_curve_dir2(
    S: Any,  # noqa: N803
    element_name: str,
    element_ref: int,
    condition_name: str,
    tuning_curve_search_string: str = "angle",
    element_type: str = "spikes",
    acceptable_response_types: Sequence[str] = MEAN_AND_F1,
) -> pd.DataFrame:
    """A table of all direction tuning results, with one row per cell.

    MATLAB equivalent: ndi.viz.bigtable.tuning_curve_dir2

    The arguments are those of :func:`tuning_curve_dir`.
    """
    table = tuning_curve2(
        S,
        element_name,
        element_ref,
        tc_table,
        tuning_curve_search_string=tuning_curve_search_string,
        element_type=element_type,
        acceptable_response_types=acceptable_response_types,
        **DIRECTION,
    )
    return _with_condition(table, condition_name)


def tuning_curve_sf(
    S: Any,  # noqa: N803
    element_name: str,
    element_ref: int,
    condition_name: str,
    tuning_curve_search_string: str = "Spatial Frequency (best DIR)",
    element_type: str = "spikes",
    acceptable_response_types: Sequence[str] = MEAN_AND_F1,
) -> pd.DataFrame:
    """A table of selected spatial frequency tuning results, with one row per cell.

    MATLAB equivalent: ndi.viz.bigtable.tuning_curve_sf

    The arguments are those of :func:`tuning_curve_dir`.
    """
    table = tuning_curve(
        S,
        element_name,
        element_ref,
        freq_struct,
        tuning_curve_search_string=tuning_curve_search_string,
        element_type=element_type,
        acceptable_response_types=acceptable_response_types,
        **SPATIAL_FREQUENCY,
    )
    return _with_condition(table, condition_name)


def tuning_curve_sf2(
    S: Any,  # noqa: N803
    element_name: str,
    element_ref: int,
    condition_name: str,
    tuning_curve_search_string: str = "Spatial Frequency (best DIR)",
    element_type: str = "spikes",
    acceptable_response_types: Sequence[str] = MEAN_AND_F1,
) -> pd.DataFrame:
    """A table of all spatial frequency tuning results, with one row per cell.

    MATLAB equivalent: ndi.viz.bigtable.tuning_curve_sf2

    The arguments are those of :func:`tuning_curve_dir`.
    """
    table = tuning_curve2(
        S,
        element_name,
        element_ref,
        tc_table,
        tuning_curve_search_string=tuning_curve_search_string,
        element_type=element_type,
        acceptable_response_types=acceptable_response_types,
        **SPATIAL_FREQUENCY,
    )
    return _with_condition(table, condition_name)


def tuning_curve_tf(
    S: Any,  # noqa: N803
    element_name: str,
    element_ref: int,
    condition_name: str,
    tuning_curve_search_string: str = "Temporal_Frequency",
    element_type: str = "spikes",
    acceptable_response_types: Sequence[str] = MEAN_AND_F1,
) -> pd.DataFrame:
    """A table of selected temporal frequency tuning results, with one row per cell.

    MATLAB equivalent: ndi.viz.bigtable.tuning_curve_tf

    The arguments are those of :func:`tuning_curve_dir`.
    """
    table = tuning_curve(
        S,
        element_name,
        element_ref,
        freq_struct,
        tuning_curve_search_string=tuning_curve_search_string,
        element_type=element_type,
        acceptable_response_types=acceptable_response_types,
        **TEMPORAL_FREQUENCY,
    )
    return _with_condition(table, condition_name)


def tuning_curve_tf2(
    S: Any,  # noqa: N803
    element_name: str,
    element_ref: int,
    condition_name: str,
    tuning_curve_search_string: str = "Temporal_Frequency",
    element_type: str = "spikes",
    acceptable_response_types: Sequence[str] = MEAN_AND_F1,
) -> pd.DataFrame:
    """A table of all temporal frequency tuning results, with one row per cell.

    MATLAB equivalent: ndi.viz.bigtable.tuning_curve_tf2

    The arguments are those of :func:`tuning_curve_dir`.
    """
    table = tuning_curve2(
        S,
        element_name,
        element_ref,
        tc_table,
        tuning_curve_search_string=tuning_curve_search_string,
        element_type=element_type,
        acceptable_response_types=acceptable_response_types,
        **TEMPORAL_FREQUENCY,
    )
    return _with_condition(table, condition_name)
