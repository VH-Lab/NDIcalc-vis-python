"""What the calculators of one-dimensional tuning curves share."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from ndi.calc.tuning_fit import ndi_calc_tuning__fit
from ndi.document import ndi_document
from ndi.query import ndi_query

from vis.speed.curves import _by_stimulus, _control_subtracted

from .speed import _plain


def response_structure(tuning_doc: ndi_document) -> dict[str, Any]:
    """The VH lab response structure of a tuning curve document.

    As MATLAB's ``tuningcurvedoc2vhlabrespstruct``: ``ind`` has the responses
    minus the control responses, and the standard deviation in ``blankresp``
    divides by n-1. (NDI-python's function of that name does neither.)
    """
    from ndi.app.stimulus.tuning_response import ndi_app_stimulus_tuning__response
    from vlt.stats.stderr import stderr

    tuning_doc = _by_stimulus(tuning_doc)
    curve = tuning_doc.document_properties["stimulus_tuningcurve"]
    resp = ndi_app_stimulus_tuning__response.tuningcurvedoc2vhlabrespstruct(tuning_doc)
    resp["ind"] = _control_subtracted(curve)
    blank = np.asarray(resp["blankind"], dtype=float).ravel()
    if blank.size > 1:
        resp["blankresp"] = [
            float(np.mean(blank)),
            float(np.std(blank, ddof=1)),
            float(stderr(blank)),
        ]
    elif blank.size == 1:
        resp["blankresp"] = [float(blank[0]), 0.0, 0.0]
    resp["spont"] = resp["blankresp"]
    return resp


class tuning_calculator(ndi_calc_tuning__fit):  # noqa: N801
    """A calculator whose input is one 'stimulus_tuningcurve' document."""

    #: Name of the class in MATLAB, recorded as the app of each document.
    matlab_name = ""
    document_type = ""
    #: The document type that holds the results; document_type builds on it.
    result_type = ""
    #: An input has one of these in its independent_variable_label.
    input_labels: tuple[str, ...] = ()
    #: The parameters of the mock cells, one per cell.
    mock_cells: Any = ()

    def __init__(self, session: Any = None):
        super().__init__(session, self.document_type, self.document_type)
        self._name = self.matlab_name
        self.defaultParametersCanFunction = True
        self.numberOfSelfTests = len(self.mock_cells)

    def default_search_for_input_parameters(self) -> dict:
        """The default input parameters (there are none) and query."""
        parameters: dict[str, Any] = {"input_parameters": {}, "depends_on": []}
        parameters["query"] = self.default_parameters_query(parameters)
        return parameters

    def default_parameters_query(self, parameters_specification: dict) -> list[dict]:
        """The query that finds inputs: tuning curves with one of ``input_labels``."""
        field = "stimulus_tuningcurve.independent_variable_label"
        first, *others = (
            ndi_query.from_search(field, "contains_string", label, "")
            for label in self.input_labels
        )
        for other in others:
            first = first | other
        query = ndi_query("").isa("stimulus_tuningcurve") & first
        return [{"name": "stimulus_tuningcurve_id", "query": query}]

    def is_valid_dependency_input(self, name: str, value: str) -> bool:
        """Any input found by the query is valid."""
        return True

    def _calculator_document(
        self, parameters: dict, calculate_indexes: Callable[[ndi_document], ndi_document]
    ) -> list[ndi_document]:
        """The output document of the input that PARAMETERS names."""
        found = [
            doc
            for dependency in parameters["depends_on"]
            if dependency["name"] == "stimulus_tuningcurve_id"
            for doc in self._session.database_search(ndi_query("base.id") == dependency["value"])
        ]
        if len(found) != 1:
            raise ValueError("Could not find the stimulus_tuningcurve document.")
        result = calculate_indexes(found[0]).document_properties[self.result_type]
        doc = ndi_document(
            self.document_type,
            **{self.document_type: _plain(parameters), self.result_type: result},
        )
        doc.setproperties(app=self.newdocument().document_properties["app"])
        return [self._with_dependencies(doc, found[0])]

    def _result_document(self, tuning_doc: ndi_document, result: dict) -> ndi_document:
        """RESULT as a document of ``result_type``."""
        doc = ndi_document(self.result_type, **{self.result_type: _plain(result)})
        return self._with_dependencies(doc, tuning_doc)

    def _with_dependencies(self, doc: ndi_document, tuning_doc: ndi_document) -> ndi_document:
        doc.set_session_id(self._session.id())
        doc.set_dependency_value("element_id", tuning_doc.dependency_value("element_id"))
        doc.set_dependency_value("stimulus_tuningcurve_id", tuning_doc.id)
        return doc

    def _response(self, tuning_doc: ndi_document) -> tuple[dict[str, Any], dict[str, Any]]:
        """What every result document has, and the VH lab response structure.

        Returns:
            ``(common, resp)``, with common a dict of ``properties``,
            ``tuning_curve`` (``mean``, ``stddev``, ``stderr``, ``individual``;
            the caller adds the rest) and ``significance``.
        """
        from vhlib.response_stats.neural_response_significance import neural_response_significance
        from vlt.data.cellarray2mat import cellarray2mat

        found = self._session.database_search(
            ndi_query("base.id") == tuning_doc.dependency_value("stimulus_response_scalar_id")
        )
        if len(found) != 1:
            raise ValueError("Could not find stimulus response scalar document.")
        scalar = found[0].document_properties["stimulus_response_scalar"]
        resp = response_structure(tuning_doc)

        # MATLAB's anova1 leaves out missing trials
        groups = {"ind": [v[~np.isnan(v)] for v in resp["ind"]]}
        blank = np.asarray(resp["blankind"], dtype=float).ravel()
        groups["blankind"] = blank[~np.isnan(blank)]
        across_stims, across_stims_blank = neural_response_significance(groups)
        return {
            "properties": {
                "response_units": tuning_doc.document_properties["stimulus_tuningcurve"].get(
                    "response_units", ""
                ),
                "response_type": scalar["response_type"],
            },
            "tuning_curve": {
                "mean": resp["curve"][1],
                "stddev": resp["curve"][2],
                "stderr": resp["curve"][3],
                "individual": cellarray2mat(resp["ind"]),
            },
            "significance": {
                "visual_response_anova_p": across_stims_blank,
                "across_stimuli_anova_p": across_stims,
            },
        }, resp


def plot_responses(
    ax: Any, x: Any, mean: Any, stderr: Any, baseline: Any, suppress_x_label: bool, x_label: str
) -> dict[str, Any]:
    """Draw a dashed line at 0 over the range of BASELINE, and the responses."""
    h: dict[str, Any] = {"axes": ax}
    (h["baseline"],) = ax.plot([np.min(baseline), np.max(baseline)], [0, 0], "k--", linewidth=1)
    order = np.argsort(x, kind="stable")
    h["responses"] = ax.errorbar(
        *(np.asarray(v, dtype=float)[order] for v in (x, mean, stderr)),
        color="k",
        linewidth=1,
        linestyle="none",
    )
    if not suppress_x_label:
        ax.set_xlabel(x_label)
    ax.spines[["top", "right"]].set_visible(False)
    return h
