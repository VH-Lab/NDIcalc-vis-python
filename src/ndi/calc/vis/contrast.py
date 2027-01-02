"""The contrast tuning and contrast sensitivity calculators.

MATLAB equivalents: ``+ndi/+calc/+vis/`` contrast_tuning.m, contrast_sensitivity.m
"""

from __future__ import annotations

import os
import tempfile
import warnings
from typing import Any

import numpy as np
from ndi.app.appdoc import DocExistsAction
from ndi.calculator import ndi_calculator
from ndi.document import ndi_document
from ndi.query import ndi_query

from vis.contrast import naka_rushton_func
from vis.contrast.indexes import c50interpolated, fitindexes
from vis.speed.fits import _randomstream

from ._tuning import plot_responses, tuning_calculator
from .speed import _is_missing, _plain

__all__ = ["contrast_sensitivity", "contrast_tuning"]

#: The Naka-Rushton fits and how many parameters each has.
FITS = {"RB": 2, "RBN": 3, "RBNS": 4}


class contrast_tuning(tuning_calculator):  # noqa: N801
    """Fit Naka-Rushton functions to contrast tuning curves.

    MATLAB equivalent: ``ndi.calc.vis.contrast_tuning``

    Takes 'stimulus_tuningcurve' documents of responses to contrast and makes
    'contrasttuning_calc' documents, with fits of the Naka-Rushton function
    with 2 (RB), 3 (RBN) and 4 (RBNS) parameters and the index values of each.

    Example:
        >>> from ndi.calc.vis import contrast_tuning
        >>> from ndi.app.appdoc import DocExistsAction
        >>> docs = contrast_tuning(session).run(DocExistsAction.REPLACE)
    """

    matlab_name = "ndi.calc.vis.contrast_tuning"
    document_type = "contrasttuning_calc"
    result_type = "contrast_tuning"
    input_labels = ("contrast", "Contrast", "CONTRAST")
    # maximum response, C50, exponent N, saturation S
    mock_cells = (
        [10, 0.45, 1.5, 1],
        [10, 0.45, 1.5, 2],  # supersaturated
        [10, 0.45, 1.5, 0.5],  # unsaturated
        [20, 0.45, 1.5, 2],  # higher rate
        [5, 0.45, 1.5, 2],  # lower rate
        [10, 0.45, 1, 2],  # lower N
        [10, 0.45, 2, 2],  # higher N
        [10, 0.75, 1.5, 2],  # higher C50
        [10, 0.25, 1.5, 2],  # lower C50
    )

    def calculate(self, parameters: dict) -> list[ndi_document]:
        """Make the 'contrasttuning_calc' document of one tuning curve.

        Args:
            parameters: A dict with ``input_parameters``, of which there are
                none, and ``depends_on``, which names the
                'stimulus_tuningcurve_id'.
        """
        return self._calculator_document(parameters, self.calculate_contrast_indexes)

    def calculate_contrast_indexes(self, tuning_doc: ndi_document) -> ndi_document:
        """The 'contrast_tuning' document of a 'stimulus_tuningcurve' document."""
        result, resp = self._response(tuning_doc)
        curve = tuning_doc.document_properties["stimulus_tuningcurve"]
        contrast = np.ravel(curve["independent_variable_value"], order="F")
        result["tuning_curve"] = {
            "contrast": contrast,
            **result["tuning_curve"],
            "control_stddev": resp["blankresp"][1],
            "control_stderr": resp["blankresp"][2],
        }
        try:
            c50 = c50interpolated(contrast, resp["curve"][1])
        except IndexError:  # no response reaches half the maximum; MATLAB returns []
            c50 = []
        result["fitless"] = {"interpolated_c50": c50}
        fit: dict[str, Any] = {}
        for name, terms in FITS.items():
            fi = fitindexes(resp, terms)
            fitted = {
                "parameters": fi["fit_parameters"],
                "contrast": fi["fit"][0],
                "values": fi["fit"][1],
                "pref": fi["fit"][0, np.argmax(fi["fit"][1])],
                "empirical_c50": fi["empirical_C50"],
                "r2": fi["r2"],
                "relative_max_gain": fi["relative_max_gain"],
                "saturation_index": fi["saturation_index"],
                "sensitivity": fi["sensitivity"],
            }
            fit.update({f"naka_rushton_{name}_{k}": v for k, v in fitted.items()})
        result["fit"] = fit
        return self._result_document(tuning_doc, result)

    def plot(
        self,
        doc: ndi_document,
        *,
        ax: Any = None,
        Display_element_name: bool | int = True,  # noqa: N803
        suppress_x_label: bool = False,
        suppress_y_label: bool = False,
        suppress_title: bool = False,
    ) -> dict[str, Any]:
        """Plot the responses and the three fits.

        The fits are in shades of magenta, brighter with more parameters.

        Args:
            doc: A document of this calculator.
            ax: The matplotlib axes to draw in. Default: the current axes.
            Display_element_name: Whether the title is the name of the element.
            suppress_x_label: Leave out the x label.
            suppress_y_label: Leave out the y label.
            suppress_title: Leave out the title.

        Returns:
            A dict of what was drawn: ``axes``, ``baseline``, ``responses``,
            ``RB``, ``RBN``, ``RBNS``.
        """
        import matplotlib.pyplot as plt
        from ndi.database_fun import ndi_document2ndi_object

        ax = plt.gca() if ax is None else ax
        tuning = doc.document_properties["contrast_tuning"]
        curve, fit, properties = tuning["tuning_curve"], tuning["fit"], tuning["properties"]
        contrast = curve["contrast"]
        h = plot_responses(
            ax, contrast, curve["mean"], curve["stderr"], contrast, suppress_x_label, "Contrast"
        )
        for name, shade in zip(FITS, (0.33, 0.67, 1), strict=True):
            (h[name],) = ax.plot(
                fit[f"naka_rushton_{name}_contrast"],
                fit[f"naka_rushton_{name}_values"],
                color=(shade, 0, shade),
                linewidth=1.5,
            )
        if not suppress_y_label:
            ax.set_ylabel(
                f"Response ({properties['response_type']}, {properties['response_units']})"
            )
        if Display_element_name and not suppress_title:
            element = ndi_document2ndi_object(doc.dependency_value("element_id"), self._session)
            ax.set_title(element.elementstring(), parse_math=False)
        return h

    def generate_mock_parameters(
        self, scope: str, index: int
    ) -> tuple[dict[str, Any], list[str], np.ndarray, np.ndarray]:
        """The stimuli and responses of mock cell number INDEX.

        Args:
            scope: ``'highSNR'`` or ``'lowSNR'``; it does not change the cell.
            index: 1-based number of the cell. Numbers above
                ``numberOfSelfTests`` start again from the first.

        Returns:
            ``(param_struct, independent_variable, x, r)``. The last x is NaN,
            for a blank stimulus with the response 0.
        """
        rmax, c50, N, s = self.mock_cells[(index - 1) % len(self.mock_cells)]  # noqa: N806
        x = np.logspace(-1, 0, 10)
        r = rmax * naka_rushton_func(x, c50, N, s)
        return {"spatial_frequency": 0.5}, ["contrast"], np.append(x, np.nan), np.append(r, 0)


class contrast_sensitivity(ndi_calculator):  # noqa: N801
    """Contrast sensitivity against spatial frequency.

    MATLAB equivalent: ``ndi.calc.vis.contrast_sensitivity``

    For each stimulus presentation of an element that varied contrast and
    spatial frequency (the stimulus parameters ``contrast`` and ``sFrequency``),
    makes a 'contrastsensitivity_calc' document from the documents of
    :class:`contrast_tuning`, which has to be run first.

    Example:
        >>> from ndi.calc.vis import contrast_sensitivity
        >>> from ndi.app.appdoc import DocExistsAction
        >>> docs = contrast_sensitivity(session).run(DocExistsAction.REPLACE)
    """

    matlab_name = "ndi.calc.vis.contrast_sensitivity"
    document_type = "contrastsensitivity_calc"

    def __init__(self, session: Any = None):
        super().__init__(session, self.document_type, self.document_type)
        self._name = self.matlab_name
        self.numberOfSelfTests = 1

    def default_search_for_input_parameters(self) -> dict:
        """The default input parameters (there are none) and query."""
        parameters: dict[str, Any] = {"input_parameters": {}, "depends_on": []}
        parameters["query"] = self.default_parameters_query(parameters)
        return parameters

    def default_parameters_query(self, parameters_specification: dict) -> list[dict]:
        """The query that finds inputs: every document.

        Those that are not elements with stimulus responses give no result.
        """
        return [{"name": "element_id", "query": ndi_query("").isa("base")}]

    def calculate(self, parameters: dict) -> list[ndi_document]:
        """Make the 'contrastsensitivity_calc' documents of one element.

        Args:
            parameters: A dict with ``input_parameters``, of which there are
                none, and ``depends_on``, which names the 'element_id'.

        Returns:
            One document per stimulus presentation that varied contrast and
            spatial frequency (more than two values of each).

        Raises:
            ValueError: If a contrast tuning curve does not have exactly one
                'contrast_tuning' document.
        """
        from ndi.app.stimulus.tuning_response import ndi_app_stimulus_tuning__response
        from ndi.calc.stimulus.tuningcurve import ndi_calc_stimulus_tuningcurve

        search = self._session.database_search
        elements = [
            doc
            for dependency in parameters["depends_on"]
            if dependency["name"] == "element_id"
            for doc in search(ndi_query("base.id") == dependency["value"])
        ]
        if len(elements) != 1:
            raise ValueError("Could not find the element document.")
        element_id = elements[0].id
        scalars = search(
            ndi_query("").depends_on("element_id", element_id)
            & ndi_query("").isa("stimulus_response_scalar")
        )
        presentations = [doc.dependency_value("stimulus_presentation_id") for doc in scalars]

        values_of = ndi_calc_stimulus_tuningcurve(self._session).property_value_array
        docs = []
        for presentation_id in sorted(set(presentations)):
            here = [d for d, p in zip(scalars, presentations, strict=True) if p == presentation_id]
            if any(len(values_of(here[0], name)) <= 2 for name in ("contrast", "sFrequency")):
                continue
            is_modulated, index = 0, 0
            if len(here) > 1:
                is_modulated, _, _, _, mean_index, modulated_index = (
                    ndi_app_stimulus_tuning__response.modulated_or_mean(here)
                )
                if is_modulated == -1:
                    warnings.warn(
                        f"Skipping responses to stimulus presentation {presentation_id} because "
                        "we found more than one response and could not identify mean and "
                        "modulated response.",
                        stacklevel=2,
                    )
                    continue
                index = modulated_index if is_modulated else mean_index
            # as MATLAB: the index counts the responses to this presentation but
            # is applied to all responses, which differ if there are more presentations
            scalar = scalars[index]
            curves = self._contrast_curves(element_id, presentation_id, scalar)
            if curves is None:
                continue
            properties, tuning_ids = curves
            properties["is_modulated_response"] = is_modulated
            properties["response_type"] = "F1" if is_modulated else "mean"
            doc = ndi_document(
                self.document_type,
                contrastsensitivity_calc=_plain({**parameters, **properties, "depends_on": []}),
            )
            doc.setproperties(app=self.newdocument().document_properties["app"])
            doc.set_session_id(self._session.id())
            doc.set_dependency_value("element_id", element_id)
            doc.set_dependency_value("stimulus_presentation_id", presentation_id)
            doc.set_dependency_value("stimulus_response_scalar_id", scalar.id)
            for tuning_id in tuning_ids:
                doc.add_dependency_value_n("contrasttuning_id", tuning_id)
            docs.append(doc)
        return docs

    def _contrast_curves(
        self, element_id: str, presentation_id: str, scalar: ndi_document
    ) -> tuple[dict[str, Any], list[str]] | None:
        """The contrast tuning of each spatial frequency, side by side.

        Returns:
            ``(properties, ids)``: the properties of the output document, with
            one column per spatial frequency, and the ids of the
            'contrast_tuning' documents; or None if there is no tuning curve.
        """
        search = self._session.database_search
        label = "stimulus_tuningcurve.independent_variable_label"
        tuning_curves = search(
            ndi_query.from_search(label, "contains_string", "Contrast", "")
            & ndi_query("").depends_on("stimulus_response_scalar_id", scalar.id)
            & ndi_query("").isa("stimulus_tuningcurve")
        )
        if not tuning_curves:
            return None
        (presentation,) = search(ndi_query("base.id") == presentation_id)
        stimuli = presentation.document_properties["stimulus_presentation"]["stimuli"]

        frequencies, tunings, ids = [], [], []
        for curve in tuning_curves:
            found = search(
                ndi_query("").isa("contrast_tuning")
                & ndi_query("").depends_on("stimulus_tuningcurve_id", curve.id)
            )
            if len(found) > 1:
                raise ValueError(
                    "Found multiple contrast tuning property records for a single tuning curve."
                )
            if not found:
                raise ValueError(
                    "Found contrast tuning curve but no contrast tuning curve properties for "
                    f"element with id {element_id}"
                )
            stimid = int(np.ravel(curve.document_properties["stimulus_tuningcurve"]["stimid"])[0])
            stimulus = stimuli[stimid - 1]["parameters"]
            if "sFrequency" not in stimulus:
                raise ValueError("Expected spatial frequency information.")
            frequencies.append(stimulus["sFrequency"])
            tunings.append(found[0].document_properties["contrast_tuning"])
            ids.append(found[0].id)

        order = np.argsort(frequencies, kind="stable")
        tunings = [tunings[k] for k in order]
        properties: dict[str, Any] = {"spatial_frequencies": np.array(frequencies)[order]}
        for index in ("sensitivity", "relative_max_gain", "empirical_c50", "saturation_index"):
            for name in FITS:
                values = [t["fit"][f"naka_rushton_{name}_{index}"] for t in tunings]
                properties[f"{index}_{name}"] = np.array(values, dtype=float).T
        c50s = [t["fitless"]["interpolated_c50"] for t in tunings]
        properties["fitless_interpolated_c50"] = [np.nan if _is_missing(c) else c for c in c50s]
        for name in FITS:
            values = [t["fit"][f"naka_rushton_{name}_parameters"] for t in tunings]
            properties[f"parameters_{name}"] = np.array(values, dtype=float).T
        for name, source in (
            ("visual_response_p_bonferroni", "visual_response_anova_p"),
            ("response_varies_p_bonferroni", "across_stimuli_anova_p"),
        ):
            p = np.array([t["significance"][source] for t in tunings], dtype=float)
            properties[name] = np.nan if np.all(np.isnan(p)) else np.nanmin(p) * p.size
        return properties, ids

    def plot(
        self,
        doc: ndi_document,
        *,
        ax: Any = None,
        suppress_x_label: bool = False,
        suppress_y_label: bool = False,
    ) -> dict[str, Any]:
        """Plot the sensitivity at 5 standard deviations of the control response.

        From the fits with 2 (green circles), 3 (blue diamonds) and 4 (magenta
        squares) parameters. The lines are dashed if the element has no
        significant visual response.

        Args:
            doc: A document of this calculator.
            ax: The matplotlib axes to draw in. Default: the current axes.
            suppress_x_label: Leave out the x label.
            suppress_y_label: Leave out the y label.

        Returns:
            A dict of what was drawn: ``axes``, ``baseline``, ``RB``, ``RBN``,
            ``RBNS``.
        """
        import matplotlib.pyplot as plt

        ax = plt.gca() if ax is None else ax
        cs = doc.document_properties["contrastsensitivity_calc"]
        frequencies = np.ravel(cs["spatial_frequencies"])
        p = cs["visual_response_p_bonferroni"]
        linestyle = "-" if p is not None and p < 0.05 else "--"
        h: dict[str, Any] = {"axes": ax}
        (h["baseline"],) = ax.plot(
            [frequencies.min(), frequencies.max()], [0, 0], "k--", linewidth=1
        )
        for name, marker, color in (("RB", "o", "lime"), ("RBN", "d", "b"), ("RBNS", "s", "m")):
            sensitivity = np.asarray(cs[f"sensitivity_{name}"], dtype=float)
            (h[name],) = ax.plot(
                frequencies,
                sensitivity.reshape(-1, frequencies.size)[4],
                color=color,
                marker=marker,
                markerfacecolor="none",
                linestyle=linestyle,
                linewidth=1.5,
            )
        if not suppress_x_label:
            ax.set_xlabel("Spatial frequency")
        if not suppress_y_label:
            ax.set_ylabel("Sensitivity")
        ax.set_xscale("log")
        ax.spines[["top", "right"]].set_visible(False)
        return h

    def generate_mock_docs(
        self,
        scope: str,
        number_of_tests: int,
        *,
        specific_test_inds: list[int] | None = None,
        RandomSeed: int | str | None = "shuffle",  # noqa: N803
    ) -> tuple[list[Any], list[Any], list[Any]]:
        """Make a mock cell in the session, and run both contrast calculators on it.

        The cell responds to three spatial frequencies, 0.05, 0.1 and 0.2, with
        maximum responses of 10, 5 and 1, a C50 of 0.3 and an exponent of 2.

        Args:
            scope: ``'highSNR'`` (noise of 0.1) or ``'lowSNR'`` (noise of 1).
            number_of_tests: Number of tests; every test has the same cell.
            specific_test_inds: The 1-based numbers of the tests to run.
                Default: all.
            RandomSeed: Seed of the noise: an integer, ``'shuffle'`` or None.
                See ``vis.speed.fit``.

        Returns:
            ``(docs, doc_output, doc_expected_output)``, lists with one entry
            per test: the documents made, the output of this calculator, and
            None. (The expected documents are stored in NDIcalc-vis-matlab.)
        """
        if scope not in ("highSNR", "lowSNR"):
            raise ValueError("scope must be 'highSNR' or 'lowSNR'.")
        noise = 1.0 if scope == "lowSNR" else 0.1
        stream = _randomstream(RandomSeed)
        docs: list[Any] = [None] * number_of_tests
        outputs: list[Any] = [None] * number_of_tests
        for i in range(number_of_tests):
            if specific_test_inds and i + 1 not in specific_test_inds:
                continue
            docs[i] = self._mock_cell(noise, stream)
            contrast_tuning(self._session).run(DocExistsAction.REPLACE)
            parameters = self.default_search_for_input_parameters()
            parameters["query"][0]["query"] = ndi_query("element.type") == "spikes"
            self.run(DocExistsAction.REPLACE, parameters)
            found = self._session.database_search(ndi_query("").isa("contrastsensitivity_calc"))
            if not found:
                raise RuntimeError("No output document generated.")
            outputs[i] = found[0]
        return docs, outputs, [None] * number_of_tests

    def _mock_cell(self, noise: float, stream: Any) -> list[ndi_document]:
        """The documents of a mock cell: its element, stimuli, responses, tuning curves."""
        from ndi.database_fun import write_presentation_time_structure
        from ndi.element_timeseries import ndi_element_timeseries
        from ndi.mock import subject_stimulator_neuron

        S = self._session  # noqa: N806
        mock = subject_stimulator_neuron(S)
        cell, stimulator = mock["spikes"], mock["stimulator"]
        control = ndi_element_timeseries(
            session=S,
            name="mock_control",
            reference=mock["ref_num"],
            type="stimulus_control",
            underlying_element=None,
            direct=False,
            subject_id=mock["subject"].id,
        )
        docs = [mock["subject"]]
        for element in (stimulator, cell, control):
            docs.append(element.newdocument())
            if not S.database_search(ndi_query("base.id") == element.id):
                S.database_add(docs[-1])

        def add(document_type: str, dependencies: dict, **properties: Any) -> ndi_document:
            doc = S.newdocument(document_type, **properties)
            for name, value in dependencies.items():
                doc.set_dependency_value(name, value)
            docs.append(doc)
            return doc

        contrasts = np.arange(11) / 10
        stimuli = [
            {"parameters": {"sFrequency": f, "contrast": c, "is_blank": 0}}
            for f in (0.05, 0.1, 0.2)
            for c in contrasts.tolist()
        ] + [{"parameters": {"sFrequency": [], "contrast": [], "is_blank": 1}}]
        times = [
            {
                "clocktype": "dev_local_time",
                "stimopen": onset,
                "onset": onset,
                "offset": onset + 2,
                "stimclose": onset + 2,
                "stimevents": [[onset, 1]],
            }
            for onset in range(0, 3 * len(stimuli), 3)
        ]
        handle, filename = tempfile.mkstemp(suffix=".bin", prefix="presentation_time_")
        os.close(handle)
        write_presentation_time_structure(filename, times)
        presentation = add(
            "stimulus_presentation",
            {"stimulus_element_id": stimulator.id},
            stimulus_presentation={
                "stimuli": stimuli,
                "presentation_order": list(range(1, len(stimuli) + 1)),
            },
        )
        presentation.add_file("presentation_time.bin", filename)
        S.database_add(presentation)
        scalar_parameters = add("stimulus_response_scalar_parameters", {})
        S.database_add(scalar_parameters)
        scalar = add(
            "stimulus_response_scalar",
            {
                "element_id": cell.id,
                "stimulus_presentation_id": presentation.id,
                "stimulator_id": stimulator.id,
                "stimulus_control_id": control.id,
                "stimulus_response_scalar_parameters_id": scalar_parameters.id,
            },
            **{"stimulus_response_scalar.response_type": "mean"},
        )
        S.database_add(scalar)

        n = contrasts.size
        for j, maximum in enumerate((10, 5, 1)):
            mean = maximum * contrasts**2 / (0.3**2 + contrasts**2)
            zeros = [0.0] * n
            no_responses = np.zeros((n, 5)).tolist()
            curve = {
                "independent_variable_label": ["Contrast"],
                "independent_variable_value": contrasts.tolist(),
                "stimid": list(range(j * n + 1, (j + 1) * n + 1)),
                "stimulus_presentation_number": 1,
                "response_units": "Hz",
                "response_mean": mean.tolist(),
                "response_stddev": (mean * noise).tolist(),
                "response_stderr": (mean * noise * 0.5).tolist(),
                "individual_responses_real": (
                    mean[:, None] + noise * stream.standard_normal((n, 5))
                ).tolist(),
                "individual_responses_imaginary": no_responses,
                "control_stimid": len(stimuli),
                "control_response_mean": zeros,
                "control_response_stddev": zeros,
                "control_response_stderr": zeros,
                "control_individual_responses_real": no_responses,
                "control_individual_responses_imaginary": no_responses,
            }
            S.database_add(
                add(
                    "stimulus_tuningcurve",
                    {"element_id": cell.id, "stimulus_response_scalar_id": scalar.id},
                    stimulus_tuningcurve=curve,
                )
            )
        return docs
