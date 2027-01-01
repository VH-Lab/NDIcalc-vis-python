"""The orientation and direction tuning calculator.

MATLAB equivalent: ``+ndi/+calc/+vis/oridir_tuning.m``
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from ndi.calc.tuning_fit import ndi_calc_tuning__fit
from ndi.document import ndi_document
from ndi.query import ndi_query

from vis.oridir import doublegaussianfunc
from vis.oridir.index import oridir_fitindexes, oridir_vectorindexes
from vis.speed.curves import _by_stimulus

from .speed import _plain

__all__ = ["oridir_tuning"]


class oridir_tuning(ndi_calc_tuning__fit):  # noqa: N801
    """Measure the orientation and direction tuning of tuning curves.

    MATLAB equivalent: ``ndi.calc.vis.oridir_tuning``

    Takes 'stimulus_tuningcurve' documents of responses to orientation or
    direction and makes 'oridirtuning_calc' documents, with vector index
    values, the significance of the responses, and a double Gaussian fit and
    its index values. Angles are compass degrees, as in the tuning curve.

    Example:
        >>> from ndi.calc.vis import oridir_tuning
        >>> from ndi.app.appdoc import DocExistsAction
        >>> docs = oridir_tuning(session).run(DocExistsAction.REPLACE)
    """

    #: The parameters [Rsp, Rp, Rn, Op, sigma] of the mock cells, one row per cell.
    mock_cells = np.array(
        [
            [0, 20, 10, 45, 30],  # 20 in the preferred direction, 10 in the opposite one
            [0, 20, 10, 45, 45],  # broader tuning
            [0, 20, 10, 45, 80],  # really broad tuning
            [10, 20, 10, 45, 30],  # large offset
            [10, 20, 19, 45, 30],  # hardly direction selective
            [0, 20, 10, 20, 45],  # other preferred directions
            [0, 20, 10, 10, 45],
        ]
    )

    def __init__(self, session: Any = None):
        super().__init__(session, "oridirtuning_calc", "oridirtuning_calc")
        self._name = "ndi.calc.vis.oridir_tuning"
        self.defaultParametersCanFunction = True
        self.numberOfSelfTests = len(self.mock_cells)

    def calculate(self, parameters: dict) -> list[ndi_document]:
        """Make the 'oridirtuning_calc' document of one tuning curve.

        Args:
            parameters: A dict with ``depends_on``, which names the
                'stimulus_tuningcurve_id', and ``input_parameters``, which is
                empty.

        Returns:
            A list with the document, or an empty list if the response to a
            stimulus is NaN.
        """
        tuning_docs = [
            doc
            for dependency in parameters["depends_on"]
            if dependency["name"] == "stimulus_tuningcurve_id"
            for doc in self._session.database_search(ndi_query("base.id") == dependency["value"])
        ]
        if len(tuning_docs) != 1:
            raise ValueError("Could not find stimulus tuning curve doc.")
        oridir_doc = self.calculate_oridir_indexes(tuning_docs[0])
        if oridir_doc is None:
            return []
        doc = ndi_document(
            "oridirtuning_calc",
            oridirtuning_calc=_plain(parameters),
            orientation_direction_tuning=oridir_doc.document_properties[
                "orientation_direction_tuning"
            ],
        )
        doc.setproperties(app=self.newdocument().document_properties["app"])
        doc.set_session_id(self._session.id())
        for name in ("element_id", "stimulus_tuningcurve_id"):
            doc.set_dependency_value(name, oridir_doc.dependency_value(name))
        return [doc]

    def default_search_for_input_parameters(self) -> dict:
        """The default input parameters and query."""
        parameters: dict[str, Any] = {"input_parameters": {}, "depends_on": []}
        parameters["query"] = self.default_parameters_query(parameters)
        return parameters

    def default_parameters_query(self, parameters_specification: dict) -> list[dict]:
        """The query that finds inputs: tuning curves of orientation, direction or angle."""
        label = "stimulus_tuningcurve.independent_variable_label"
        query = ndi_query("").isa("stimulus_tuningcurve") & (
            ndi_query.from_search(label, "contains_string", "Orientation", "")
            | ndi_query.from_search(label, "contains_string", "Direction", "")
            | ndi_query.from_search(label, "contains_string", "angle", "")
        )
        return [{"name": "stimulus_tuningcurve_id", "query": query}]

    def is_valid_dependency_input(self, name: str, value: str) -> bool:
        """Any input found by the query is valid."""
        return True

    def calculate_oridir_indexes(self, tuning_doc: ndi_document) -> ndi_document | None:
        """The 'orientation_direction_tuning' document of a tuning curve document.

        The responses are those of the tuning curve minus the control
        responses, trial by trial.

        Args:
            tuning_doc: The 'stimulus_tuningcurve' document.

        Returns:
            The document, or None, with a warning, if the mean response to a
            stimulus is NaN.
        """
        from vhlib.response_stats.neural_response_significance import neural_response_significance
        from vlt.data.cellarray2mat import cellarray2mat

        found = self._session.database_search(
            ndi_query("base.id") == tuning_doc.dependency_value("stimulus_response_scalar_id")
        )
        if len(found) != 1:
            raise ValueError("Could not find stimulus response scalar document.")
        response_doc = found[0]

        tuning_doc = _by_stimulus(tuning_doc)
        curve = tuning_doc.document_properties["stimulus_tuningcurve"]
        directions = np.asarray(curve["independent_variable_value"], dtype=float).ravel()
        raw = self._responses(curve, "individual_responses")
        control = self._responses(curve, "control_individual_responses")
        difference = [r - c for r, c in zip(raw, control, strict=True)]
        raw, control, individual = (
            [self._real(v) for v in values] for values in (raw, control, difference)
        )
        kept = [v[~np.isnan(v)] for v in difference]
        if any(v.size == 0 for v in kept):
            warnings.warn(
                "The mean response to a stimulus is NaN, so no document is made.", stacklevel=2
            )
            return None
        mean = np.array([self._real(np.mean(v)) for v in kept])
        stddev = np.array([np.std(v, ddof=1) if v.size > 1 else 0.0 for v in kept])
        stderr = stddev / np.sqrt([v.size for v in kept])

        response = {"curve": np.vstack([directions, mean, stddev, stderr]), "ind": individual}
        vi = oridir_vectorindexes(response)
        fi = oridir_fitindexes(response)
        blank = control[0]
        across_stims, across_stims_blank = neural_response_significance(
            {"ind": [v[~np.isnan(v)] for v in individual], "blankind": blank[~np.isnan(blank)]}
        )

        properties = {
            "properties": {
                "coordinates": "compass",
                "response_units": curve.get("response_units", ""),
                "response_type": response_doc.document_properties["stimulus_response_scalar"][
                    "response_type"
                ],
            },
            "tuning_curve": {
                "direction": directions,
                "mean": mean,
                "stddev": stddev,
                "stderr": stderr,
                # one row per trial, one column per stimulus
                "individual": cellarray2mat(individual),
                "raw_individual": cellarray2mat(raw),
                "control_individual": cellarray2mat(control),
            },
            "significance": {
                "visual_response_anova_p": across_stims_blank,
                "across_stimuli_anova_p": across_stims,
            },
            "vector": {
                "circular_variance": vi["ot_circularvariance"],
                "direction_circular_variance": vi["dir_circularvariance"],
                "Hotelling2Test": vi["ot_HotellingT2_p"],
                "orientation_preference": vi["ot_pref"],
                "direction_preference": vi["dir_pref"],
                "direction_hotelling2test": vi["dir_HotellingT2_p"],
                "dot_direction_significance": vi["dir_dotproduct_sig_p"],
                "half_low": vi["half_low"],
                "half_high": vi["half_high"],
                "fwhh": vi["fwhh"],
            },
            "fit": {
                "double_gaussian_parameters": fi["fit_parameters"],
                "double_gaussian_fit_angles": fi["fit"][0],
                "double_gaussian_fit_values": fi["fit"][1],
                "orientation_preferred_orthogonal_ratio": fi["ot_index"],
                "direction_preferred_null_ratio": fi["dir_index"],
                "orientation_preferred_orthogonal_ratio_rectified": fi["ot_index_rectified"],
                "direction_preferred_null_ratio_rectified": fi["dir_index_rectified"],
                "orientation_angle_preference": fi["dirpref"] % 180,
                "direction_angle_preference": fi["dirpref"],
                "hwhh": fi["tuning_width"],
            },
        }
        doc = ndi_document(
            "orientation_direction_tuning", orientation_direction_tuning=_plain(properties)
        )
        doc.set_session_id(self._session.id())
        doc.set_dependency_value("element_id", response_doc.dependency_value("element_id"))
        doc.set_dependency_value("stimulus_tuningcurve_id", tuning_doc.id)
        return doc

    @staticmethod
    def _responses(curve: dict, name: str) -> list[np.ndarray]:
        """The complex trial responses NAME of each stimulus of a tuning curve."""
        return [
            np.atleast_1d(np.asarray(real, dtype=float) + 1j * np.asarray(imaginary, dtype=float))
            for real, imaginary in zip(
                curve[f"{name}_real"], curve[f"{name}_imaginary"], strict=True
            )
        ]

    @staticmethod
    def _real(values: Any) -> Any:
        """VALUES as real numbers: the magnitudes if any has an imaginary part."""
        return np.abs(values) if np.any(np.imag(values) != 0) else np.real(values)

    def plot(
        self,
        doc: ndi_document,
        *,
        ax: Any = None,
        plot_tuning_curve_log: bool = False,
        suppress_x_label: bool = False,
        suppress_y_label: bool = False,
        suppress_title: bool = False,
    ) -> dict[str, Any]:
        """Plot the responses and the fit of an 'oridirtuning_calc' document.

        Draws the mean responses with their standard errors as error bars, the
        double Gaussian fit as a line and a dashed line at 0.

        Args:
            doc: The document.
            ax: The matplotlib axes to draw in. Default: the current axes.
            plot_tuning_curve_log: Add the log of the tuning curve to the title.
            suppress_x_label: Leave out the x label.
            suppress_y_label: Leave out the y label.
            suppress_title: Leave out the title.

        Returns:
            A dict of what was drawn: ``axes``, ``errorbar``, ``baseline`` and
            ``fitline``.
        """
        import matplotlib.pyplot as plt
        from ndi.database_fun import ndi_document2ndi_object
        from ndi.fun.calc import stimulus_tuningcurve_log

        ax = plt.gca() if ax is None else ax
        ot = doc.document_properties["orientation_direction_tuning"]
        curve, fit = ot["tuning_curve"], ot["fit"]
        h: dict[str, Any] = {"axes": ax}
        h["errorbar"] = ax.errorbar(
            curve["direction"], curve["mean"], curve["stderr"], fmt="none", ecolor="k", capsize=2
        )
        (h["baseline"],) = ax.plot([0, 360], [0, 0], "k--")
        (h["fitline"],) = ax.plot(
            fit["double_gaussian_fit_angles"], fit["double_gaussian_fit_values"], "k-"
        )
        if not suppress_x_label:
            ax.set_xlabel("Direction (\N{DEGREE SIGN})")
        if not suppress_y_label:
            units = ot["properties"]["response_units"]
            ax.set_ylabel(units if isinstance(units, str) else "")
        if not suppress_title:
            element = ndi_document2ndi_object(doc.dependency_value("element_id"), self._session)
            title = f"{element.elementstring()}.{element.type}; {ot['properties']['response_type']}"
            if plot_tuning_curve_log:
                title += "\n" + stimulus_tuningcurve_log(self._session, doc)
            ax.set_title(title, parse_math=False)
        ax.spines[["top", "right"]].set_visible(False)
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
            ``(param_struct, independent_variable, x, r)``. x has the
            directions, and its last value is NaN, for a blank stimulus with
            the response 0.
        """
        P = self.mock_cells[(index - 1) % len(self.mock_cells)]  # noqa: N806
        angles = np.arange(0.0, 360, 30)
        x = np.append(angles, np.nan)
        r = np.append(doublegaussianfunc(angles, P), 0)
        return {"sFrequency": 0.5, "tFrequency": 2}, ["angle"], x, r
