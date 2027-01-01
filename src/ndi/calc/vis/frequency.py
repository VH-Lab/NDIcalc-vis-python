"""The spatial and temporal frequency tuning calculators.

MATLAB equivalents: ``+ndi/+calc/+vis/`` spatial_frequency_tuning.m,
temporal_frequency_tuning.m
"""

from __future__ import annotations

from typing import Any

import numpy as np
from ndi.document import ndi_document

from vis.frequency import (
    dog,
    movshon2005_func,
    spatial_frequency_analysis,
    temporal_frequency_analysis,
)

from ._tuning import plot_responses, tuning_calculator

__all__ = ["spatial_frequency_tuning", "temporal_frequency_tuning"]


class _frequency_calculator(tuning_calculator):  # noqa: N801
    """What the two frequency tuning calculators share."""

    #: 'spatial_frequency' or 'temporal_frequency'
    variable = ""
    #: The parameters that stay the same for all stimuli of the mock cells.
    mock_parameters: dict[str, float]
    _analysis: Any

    def _calculate_indexes(self, tuning_doc: ndi_document) -> ndi_document:
        result, resp = self._response(tuning_doc)
        curve = tuning_doc.document_properties["stimulus_tuningcurve"]
        result["tuning_curve"] = {
            self.variable: np.ravel(curve["independent_variable_value"], order="F"),
            **result["tuning_curve"],
            "control_mean": curve["control_response_mean"],
            "control_stddev": curve["control_response_stddev"],
            "control_stderr": curve["control_response_stderr"],
            "control_mean_stddev": resp["blankresp"][1],
            "control_mean_stderr": resp["blankresp"][2],
        }
        props = self._analysis(resp)
        if np.any(resp["curve"][1] < 0):
            resp["curve"][1] = np.abs(resp["curve"][1])
            props_abs = self._analysis(resp)
        else:
            props_abs = props
        return self._result_document(tuning_doc, {**result, **props, "abs": props_abs})

    def plot(
        self,
        doc: ndi_document,
        *,
        ax: Any = None,
        useAbsolute: bool | int = False,  # noqa: N803
        suppress_x_label: bool = False,
        suppress_y_label: bool = False,
    ) -> dict[str, Any]:
        """Plot the responses and the fits.

        The fits are the difference of Gaussians (magenta) and the function of
        Movshon et al. (2005) without (blue) and with (green) a constant. They
        are dashed if the cell has no significant visual response.

        Args:
            doc: A document of this calculator.
            ax: The matplotlib axes to draw in. Default: the current axes.
            useAbsolute: Plot the absolute value of the mean responses, and the
                fits to it.
            suppress_x_label: Leave out the x label.
            suppress_y_label: Leave out the y label.

        Returns:
            A dict of what was drawn: ``axes``, ``baseline``, ``responses``,
            ``fit_dog``, ``fit_movshon``, ``fit_movshon_c``.
        """
        import matplotlib.pyplot as plt

        ax = plt.gca() if ax is None else ax
        tuning = doc.document_properties[self.result_type]
        curve, fits = tuning["tuning_curve"], tuning["abs"] if useAbsolute else tuning
        h = plot_responses(
            ax,
            curve[self.variable],
            np.abs(curve["mean"]) if useAbsolute else curve["mean"],
            curve["stderr"],
            tuning["fit_spline"]["values"],
            suppress_x_label,
            self.variable.replace("_", " ").capitalize(),
        )
        ax.set_xscale("log")
        p = tuning["significance"]["visual_response_anova_p"]
        linestyle = "-" if p is not None and p < 0.05 else "--"
        for name, color, width, label in (
            ("fit_dog", "m", 0.5, "difference-of-Gaussians fit"),
            ("fit_movshon", "b", 2, "Movshon et al. 2005 fit"),
            ("fit_movshon_c", "g", 1.5, "Movshon et al. 2005 fit, with constant term"),
        ):
            (h[name],) = ax.plot(
                fits[name]["values"],
                fits[name]["fit"],
                color=color,
                linestyle=linestyle,
                linewidth=width,
                label=label,
            )
        if not suppress_y_label:
            properties = tuning["properties"]
            ax.set_ylabel(
                f"Response ({properties['response_type']}, {properties['response_units']})"
            )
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
        function, P = self.mock_cells[(index - 1) % len(self.mock_cells)]  # noqa: N806
        x = np.logspace(-2, np.log10(60), 100)
        return (
            dict(self.mock_parameters),
            [self.variable],
            np.append(x, np.nan),
            np.append(function(x, P), 0),
        )


class spatial_frequency_tuning(_frequency_calculator):  # noqa: N801
    """Fit frequency response functions to spatial frequency tuning curves.

    MATLAB equivalent: ``ndi.calc.vis.spatial_frequency_tuning``

    Takes 'stimulus_tuningcurve' documents of responses to spatial frequency
    and makes 'spatial_frequency_tuning_calc' documents, with the indexes and
    fits of ``vis.frequency.spatial_frequency_analysis`` for the responses and,
    in ``abs``, for their absolute values.

    Example:
        >>> from ndi.calc.vis import spatial_frequency_tuning
        >>> from ndi.app.appdoc import DocExistsAction
        >>> docs = spatial_frequency_tuning(session).run(DocExistsAction.REPLACE)
    """

    matlab_name = "ndi.calc.vis.spatial_frequency_tuning"
    document_type = "spatial_frequency_tuning_calc"
    result_type = "spatial_frequency_tuning"
    variable = "spatial_frequency"
    input_labels = (
        "Spatial_Frequency",
        "spatial_frequency",
        "SPATIAL_FREQUENCY",
        "Spatial Frequency",
        "spatial frequency",
        "SPATIAL FREQUENCY",
    )
    _analysis = staticmethod(spatial_frequency_analysis)
    mock_parameters = {"temporal_frequency": 2}
    mock_cells = (
        (dog, [1, 1, 0, 1]),  # one Gaussian
        (movshon2005_func, [10, 5, 12, 1]),
        (movshon2005_func, [10, 5, 12, 1, -1]),
        (dog, [1, 1, 0.5, 1]),
        (dog, [1, 1, 0.5, 2]),
        (dog, [1, 1, 2, 0.5]),
        (dog, [1, 1, 1, 0.5]),
        (dog, [2, 1, 2, 0.5]),
        (dog, [1, 2, 1, 1]),
        (dog, [1, 2, -1, 1]),
        (movshon2005_func, [10, 10, 12, 1, -1]),
        (movshon2005_func, [10, 20, 12, 1, -1]),
        (movshon2005_func, [10, 10, 18, 1, -1]),
        (movshon2005_func, [10, 10, 6, 1, -1]),
        (movshon2005_func, [10, 10, 6, 2, -1]),
        (movshon2005_func, [10, 10, 6, 5, -1]),
        (movshon2005_func, [10, 10, 6, 0.5, -1]),
        (movshon2005_func, [10, 10, 6, 0.5, 1]),
        (movshon2005_func, [10, 10, 6, 0.5, 0]),
        (movshon2005_func, [20, 10, 6, 0.5, -0.5]),
        (movshon2005_func, [20, 10, 0, 0.5, -0.5]),  # corner frequency 0
        (movshon2005_func, [20, 10, 6, 0, -5]),  # slope 0
    )

    def calculate(self, parameters: dict) -> list[ndi_document]:
        """Make the 'spatial_frequency_tuning_calc' document of one tuning curve.

        Args:
            parameters: A dict with ``input_parameters``, of which there are
                none, and ``depends_on``, which names the
                'stimulus_tuningcurve_id'.
        """
        return self._calculator_document(parameters, self.calculate_spatial_frequency_indexes)

    def calculate_spatial_frequency_indexes(self, tuning_doc: ndi_document) -> ndi_document:
        """The 'spatial_frequency_tuning' document of a 'stimulus_tuningcurve' document."""
        return self._calculate_indexes(tuning_doc)


class temporal_frequency_tuning(_frequency_calculator):  # noqa: N801
    """Fit frequency response functions to temporal frequency tuning curves.

    MATLAB equivalent: ``ndi.calc.vis.temporal_frequency_tuning``

    Takes 'stimulus_tuningcurve' documents of responses to temporal frequency
    and makes 'temporal_frequency_tuning_calc' documents, with the indexes and
    fits of ``vis.frequency.temporal_frequency_analysis`` for the responses
    and, in ``abs``, for their absolute values.

    Example:
        >>> from ndi.calc.vis import temporal_frequency_tuning
        >>> from ndi.app.appdoc import DocExistsAction
        >>> docs = temporal_frequency_tuning(session).run(DocExistsAction.REPLACE)
    """

    matlab_name = "ndi.calc.vis.temporal_frequency_tuning"
    document_type = "temporal_frequency_tuning_calc"
    result_type = "temporal_frequency_tuning"
    variable = "temporal_frequency"
    input_labels = (
        "Temporal_Frequency",
        "temporal_frequency",
        "TEMPORAL_FREQUENCY",
        "Temporal Frequency",
        "temporal frequency",
        "TEMPORAL FREQUENCY",
    )
    _analysis = staticmethod(temporal_frequency_analysis)
    mock_parameters = {"spatial_frequency": 0.5}
    mock_cells = (
        (dog, [1, 1, 0, 1]),  # one Gaussian
        (dog, [1, 1, 0.5, 1]),
        (dog, [1, 1, 0.5, 2]),
        (dog, [1, 1, 2, 0.5]),
        (dog, [1, 1, 1, 0.5]),
        (dog, [2, 1, 2, 0.5]),
        (dog, [1, 2, 1, 1]),
        (dog, [1, 2, -1, 1]),
    )

    def calculate(self, parameters: dict) -> list[ndi_document]:
        """Make the 'temporal_frequency_tuning_calc' document of one tuning curve.

        Args:
            parameters: A dict with ``input_parameters``, of which there are
                none, and ``depends_on``, which names the
                'stimulus_tuningcurve_id'.
        """
        return self._calculator_document(parameters, self.calculate_temporal_frequency_indexes)

    def calculate_temporal_frequency_indexes(self, tuning_doc: ndi_document) -> ndi_document:
        """The 'temporal_frequency_tuning' document of a 'stimulus_tuningcurve' document."""
        return self._calculate_indexes(tuning_doc)

    def plot(self, doc: ndi_document, **options: Any) -> dict[str, Any]:
        """Plot the responses and the fits, from 0.01 to 120 Hz.

        See :meth:`spatial_frequency_tuning.plot` for the options and result.
        """
        h = super().plot(doc, **options)
        h["axes"].set_xlim(0.01, 120)
        h["fit_movshon_c"].set_linewidth(2)
        return h
