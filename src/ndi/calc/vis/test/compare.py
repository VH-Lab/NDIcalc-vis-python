"""Compare a document of a calculator with the expected one, field by field.

MATLAB equivalents: ``+ndi/+calc/+vis/+test/*_compare_docs.m``
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from ndi.test.values_within_tolerance import values_within_tolerance

__all__ = [
    "contrast_tuning_compare_docs",
    "contrastsensitivity_calc_compare_docs",
    "hartley_reverse_correlation_compare_docs",
    "oridir_compare_docs",
    "spatial_frequency_tuning_compare_docs",
    "speed_tuning_compare_docs",
    "temporal_frequency_tuning_compare_docs",
]

SNR = ("highSNR", "lowSNR")
NOISE = ("standard", "low_noise", "high_noise")


class _Comparison:
    """The results of the comparison of one part of two documents.

    There is a place for each of the N checks that MATLAB has a number for.
    The others are added at the end.
    """

    def __init__(
        self, expected: Any, actual: Any, part: str, scope: str, scopes: tuple[str, ...], n: int
    ):
        if scope not in scopes:
            raise ValueError(f"Unknown scope {scope}.")
        self.expected = expected.document_properties[part]
        self.actual = actual.document_properties[part]
        self.scope = scopes.index(scope)
        self.b = [True] * n
        self.errormsg = [""] * n

    def put(self, number: int | None, b: bool, message: str) -> None:
        """Record a result, under its number (from 1) or at the end."""
        if number is None:
            number = len(self.b) + 1
        while len(self.b) < number:
            self.b.append(True)
            self.errormsg.append("")
        self.b[number - 1], self.errormsg[number - 1] = b, message

    def fields(self, name: str) -> list[Any]:
        """The value of a field in each document; ``name(2)`` is its second element."""
        name, _, element = name.rstrip(")").partition("(")
        values = []
        for value in (self.expected, self.actual):
            for key in name.split("."):
                value = value[key]
            values.append(np.ravel(value)[int(element) - 1] if element else value)
        return values

    def values(
        self, number: int | None, name: str, label: str, tolerance: float | Sequence[float]
    ) -> None:
        """Compare the numbers in a field. There can be a tolerance for each scope."""
        if not np.isscalar(tolerance):
            tolerance = tolerance[self.scope]
        self.put(number, *values_within_tolerance(*self.fields(name), tolerance, label))

    def rows(self, checks: Sequence[tuple[str, str, float | Sequence[float]]]) -> None:
        """Compare each row of fields with the first row of what is expected, as MATLAB does."""
        fields = []
        for name, label, tolerance in checks:
            matrices = [np.asarray(v, dtype=float) for v in self.fields(name)]
            matrices = [m if m.ndim == 2 else m.reshape(-1, 1) for m in matrices]
            fields.append(
                (*matrices, tolerance if np.isscalar(tolerance) else tolerance[self.scope], label)
            )
        for i in range(len(fields[0][1])):
            for expected, actual, tolerance, label in fields:
                self.put(
                    None,
                    *values_within_tolerance(expected[0], actual[i], tolerance, f"{label} {i + 1}"),
                )

    def text(self, number: int, name: str, message: str) -> bool:
        """Compare the text in a field, in upper or lower case."""
        expected, actual = self.fields(name)
        if str(expected).lower() == str(actual).lower():
            return True
        self.put(number, False, f"{message} {expected} but observed {actual}")
        return False

    def result(self, *, say: bool = True) -> tuple[list[bool], list[str]]:
        """All results, or, if a check failed, only those of the checks that failed."""
        if all(self.b):
            if say:
                print("No error")
            return self.b, self.errormsg
        failed = [message for b, message in zip(self.b, self.errormsg, strict=True) if not b]
        return [False] * len(failed), failed


def oridir_compare_docs(
    document_expected: Any, document_actual: Any, scope: str
) -> tuple[list[bool], list[str]]:
    """Compare two documents with 'orientation_direction_tuning'.

    MATLAB equivalent: ndi.calc.vis.test.oridir_compare_docs

    Args:
        document_expected: The document with the expected results.
        document_actual: The document to test.
        scope: How noisy the responses are, which sets the tolerances:
            ``'highSNR'`` or ``'lowSNR'``.

    Returns:
        ``(b_, errormsg_)``. If all fields match, True and an empty text for
        each check. If not, False and a message for each check that failed.

    Raises:
        ValueError: If there is no such scope.
    """
    c = _Comparison(
        document_expected, document_actual, "orientation_direction_tuning", scope, SNR, 35
    )
    c.text(35, "properties.coordinates", "Expected coordinates of")
    c.text(34, "properties.response_units", "Expected response units of")
    c.text(33, "properties.response_type", "Expected response type of")
    c.values(1, "tuning_curve.direction", "direction", 1e-6)
    c.values(2, "tuning_curve.mean", "mean", (1e-6, 5))
    c.values(3, "tuning_curve.stddev", "stddev", 1e-6)
    c.values(4, "tuning_curve.stderr", "stderr", 1e-6)
    c.rows(
        (
            ("tuning_curve.individual", "individual data row", 0.5),
            ("tuning_curve.raw_individual", "raw individual data row", 0.5),
            ("tuning_curve.control_individual", "control individual data row", 0.5),
        )
    )
    for number, name, label, tolerance in (
        (8, "significance.visual_response_anova_p", "visual response anova p", 0.1),
        (9, "significance.across_stimuli_anova_p", "across stimli anova p", 0.1),
        (10, "vector.circular_variance", "circular variance", 0.1),
        (11, "vector.direction_circular_variance", "direction circular variance", 0.1),
        (12, "vector.Hotelling2Test", "hotelling2test", 0.1),
        (13, "vector.orientation_preference", "orientation preference", 10),
        (14, "vector.direction_preference", "direction preference", 0.1),
        (15, "vector.direction_hotelling2test", "direction hotelling2test", 0.1),
        (16, "vector.dot_direction_significance", "dot direction significance", 0.1),
        (17, "fit.double_gaussian_parameters(1)", "double gaussian parameters #1", 5),
        (18, "fit.double_gaussian_parameters(2)", "double gaussian parameters #2", 5),
        (19, "fit.double_gaussian_parameters(3)", "double gaussian parameters #3", 10),
        (20, "fit.double_gaussian_parameters(4)", "double gaussian parameters #4", 20),
        (21, "fit.double_gaussian_parameters(5)", "double gaussian parameters #5", 10),
        (22, "fit.double_gaussian_fit_angles", "double gaussian fit angles", 1e-6),
        (23, "fit.double_gaussian_fit_values", "double gaussian fit values", 5),
        (24, "fit.orientation_angle_preference", "orientation angle preference", 10),
        (25, "fit.direction_angle_preference", "direction angle preference", 10),
        (26, "fit.hwhh", "hwhh", 10),
    ):
        c.values(number, name, label, tolerance)
    for number, name in enumerate(
        (
            "orientation_preferred_orthogonal_ratio",
            "direction_preferred_null_ratio",
            "orientation_preferred_orthogonal_ratio_rectified",
            "direction_preferred_null_ratio_rectified",
        ),
        27,
    ):
        c.values(number, f"fit.{name}", name.replace("_", " "), 0.1)
    return c.result(say=False)


def _same_properties(c: _Comparison, number: int) -> bool:
    """Check the units, under NUMBER, and then the type of the responses, under the next."""
    return c.text(number, "properties.response_units", "Expected response units in") and c.text(
        number + 1, "properties.response_type", "Expected response type of"
    )


def contrast_tuning_compare_docs(
    document_expected: Any, document_actual: Any, scope: str
) -> tuple[list[bool], list[str]]:
    """Compare two documents with 'contrast_tuning'.

    MATLAB equivalent: ndi.calc.vis.test.contrast_tuning_compare_docs

    As :func:`oridir_compare_docs`, and prints 'No error' if all fields match.
    If the units or the type of the responses differ, nothing else is compared,
    and the result has a place for each check, not only for the one that
    failed.
    """
    c = _Comparison(document_expected, document_actual, "contrast_tuning", scope, SNR, 39)
    if not _same_properties(c, 38):
        return c.b, c.errormsg
    c.values(1, "tuning_curve.contrast", "contrast", 1e-6)
    c.values(2, "tuning_curve.mean", "mean", (1e-6, 60))
    c.values(3, "tuning_curve.stddev", "stddev", (1e-6, 60))
    c.values(4, "tuning_curve.stderr", "stderr", (1e-6, 20))
    c.rows((("tuning_curve.individual", "individual data row", (0.5, 180)),))
    c.values(6, "tuning_curve.control_stddev", "control_stddev", (1e-6, 15))
    c.values(7, "tuning_curve.control_stderr", "control_stderr", (1e-6, 5))
    for number, name, tolerance in (
        (8, "visual_response_anova_p", (0.1, 0.3)),
        (9, "across_stimuli_anova_p", (0.1, 1)),
    ):
        expected, actual = (float(np.float64(v)) for v in c.fields(f"significance.{name}"))
        if np.isnan(expected):
            continue
        if not abs(actual - expected) < 0.5:
            tolerance = 1.1
        c.values(number, f"significance.{name}", name.replace("_", " "), tolerance)
    c.values(10, "fitless.interpolated_c50", "interpolated c50", (0.1, 1))

    parameters = ((5, 30), (0.1, 0.75), (0.2, 4.9), (0.1, 3))
    for model, number, count, pref, c50, r2, gain, saturation in (
        ("RB", 11, 2, 1e-6, (0.1, 0.3), (0.1, 0.6), (5, 50), (0.1, 1e-6)),
        ("RBN", 20, 3, 1e-6, (0.1, 0.2), (0.1, 0.6), (5, 100), (0.1, 1e-6)),
        ("RBNS", 29, 4, (0.1, 0.56), (0.1, 0.3), (0.1, 1), (5, 100), (0.1, 1)),
    ):
        for k in range(count):
            c.values(
                number if k == 0 and model != "RBNS" else None,
                f"fit.naka_rushton_{model}_parameters({k + 1})",
                f"naka rushton {model} parameter {k + 1}",
                parameters[k],
            )
        for i, (name, label, tolerance) in enumerate(
            (
                ("contrast", "contrast", 1e-6),
                ("values", "values", (5, 40)),
                ("pref", "pref", pref),
                ("empirical_c50", "empirical c50", c50),
                ("r2", "r2", r2),
                ("relative_max_gain", "relative max", gain),
                ("saturation_index", "saturation index", saturation),
                ("sensitivity", "sensitivity", (10, np.inf)),
            ),
            number + 1,
        ):
            c.values(
                i, f"fit.naka_rushton_{model}_{name}", f"naka rushton {model} {label}", tolerance
            )
    return c.result()


def contrastsensitivity_calc_compare_docs(
    document_expected: Any, document_actual: Any, scope: str
) -> tuple[list[bool], list[str]]:
    """Compare two 'contrastsensitivity_calc' documents.

    MATLAB equivalent: ndi.calc.vis.test.contrastsensitivity_calc_compare_docs

    As :func:`contrast_tuning_compare_docs`, but the scopes are ``'standard'``,
    ``'low_noise'`` and ``'high_noise'``. The result has a place for each check
    if the type of the responses, or whether they are modulated, differs.
    """
    c = _Comparison(document_expected, document_actual, "contrastsensitivity_calc", scope, NOISE, 9)
    for number, name, label in (
        (1, "spatial_frequencies", "spatial frequencies"),
        (2, "sensitivity_RB", "sensitivity RB"),
        (3, "sensitivity_RBN", "sensitivity_RBN"),
        (4, "sensitivity_RBNS", "sensitivity_RBNS"),
        (6, "response_varies_p_bonferroni", "response varies p bonferroni"),
        (7, "visual_response_p_bonferroni", "visual response p bonferroni"),
    ):
        c.values(number, name, label, 0.1)
    expected, actual = c.fields("is_modulated_response")
    if expected != actual:
        c.put(8, False, "Is modulated response do not match.")
        return c.b, c.errormsg
    if not c.text(9, "response_type", "Expected response type of"):
        return c.b, c.errormsg
    return c.result()


def hartley_reverse_correlation_compare_docs(
    document_expected: Any, document_actual: Any, scope: str
) -> tuple[list[bool], list[str]]:
    """Compare the properties of the stimulus and the axes of two 'hartley_calc' documents.

    MATLAB equivalent: ndi.calc.vis.test.hartley_reverse_correlation_compare_docs

    As :func:`contrast_tuning_compare_docs`, but the scopes are ``'standard'``,
    ``'low_noise'`` and ``'high_noise'``. The spike-triggered averages are not
    compared.
    """
    c = _Comparison(
        document_expected, document_actual, "hartley_reverse_correlation", scope, NOISE, 11
    )
    names = ("M", "L_max", "K_max", "sf_max", "fps", "color_high", "color_low", "rect")
    for number, name in enumerate(
        [f"stimulus_properties.{name}" for name in names]
        + [f"reconstruction_properties.{name}_coords" for name in "TXY"],
        1,
    ):
        c.values(number, name, name.partition(".")[2].replace("_", " "), 1e-6)
    return c.result()


def spatial_frequency_tuning_compare_docs(
    document_expected: Any, document_actual: Any, scope: str
) -> tuple[list[bool], list[str]]:
    """Compare two documents with 'spatial_frequency_tuning'.

    MATLAB equivalent: ndi.calc.vis.test.spatial_frequency_tuning_compare_docs

    As :func:`contrast_tuning_compare_docs`. As in MATLAB, the checks named
    'fit_gausslog' compare the difference of gaussians fit once more, and the
    Movshon fits are not compared.
    """
    c = _Comparison(document_expected, document_actual, "spatial_frequency_tuning", scope, SNR, 39)
    if not _same_properties(c, 38):
        return c.b, c.errormsg
    for number, name, tolerance in (
        (1, "spatial_frequency", 1e-6),
        (2, "mean", (1e-6, 6)),
        (3, "stddev", (1e-6, 6)),
        (4, "stderr", (1e-6, 2)),
    ):
        c.values(number, f"tuning_curve.{name}", name, tolerance)
    c.rows((("tuning_curve.individual", "individual", (0.5, 18)),))
    for number, name, tolerance in (
        (None, "control_mean", (1e-6, 3)),
        (6, "control_stddev", (1e-6, 3)),
        (7, "control_stderr", (1e-6, 1)),
        (None, "control_mean_stddev", (1e-6, 1)),
        (None, "control_mean_stderr", (1e-6, 0.3)),
    ):
        c.values(number, f"tuning_curve.{name}", name, tolerance)
    c.values(8, "significance.visual_response_anova_p", "visual response anova p", 0.1)
    c.values(9, "significance.across_stimuli_anova_p", "across stimuli anova p", 0.1)
    for number, name in enumerate(("H50", "Pref", "L50"), 10):
        c.values(number, f"fitless.{name}", f"fitless {name}", (1, 4))
    for first, fit, label, tolerance in (
        (13, "fit_spline", "fit_spline", (1, 4)),
        (18, "fit_dog", "fit_dog", (2, 8)),
        (24, "fit_dog", "fit_gausslog", (2, 8)),
    ):
        for number, name in enumerate(("fit", "H50", "Pref", "L50", "values"), first):
            c.values(number, f"{fit}.{name}", f"{label} {name}", tolerance)
        for k in range(1, 5) if label != "fit_spline" else ():
            c.values(
                None,
                f"{fit}.parameters({k})",
                f"{label} parameter {k}",
                (1, 4) if label == "fit_gausslog" and k == 1 else tolerance,
            )
    return c.result()


def speed_tuning_compare_docs(
    document_expected: Any, document_actual: Any, scope: str
) -> tuple[list[bool], list[str]]:
    """Compare two documents with 'speed_tuning'.

    MATLAB equivalent: ndi.calc.vis.test.speed_tuning_compare_docs

    As :func:`contrast_tuning_compare_docs`. As in MATLAB, the last of the 7
    parameters of the fit is not compared.
    """
    c = _Comparison(document_expected, document_actual, "speed_tuning", scope, SNR, 19)
    if not _same_properties(c, 18):
        return c.b, c.errormsg
    for number, name in enumerate(
        (
            "tuning_curve.spatial_frequency",
            "tuning_curve.temporal_frequency",
            "tuning_curve.mean",
            "tuning_curve.stddev",
            "tuning_curve.stderr",
            "tuning_curve.individual",
            "tuning_curve.control_stddev",
            "tuning_curve.control_stderr",
            "significance.visual_response_anova_p",
            "significance.across_stimuli_anova_p",
        ),
        1,
    ):
        c.values(number, name, name.partition(".")[2].replace("_", " "), 1e-6)
    for k, tolerance in enumerate((1e-3, 1e-3, 1, 1e-1, 1e-2, 1e-3), 1):
        c.values(10 + k, f"fit.Priebe_fit_parameters({k})", "Priebe fit parameters", tolerance)
    for number, name in enumerate(
        (
            "spatial_frequencies",
            "temporal_frequencies",
            "values",
            "speed_tuning_index",
            "spatial_frequency_preference",
            "temporal_frequency_preference",
        ),
        17,
    ):
        c.values(number, f"fit.Priebe_fit_{name}", f"Priebe fit {name.replace('_', ' ')}", 1e-6)
    return c.result()


def temporal_frequency_tuning_compare_docs(
    document_expected: Any, document_actual: Any, scope: str
) -> tuple[list[bool], list[str]]:
    """Compare two documents with 'temporal_frequency_tuning'.

    MATLAB equivalent: ndi.calc.vis.test.temporal_frequency_tuning_compare_docs

    As :func:`oridir_compare_docs`. All tolerances are 0.5.
    """
    c = _Comparison(document_expected, document_actual, "temporal_frequency_tuning", scope, SNR, 56)
    c.text(1, "properties.response_units", "Expected response units of")
    c.text(2, "properties.response_type", "Expected response type of")
    summary = ("L50", "Pref", "H50")
    parts = {
        "tuning_curve": (
            "temporal_frequency",
            "mean",
            "stddev",
            "stderr",
            "individual",
            "control_mean",
            "control_stddev",
            "control_stderr",
            "control_mean_stddev",
            "control_mean_stderr",
        ),
        "significance": ("visual_response_anova_p", "across_stimuli_anova_p"),
        "fitless": (*summary, "bandwidth", "low_pass_index", "high_pass_index"),
        "fit_dog": ("parameters", "values", "fit", *summary, "bandwidth"),
        "fit_movshon": ("parameters", "values", "fit", *summary, "R2", "bandwidth"),
        "fit_movshon_c": ("parameters", "values", "fit", *summary, "R2", "bandwidth"),
        "fit_spline": ("values", "fit", *summary, "bandwidth"),
        "fit_gausslog": ("parameters", "values", "fit", *summary, "bandwidth"),
    }
    names = [(part, name) for part, names in parts.items() for name in names]
    for number, (part, name) in enumerate(names, 3):
        label = name if part == "significance" else f"{part} {name}"
        c.values(number, f"{part}.{name}", label, 0.5)
    return c.result(say=False)
