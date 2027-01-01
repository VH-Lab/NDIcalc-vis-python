"""Plots of tuning results across experimental conditions.

MATLAB equivalents: ``+ndi/+viz/+vis/`` plot_oridir.m, plot_oridir2.m,
plot_respmag.m, plot_sf.m, plot_sf2.m, plot_tf.m, plot_tf2.m
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd
from vlt.math.clip import clip

from ._lme import COLORS, plot_lme_array

__all__ = [
    "plot_oridir",
    "plot_oridir2",
    "plot_respmag",
    "plot_sf",
    "plot_sf2",
    "plot_tf",
    "plot_tf2",
]


def _same(Y: pd.Series) -> pd.Series:  # noqa: N803
    return Y


def _one_minus(Y: pd.Series) -> pd.Series:  # noqa: N803
    return 1 - Y


def _up_to_8(Y: pd.Series) -> np.ndarray:  # noqa: N803
    return clip(Y.to_numpy(dtype=float), [0, 8])


def _largest(values: Any) -> float:
    """The largest of VALUES, or 0 if it is negative."""
    a = np.asarray(values, dtype=float).ravel()
    return max(0.0, float(np.nanmax(a))) if not np.all(np.isnan(a)) else np.nan


def _max_response(Y: pd.Series) -> list[float]:  # noqa: N803
    return [0.1 + _largest(y) for y in Y]


def _suppression(Y: pd.Series) -> list[float]:  # noqa: N803
    return [0.1 + _largest(-np.asarray(y, dtype=float)) for y in Y]


def _median_response(Y: pd.Series) -> list[float]:  # noqa: N803
    return [0.1 + float(np.median(np.asarray(y, dtype=float))) for y in Y]


def _plot(
    bigtable: pd.DataFrame,
    condition_name: str,
    reference_group: str,
    group_name: str,
    prefix: str,
    colors: Any,
    group_line_color: Any,
    significance: str,
    measures: Sequence[tuple[str, str, Callable, int, int, int]],
    tag: str,
) -> dict[str, Any]:
    """Plot the MEASURES of the cells with a visual response; their names follow the prefix."""
    measures = [(prefix + name, *rest) for name, *rest in measures]
    lme, lme_, figures = plot_lme_array(
        bigtable[bigtable[significance] < 0.05],
        condition_name,
        measures,
        reference_group,
        group_name,
        colors=COLORS if colors is None else colors,
        group_line_color=group_line_color,
    )
    for i, fig in enumerate(figures, 1):
        fig.set_label(f"{tag}_{i}")
    return {
        "condition_name": condition_name,
        "group_name": group_name,
        "prefix": prefix,
        "Y_values": [m[0] for m in measures],
        "Y_labels": [m[1] for m in measures],
        "lme": lme,
        "lme_": lme_,
        "figures": figures,
    }


def plot_tf(
    bigtable: pd.DataFrame,
    condition_name: str,
    reference_group: str,
    group_name: str,
    *,
    prefix: str = "best",
    colors: Any = None,
    group_line_color: Any = (1, 1, 0),
) -> dict[str, Any]:
    """Compare temporal frequency tuning across conditions.

    MATLAB equivalent: ndi.viz.vis.plot_tf

    Plots the low pass index, preferred frequency, bandwidth, high pass index
    and largest response of the cells whose visual response is significant
    (P < 0.05). The title of each plot has the P values of a linear mixed
    effects model: that of the reference condition, and that of the difference
    of each other condition from it.

    Args:
        bigtable: A table from ``ndi.viz.bigtable.tuning_curve_tf``, or several
            of them, one below the other.
        condition_name: The column with the experimental conditions.
        reference_group: The condition that is the control.
        group_name: The column with the random factor, e.g. ``'subject_name'``.
        prefix: The results to use: ``'best'``, ``'mean'`` or ``'F1'``. The
            cells are always selected by the 'best' results, as in MATLAB.
        colors: The colors of the conditions, an (N, 3) array. Default:
            MATLAB's colors for lines.
        group_line_color: The color of the lines at the mean of each group.

    Returns:
        A dict with ``condition_name``, ``group_name``, ``prefix``, the
        columns used ``Y_values`` and their labels ``Y_labels``, and, one for
        each of these, the model of the values ``lme`` and the model of their
        ranks ``lme_``; and ``figures``, whose labels are ``TF_1``, ``TF_2``.
    """
    measures = (
        ("_tf_empirical_low_pass_index", "TF low pass index", _same, 0, 1, 1),
        ("_tf_ultimate_Pref", "TF Pref (Hz)", _same, 1, 1, 1),
        ("_tf_fitless_bandwidth", "TF Bandwidth", _up_to_8, 0, 2, 2),
        ("_tf_empirical_high_pass_index", "TF high pass index", _same, 0, 1, 1),
        ("_tf_empirical_max_response_value", "TF Max Response", _same, 0, 1, 1),
    )
    return _plot(
        bigtable,
        condition_name,
        reference_group,
        group_name,
        prefix,
        colors,
        group_line_color,
        "best_tf_visual_response_anova_p",
        measures,
        "TF",
    )


def plot_sf(
    bigtable: pd.DataFrame,
    condition_name: str,
    reference_group: str,
    group_name: str,
    *,
    prefix: str = "best",
    colors: Any = None,
    group_line_color: Any = (1, 1, 0),
) -> dict[str, Any]:
    """Compare spatial frequency tuning across conditions.

    MATLAB equivalent: ndi.viz.vis.plot_sf

    As :func:`plot_tf`, for a table from ``ndi.viz.bigtable.tuning_curve_sf``.
    The labels of the figures are ``SF_1`` and ``SF_2``.
    """
    measures = (
        ("_sf_empirical_low_pass_index", "SF low pass index", _same, 0, 1, 1),
        ("_sf_ultimate_Pref", "SF Pref (Hz)", _same, 1, 1, 1),
        ("_sf_fitless_bandwidth", "SF Bandwidth", _up_to_8, 0, 2, 2),
        ("_sf_empirical_high_pass_index", "SF high pass index", _same, 0, 1, 1),
        ("_sf_empirical_max_response_value", "SF Max Response", _same, 0, 1, 1),
    )
    return _plot(
        bigtable,
        condition_name,
        reference_group,
        group_name,
        prefix,
        colors,
        group_line_color,
        "best_sf_visual_response_anova_p",
        measures,
        "SF",
    )


def plot_oridir(
    bigtable: pd.DataFrame,
    condition_name: str,
    reference_group: str,
    group_name: str,
    *,
    prefix: str = "best",
    colors: Any = None,
    group_line_color: Any = (1, 1, 0),
) -> dict[str, Any]:
    """Compare orientation and direction tuning across conditions.

    MATLAB equivalent: ndi.viz.vis.plot_oridir

    As :func:`plot_tf`, for a table from ``ndi.viz.bigtable.tuning_curve_dir``:
    1 - circular variance, 1 - direction circular variance, and the largest
    response. The label of the figure is ``TF_1``, as in MATLAB.
    """
    measures = (
        ("_DIR_vector_circular_variance", "1 - CircVar", _one_minus, 0, 1, 1),
        ("_DIR_vector_direction_circular_variance", "1 -DirCircVar", _one_minus, 0, 1, 1),
        ("_DIR_empirical_max_response_value", "DIR Max Response", _same, 0, 1, 1),
    )
    return _plot(
        bigtable,
        condition_name,
        reference_group,
        group_name,
        prefix,
        colors,
        group_line_color,
        "best_DIR_visual_response_anova_p",
        measures,
        "TF",
    )


def plot_tf2(
    bigtable: pd.DataFrame,
    condition_name: str,
    reference_group: str,
    group_name: str,
    *,
    prefix: str = "best",
    colors: Any = None,
    group_line_color: Any = (1, 1, 0),
) -> dict[str, Any]:
    """Compare temporal frequency tuning across conditions, from a table with all results.

    MATLAB equivalent: ndi.viz.vis.plot_tf2

    As :func:`plot_tf`, for a table from ``ndi.viz.bigtable.tuning_curve_tf2``.
    Plots the preferred frequency, low and high pass indexes, bandwidth and
    half-height frequencies, mostly of the Movshon fit. The cells are selected
    by the results named by ``prefix``. The labels of the figures are ``TF_1``
    to ``TF_3``.
    """
    measures = (
        ("_tf_TF_tuning.fit_movshon.Pref", "TF Mov Pref (Hz)", _same, 1, 1, 1),
        ("_tf_TF_tuning.fitless.low_pass_index", "TF low pass index", _same, 0, 1, 1),
        ("_tf_TF_tuning.fitless.high_pass_index", "TF high pass index", _same, 0, 1, 1),
        ("_tf_TF_tuning.fit_movshon.bandwidth", "TF MV Bandwidth", _up_to_8, 0, 2, 2),
        ("_tf_TF_tuning.abs.fit_movshon.bandwidth", "TF MV Abs Bandwidth", _up_to_8, 0, 2, 2),
        ("_tf_TF_tuning.abs.fit_movshon.L50", "TF MV Abs L50", _same, 1, 1, 1),
        ("_tf_TF_tuning.abs.fit_movshon.H50", "TF MV Abs H50", _same, 1, 1, 1),
        ("_tf_TF_tuning.fit_movshon.L50", "TF MV L50", _same, 1, 1, 1),
        ("_tf_TF_tuning.fit_movshon.H50", "TF MV H50", _same, 1, 1, 1),
    )
    return _plot(
        bigtable,
        condition_name,
        reference_group,
        group_name,
        prefix,
        colors,
        group_line_color,
        f"{prefix}_tf_TF_tuning.sig.visual_response_anova_p",
        measures,
        "TF",
    )


def plot_sf2(
    bigtable: pd.DataFrame,
    condition_name: str,
    reference_group: str,
    group_name: str,
    *,
    prefix: str = "best",
    colors: Any = None,
    group_line_color: Any = (1, 1, 0),
) -> dict[str, Any]:
    """Compare spatial frequency tuning across conditions, from a table with all results.

    MATLAB equivalent: ndi.viz.vis.plot_sf2

    As :func:`plot_tf`, for a table from ``ndi.viz.bigtable.tuning_curve_sf2``.
    Plots the preferred frequency of the Movshon fit, and the low and high pass
    indexes and bandwidth found without a fit. The cells are selected by the
    results named by ``prefix``. The labels of the figures are ``SF_1`` and
    ``SF_2``.
    """
    measures = (
        ("_sf_SF_tuning.fit_movshon.Pref", "SF Mov Pref (Hz)", _same, 1, 1, 1),
        ("_sf_SF_tuning.fitless.low_pass_index", "SF low pass index", _same, 0, 1, 1),
        ("_sf_SF_tuning.fitless.high_pass_index", "SF high pass index", _same, 0, 1, 1),
        ("_sf_SF_tuning.fitless.bandwidth", "SF FL Bandwidth", _up_to_8, 0, 2, 2),
        ("_sf_SF_tuning.abs.fitless.bandwidth", "SF FL Abs Bandwidth", _up_to_8, 0, 2, 2),
    )
    return _plot(
        bigtable,
        condition_name,
        reference_group,
        group_name,
        prefix,
        colors,
        group_line_color,
        f"{prefix}_sf_SF_tuning.sig.visual_response_anova_p",
        measures,
        "SF",
    )


def plot_oridir2(
    bigtable: pd.DataFrame,
    condition_name: str,
    reference_group: str,
    group_name: str,
    *,
    prefix: str = "best",
    colors: Any = None,
    group_line_color: Any = (1, 1, 0),
) -> dict[str, Any]:
    """Compare orientation and direction tuning across conditions, from a table with all results.

    MATLAB equivalent: ndi.viz.vis.plot_oridir2

    As :func:`plot_tf`, for a table from ``ndi.viz.bigtable.tuning_curve_dir2``:
    1 - circular variance and 1 - direction circular variance. The cells are
    selected by the results named by ``prefix``. The label of the figure is
    ``DIR_1``.
    """
    measures = (
        ("_DIR_oridir.vector.circular_variance", "1 - CircVar", _one_minus, 0, 1, 1),
        ("_DIR_oridir.vector.direction_circular_variance", "1 -DirCircVar", _one_minus, 0, 1, 1),
    )
    return _plot(
        bigtable,
        condition_name,
        reference_group,
        group_name,
        prefix,
        colors,
        group_line_color,
        f"{prefix}_DIR_oridir.sig.visual_response_anova_p",
        measures,
        "DIR",
    )


def plot_respmag(
    bigtable: pd.DataFrame,
    condition_name: str,
    reference_group: str,
    group_name: str,
    *,
    prefix: str = "best",
    colors: Any = None,
    group_line_color: Any = (1, 1, 0),
) -> dict[str, Any]:
    """Compare the size of the responses to temporal frequencies across conditions.

    MATLAB equivalent: ndi.viz.vis.plot_respmag

    As :func:`plot_tf2`: the largest response, the largest suppression (the
    size of the most negative response) and the median control response, each
    plus 0.1, on a logarithmic axis. The P values are those of the ranks. The
    label of the figure is ``respmag_1``.
    """
    measures = (
        ("_tf_TF_tuning.TC.mean", "Max response", _max_response, 1, 1, 2),
        ("_tf_TF_tuning.TC.mean", "Suppression", _suppression, 1, 1, 2),
        ("_tf_TF_tuning.TC.control_mean", "Control resp", _median_response, 1, 1, 2),
    )
    return _plot(
        bigtable,
        condition_name,
        reference_group,
        group_name,
        prefix,
        colors,
        group_line_color,
        f"{prefix}_tf_TF_tuning.sig.visual_response_anova_p",
        measures,
        "respmag",
    )
