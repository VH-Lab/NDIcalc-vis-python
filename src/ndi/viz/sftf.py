"""Direction tuning curves for many spatial and temporal frequencies.

MATLAB equivalent: ``+ndi/+viz/plot_resp_sftf.m``
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

__all__ = ["plot_resp_sftf"]


def plot_resp_sftf(
    sf_tf_list: Any, bayes_curves: Sequence[Sequence[Any]], *, ax: Any = None
) -> dict[str, Any]:
    """Plot a grid of direction tuning curves, side by side in one axes.

    MATLAB equivalent: ndi.viz.plot_resp_sftf

    Every curve is divided by the largest response of the whole grid, which is
    given in the title. A dashed line shows the zero of each curve. It is an
    error if the curves do not all have the same angles.

    Args:
        sf_tf_list: Not used, as in MATLAB.
        bayes_curves: The documents, as a list of lists: ``bayes_curves[i][j]``
            is drawn in column i and row j, counted from the bottom. Each has
            'stimulus_tuningcurve' properties.
        ax: The matplotlib axes to draw in. Default: the current axes.

    Returns:
        A dict with ``axes``, and ``lines`` and ``zero_lines``, one per curve.
    """
    import matplotlib.pyplot as plt

    ax = plt.gca() if ax is None else ax
    curves = [
        [
            [
                np.asarray(doc.document_properties["stimulus_tuningcurve"][k], dtype=float).ravel()
                for k in ("independent_variable_value", "response_mean")
            ]
            for doc in column
        ]
        for column in bayes_curves
    ]
    angles = curves[0][0][0]
    if not all(np.array_equal(a, angles) for column in curves for a, _ in column):
        raise ValueError("All angles are not equal.")
    width = np.mean(np.diff(angles)) + angles[-1] - angles[0]
    height = 1.1
    M = max(np.nanmax(v) for column in curves for _, v in column)  # noqa: N806
    h: dict[str, Any] = {"axes": ax, "lines": [], "zero_lines": []}
    for i, column in enumerate(curves):
        for j, (angles, v) in enumerate(column):
            h["zero_lines"] += ax.plot(i * width + angles, j * height + 0 * v, "k--")
            h["lines"] += ax.plot(i * width + angles, j * height + v / M)
    digits = 5 if M == 0 else max(5, int(np.floor(np.log10(abs(M)))) + 5)
    ax.set_title(f"Max value: {M:.{digits}g}")
    return h
