"""Gaussian fits of direction tuning curves.

MATLAB equivalent: ``+vis/+oridir/+fit/doublegaussian.m``
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import least_squares
from vlt.neuro.vision.oridir.doublegaussianfunc import doublegaussianfunc

__all__ = ["doublegaussian"]


def doublegaussian(
    angles: Any, responses: Any, *, widthHints: Any = None  # noqa: N803
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Perform a double Gaussian fit for stimulus direction.

    MATLAB equivalent: ``vis.oridir.fit.doublegaussian``

    Least-squares fit of ::

        R = Rsp + Rp*exp(-d(ANGLES-Op)^2/(2*sigm^2)) + Rn*exp(-d(ANGLES-Op+180)^2/(2*sigm^2))

    where d is the distance around the circle in degrees. With
    span = max(responses) - min(responses), Rsp is within -span and span, Rp
    between 0 and 3*span, Rn between 0 and Rp, and sigm between half the median
    step of ``angles`` and 90.

    Args:
        angles: Directions in degrees, in order.
        responses: The mean response to each direction.
        widthHints: Values of sigm to start the fit from; the best fit is kept.
            Default: 6 values from half the median step of ``angles`` to 90.

    Returns:
        ``(P, fitcurve, msse, R2)``. P is ``[Rsp, Rp, Rn, Op, sigm]`` with Op in
        [0, 360). (The MATLAB help lists another order, but this is the order
        the MATLAB function returns.) fitcurve has two rows: directions 0..359
        and the fitted responses. msse is the mean squared error and R2 the
        coefficient of determination.

    Raises:
        ValueError: If no starting point gives a fit, for example because all
            the responses are equal.

    Python-specific Notes:
        Uses ``scipy.optimize.least_squares`` where MATLAB uses ``fit`` of the
        Curve Fitting Toolbox, so parameters agree to the tolerance of the
        fits and not to the last digit.
    """
    x = np.asarray(angles, dtype=float).ravel()
    y = np.asarray(responses, dtype=float).ravel()
    halfstep = float(np.median(np.diff(x))) / 2
    if widthHints is None or np.size(widthHints) == 0:
        widthHints = np.linspace(halfstep, 90, 6)  # noqa: N806

    loc = int(np.argmax(y))
    peak = y[loc]
    span = peak - np.min(y)
    # a, b, c, d, e: Rn is c*b, so that it is a fraction of Rp
    lower = np.array([-span, 0, 0, -4 * 180, halfstep])
    upper = np.array([span, max(3 * span, 0), 1, 4 * 180, 90])

    def parameters(q: np.ndarray) -> list[float]:
        return [q[0], q[1], q[2] * q[1], q[3], q[4]]

    best = None
    best_sse = np.inf
    for width in np.ravel(widthHints):
        start = np.clip([0, peak, 0.5, x[loc], width], lower, upper)
        try:
            result = least_squares(
                lambda q: doublegaussianfunc(x, parameters(q)) - y,
                start,
                bounds=(lower, upper),
                x_scale=np.maximum(upper - lower, np.finfo(float).tiny) / [1, 1, 1, 24, 1],
            )
        except ValueError:  # as MATLAB: a start that cannot be fit is skipped
            continue
        sse = float(np.sum(result.fun**2))
        if sse < best_sse:
            best, best_sse = result.x, sse
    if best is None:
        raise ValueError(
            "The double Gaussian could not be fit. Are the responses all equal, or some NaN?"
        )

    P = np.array(parameters(best))  # noqa: N806
    P[3] = np.mod(P[3], 360)
    fit_angles = np.arange(360.0)
    fitcurve = np.vstack([fit_angles, doublegaussianfunc(fit_angles, P)])
    R2 = 1 - best_sse / float(np.sum((y - np.mean(y)) ** 2))  # noqa: N806
    return P, fitcurve, best_sse / y.size, R2
