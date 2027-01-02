"""Frequency response functions and what is measured on a tuning curve.

MATLAB equivalents: ``+vis/+frequency/`` dog.m, dog_error.m, movshon2005_func.m,
movshon2005_cells.m, compute_halfwidth.m, compute_halfwidth_interp.m, rsquared.m
"""

from __future__ import annotations

from typing import Any

import numpy as np

from vis.oridir.index import compute_fwhh

__all__ = [
    "compute_halfwidth",
    "compute_halfwidth_interp",
    "dog",
    "dog_error",
    "movshon2005_cells",
    "movshon2005_func",
    "rsquared",
]


def dog(x: Any, p_dog: Any) -> Any:
    """Difference of Gaussians.

    MATLAB equivalent: ``vis.frequency.dog``

    Args:
        x: Where to evaluate it.
        p_dog: The parameters ``[a1, b1, a2, b2]``.

    Returns:
        ``a1*exp(-x**2/(2*b1**2)) - a2*exp(-x**2/(2*b2**2))``
    """
    x = np.asarray(x, dtype=float)
    a1, b1, a2, b2 = np.ravel(p_dog)[:4]
    return a1 * np.exp(-(x**2) / (2 * b1**2)) - a2 * np.exp(-(x**2) / (2 * b2**2))


def dog_error(params: Any, x: Any, y: Any, ste: Any = None) -> float:
    """Squared error of a difference of Gaussians with a baseline.

    MATLAB equivalent: ``vis.frequency.dog_error``

    Args:
        params: ``[r0, re, se, ri, si]``: the baseline, the height and width of
            the positive Gaussian, and those of the negative one. Their
            absolute values are used. (This is not the order of :func:`dog`.)
        x: The x values of the data.
        y: The y values of the data.
        ste: Optional standard error of each y; the error is then relative.

    Returns:
        The sum of squared errors, increased if the function is negative at 0.
    """
    r0, re, se, ri, si = np.abs(np.asarray(params, dtype=float).ravel()[:5])
    x, y = (np.asarray(v, dtype=float).ravel() for v in (x, y))
    error = r0 + dog(x, [re, se, ri, si]) - y
    if ste is not None:
        error = error / ((np.asarray(ste, dtype=float).ravel() + 0.001) / (y + 0.001))
    sse = float(error @ error)
    at_zero = float(r0 + dog(0, [re, se, ri, si]))
    return sse + sse * (abs(at_zero) - at_zero)


def movshon2005_func(f: Any, P: Any) -> np.ndarray:  # noqa: N803
    """The frequency response function of Movshon et al. (2005).

    MATLAB equivalent: ``vis.frequency.movshon2005_func``

    Args:
        f: The frequencies.
        P: ``[k, fc, fh, B]`` or ``[k, fc, fh, B, C]``: the scaling factor, the
            characteristic frequency, the corner frequency and the slope of the
            low-frequency limb, and a constant (0 if it is not given).

    Returns:
        ``k*exp(-(f/fc)**2) / (1 + (fh/f)**B) + C``, one value per frequency.
    """
    f = np.asarray(f, dtype=float).ravel()
    P = np.asarray(P, dtype=float).ravel()  # noqa: N806
    k, fc, fh, B = P[:4]  # noqa: N806
    C = P[4] if P.size > 4 else 0.0  # noqa: N806
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        return C + k * np.exp(-((f / fc) ** 2)) / (1 + (fh / f) ** B)


def movshon2005_cells() -> tuple[np.ndarray, np.ndarray]:
    """The two example cells of Figure 1a of Movshon et al. (2005).

    MATLAB equivalent: ``vis.frequency.movshon2005_cells``

    Returns:
        ``(cell1, cell2)``, each with a column of temporal frequencies, in
        increasing order, and a column of response rates.
    """
    cell1 = [
        [0.3243, 11.7454],
        [0.6524, 16.0866],
        [1.3415, 19.9115],
        [2.5354, 15.974],
        [5.0205, 0.6593],
    ]
    cell2 = [
        [0.428, 3.3955],
        [1.7191, 12.3632],
        [3.4365, 14.2786],
        [6.7911, 4.5274],
        [13.5011, 0.8706],
        [27.234, 0.2612],
    ]
    return np.array(cell1), np.array(cell2)


def _peak(y: np.ndarray) -> int:
    """Index of the first maximum of Y; NaN is ignored, and 0 if all are NaN."""
    return 0 if np.all(np.isnan(y)) else int(np.nanargmax(y))


def compute_halfwidth(x: Any, y: Any) -> tuple[float, float, float]:
    """Where a curve is at its maximum and at or below half of it.

    MATLAB equivalent: ``vis.frequency.compute_halfwidth``

    Args:
        x: The x values of the curve, in increasing order.
        y: The y values of the curve.

    Returns:
        ``(low, maxv, high)``: the x value of the maximum, and the first x value
        on each side of it where y is at most half the maximum (NaN if there is
        none). These are values of x; nothing is interpolated.
    """
    x, y = (np.asarray(v, dtype=float).ravel() for v in (x, y))
    peak = _peak(y)
    below = np.flatnonzero(y <= y[peak] / 2)
    before, after = below[below < peak], below[below > peak]
    low = float(x[before[-1]]) if before.size else np.nan
    high = float(x[after[0]]) if after.size else np.nan
    return low, float(x[peak]), high


def compute_halfwidth_interp(x: Any, y: Any) -> tuple[float, float, float]:
    """Where a curve is at its maximum and, by interpolation, at half of it.

    MATLAB equivalent: ``vis.frequency.compute_halfwidth_interp``

    Args:
        x: The x values of the curve.
        y: The y values of the curve.

    Returns:
        ``(low, maxv, high)``: the x value of the maximum, and the nearest place
        on each side of it where the curve falls to half the maximum (NaN if it
        does not, or if the maximum is not positive).
    """
    x, y = (np.asarray(v, dtype=float).ravel() for v in (x, y))
    _, low, high = compute_fwhh(x, y)
    return low, float(x[_peak(y)]), high


def rsquared(y: Any, yfit: Any) -> float:
    """Coefficient of determination of a fit.

    MATLAB equivalent: ``vis.frequency.rsquared``

    Args:
        y: The measured responses.
        yfit: The model at the same places.

    Returns:
        ``1 - mean((yfit-y)**2) / mean((y-mean(y))**2)``, or NaN if yfit is
        empty or of another length, or if the responses do not vary.
    """
    y, yfit = (np.asarray(v, dtype=float).ravel() for v in (y, yfit))
    if yfit.size == 0 or yfit.size != y.size:
        return np.nan
    sst = np.mean((y - np.mean(y)) ** 2)
    if sst == 0:
        return np.nan
    return float(1 - np.mean((yfit - y) ** 2) / sst)
