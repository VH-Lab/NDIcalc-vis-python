"""Fits of the frequency response functions.

MATLAB equivalents: ``+vis/+frequency/`` dog_fit.m, movshon2005_fit.m
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from vis.speed.fits import _randomstream

from .curves import dog, movshon2005_func

__all__ = ["dog_fit", "movshon2005_fit"]

EPS = np.finfo(float).eps


def _fit(
    model: Callable[[np.ndarray], np.ndarray],
    jacobian: Callable[[np.ndarray], np.ndarray],
    y: np.ndarray,
    starts: Any,
    lower: Any,
    upper: Any,
    weights: Any = 1.0,
) -> tuple[np.ndarray, float]:
    """The best bounded least-squares fit from the STARTS (one per row).

    Returns ``(parameters, sse)``. A parameter whose two limits are equal is
    left out of the search, and a start outside the limits is moved to them.
    """
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    if np.any(lower > upper):
        raise ValueError(f"A lower limit is above its upper limit: {lower} and {upper}.")
    free = upper > lower
    sqw = np.sqrt(np.broadcast_to(weights, y.shape))

    def full(q: np.ndarray) -> np.ndarray:
        p = lower.copy()
        p[free] = q
        return p

    best = None
    for start in np.clip(starts, lower, upper):
        found = least_squares(
            lambda q: sqw * (model(full(q)) - y),
            start[free],
            jac=lambda q: sqw[:, None] * jacobian(full(q))[:, free],
            bounds=(lower[free], upper[free]),
            x_scale="jac",
        )
        if best is None or found.cost < best.cost:
            best = found
    return full(best.x), float(2 * best.cost)


def dog_fit(
    x: Any,
    y: Any,
    s: Any = None,
    *,
    start_positions: int = 0,
    RandomSeed: int | str | None = 0,  # noqa: N803
) -> tuple[np.ndarray, float]:
    """Fit a difference of Gaussians.

    MATLAB equivalent: ``vis.frequency.dog_fit``

    Starts from a grid of 30 points made from the data and keeps the best fit.

    Args:
        x: The x values of the data.
        y: The y values of the data.
        s: Optional standard deviation of each y; the weights are ``1/(1+s)``.
        start_positions: Number of extra random starting points.
        RandomSeed: Seed of those extra points: an integer, ``'shuffle'``, or
            None for NumPy's global stream.

    Returns:
        ``(params, err)``: the parameters ``[a1, b1, a2, b2]`` of
        ``vis.frequency.dog`` and the weighted sum of squared errors.

    Python-specific Notes:
        Uses ``scipy.optimize.least_squares`` where MATLAB uses ``fit``, so
        parameters agree to the tolerance of the fits.
    """
    x, y = (np.asarray(v, dtype=float).ravel() for v in (x, y))
    w = 1.0 if s is None or np.size(s) == 0 else 1 / (1 + np.asarray(s, dtype=float).ravel())
    highest, width = np.max(y), np.max(x) - np.min(x)
    lower = np.array([0, EPS, 0, EPS])
    upper = np.array([10 * max(0, highest), 10 * width, 10 * max(0, highest), 10 * width])

    positive = x[x > 0]
    if positive.size:
        # the surround is narrower than the center, in frequency
        starts = [
            [highest, b, c * highest, b / ratio]
            for b in np.geomspace(positive.min(), positive.max(), 5)
            for ratio in (2, 4, 8)
            for c in (0.5, 0.9)
        ]
    else:
        starts = [0.5 * (lower + upper)]
    if start_positions > 0:
        draws = _randomstream(RandomSeed).random_sample((4, start_positions)).T
        starts = np.vstack([starts, (upper - lower) * draws + lower])

    def jacobian(p: np.ndarray) -> np.ndarray:
        a, b, c, d = p
        center, surround = np.exp(-(x**2) / (2 * b**2)), np.exp(-(x**2) / (2 * d**2))
        return np.column_stack(
            [center, a * center * x**2 / b**3, -surround, -c * surround * x**2 / d**3]
        )

    return _fit(lambda p: dog(x, p), jacobian, y, starts, lower, upper, w)


def movshon2005_fit(
    f: Any, r: Any, useC: bool | int = 0  # noqa: N803
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Fit the frequency response function of Movshon et al. (2005).

    MATLAB equivalent: ``vis.frequency.movshon2005_fit``

    Args:
        f: The frequencies.
        r: The response to each frequency.
        useC: Whether to fit the constant term too. It is at most 0.

    Returns:
        ``(P, rfit, mse, rsquared)``: the parameters of
        ``vis.frequency.movshon2005_func`` (4, or 5 if useC), the fitted
        responses, the mean squared error, and the r-squared value.

    Python-specific Notes:
        Uses ``scipy.optimize.least_squares`` where MATLAB uses
        ``lsqcurvefit``, so parameters agree to the tolerance of the fits.
    """
    f, r = (np.asarray(v, dtype=float).ravel() for v in (f, r))
    k, middle, highest = np.max(r) - np.min(r), np.median(f), np.max(f)
    starts = [
        [k, middle, middle, 1],
        [k, 0, highest, 1],
        [k, highest, 0, 1],
        [k, middle, middle / 2, 1],
        [k, middle, 2 * middle, 1],
    ]
    lower = [0, np.min(f) / 10, np.min(f) / 10, 1 / 10000]
    upper = [3 * k, highest * 10, highest * 10, 10000]
    if useC:
        C = min(0, np.min(r))  # noqa: N806
        starts = [[*start, 0] for start in starts] + [
            [k, middle, middle, 1, C],
            [k, middle / 2, middle, 1, C],
            [k, middle * 2, middle, 1, C],
            [k, middle, middle / 2, 1, C],
            [k, middle, 2 * middle, 1, C],
        ]
        lower, upper = [*lower, -3 * k], [*upper, 0]

    def jacobian(p: np.ndarray) -> np.ndarray:
        k, fc, fh, B = p[:4]  # noqa: N806
        with np.errstate(all="ignore"):
            high = np.exp(-((f / fc) ** 2))
            ratio = (fh / f) ** B
            low = 1 / (1 + ratio)
            by_ratio = -k * high * ratio * low**2
            columns = [
                high * low,
                k * high * low * 2 * f**2 / fc**3,
                by_ratio * B / fh,
                by_ratio * np.log(fh / f),
                np.ones_like(f),
            ]
        # where the ratio is infinite the response is 0 and does not change
        return np.nan_to_num(np.column_stack(columns[: p.size]), posinf=0, neginf=0)

    P, _ = _fit(lambda p: movshon2005_func(f, p), jacobian, r, starts, lower, upper)  # noqa: N806
    rfit = movshon2005_func(f, P)
    mse = float(np.mean((rfit - r) ** 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        rsquared = float(1 - mse / np.mean((r - np.mean(r)) ** 2))
    return P, rfit, mse, rsquared


def _gausslog(x: Any, p: Any) -> np.ndarray:
    """``p[0] + p[1]*exp(-(log10(x)-log10(p[2]))**2 / (2*p[3]**2))``, as vlt.math.gausslog."""
    a, b, c, d = p
    with np.errstate(divide="ignore"):
        return a + b * np.exp(-((np.log10(x) - np.log10(c)) ** 2) / (2 * d**2))


def _gausslogfit(x: np.ndarray, y: np.ndarray, start: Any, lower: Any, upper: Any) -> np.ndarray:
    """The parameters of ``_gausslog`` that fit y best, as vlt.fit.gausslogfit."""

    def jacobian(p: np.ndarray) -> np.ndarray:
        _, b, c, d = p
        with np.errstate(divide="ignore", invalid="ignore"):
            u = np.log10(x) - np.log10(c)
            g = np.exp(-(u**2) / (2 * d**2))
            columns = [np.ones_like(x), g, b * g * u / (d**2 * c * np.log(10)), b * g * u**2 / d**3]
        return np.nan_to_num(np.column_stack(columns))

    return _fit(lambda p: _gausslog(x, p), jacobian, y, [start], lower, upper)[0]
