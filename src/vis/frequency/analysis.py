"""Every index and fit of a spatial or temporal frequency tuning curve.

MATLAB equivalents: ``+vis/+frequency/`` spatial_frequency_analysis.m,
temporal_frequency_analysis.m
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.interpolate import CubicSpline
from vlt.math.bandwidth import bandwidth
from vlt.math.rectify import rectify

from .curves import compute_halfwidth, compute_halfwidth_interp, dog, movshon2005_func, rsquared
from .fits import _gausslog, _gausslogfit, dog_fit, movshon2005_fit

__all__ = ["spatial_frequency_analysis", "temporal_frequency_analysis"]


def spatial_frequency_analysis(resp: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Analyze responses to spatial frequencies.

    MATLAB equivalent: ``vis.frequency.spatial_frequency_analysis``

    Args:
        resp: A dict with ``curve``, 4 rows with the frequencies and the mean,
            standard deviation and standard error of the responses.

    Returns:
        A dict with

        - ``fitless``: measured on the curve itself: ``L50``, ``Pref``, ``H50``,
          ``bandwidth``, ``low_pass_index``, ``high_pass_index``
        - ``fit_dog``: the difference of Gaussians of ``vis.frequency.dog``
        - ``fit_movshon``, ``fit_movshon_c``: the function of Movshon et al.
          (2005) without and with a constant
        - ``fit_spline``: a cubic spline through the points, so its R2 is 1
        - ``fit_gausslog``: a Gaussian of the logarithm of the frequency

        Each fit has ``parameters`` (except the spline), ``values`` and ``fit``
        (100 frequencies from at most 0.01 to 120, and the function there),
        ``L50``, ``Pref``, ``H50``, ``R2`` and ``bandwidth`` (octaves). As in
        MATLAB, the L50 and H50 of fit_gausslog are always NaN, and its Pref is
        the fitted response at the first frequency, not a frequency.
    """
    frequencies, mean, stddev = (np.asarray(row, dtype=float) for row in resp["curve"][:3])
    highest = np.max(mean)
    low, preferred, high = compute_halfwidth_interp(frequencies, mean)
    with np.errstate(divide="ignore", invalid="ignore"):
        ends = mean[[np.argmin(frequencies), np.argmax(frequencies)]]
        low_pass, high_pass = rectify(ends) / rectify(highest)
    fitless = {
        "L50": low,
        "Pref": preferred,
        "H50": high,
        "bandwidth": bandwidth(low, high),
        "low_pass_index": float(low_pass),
        "high_pass_index": float(high_pass),
    }
    first = min(np.min(frequencies), 0.01)
    with np.errstate(divide="ignore", invalid="ignore"):
        values = np.logspace(np.log10(first), np.log10(120), 100)
    values[0] = first  # if it is 0, the values between are NaN, as in MATLAB

    def described(parameters: np.ndarray | None, model: Any, R2: float) -> dict:  # noqa: N803
        fit = model(values)
        low, preferred, high = compute_halfwidth(values, fit)
        out = {} if parameters is None else {"parameters": parameters}
        return out | {
            "values": values,
            "fit": fit,
            "L50": low,
            "Pref": preferred,
            "H50": high,
            "R2": R2,
            "bandwidth": bandwidth(low, high),
        }

    P, _ = dog_fit(frequencies, mean, stddev)  # noqa: N806
    fit_dog = described(P, lambda f: dog(f, P), rsquared(mean, dog(frequencies, P)))

    M, _, _, M_R2 = movshon2005_fit(frequencies, mean)  # noqa: N806
    fit_movshon = described(M, lambda f: movshon2005_func(f, M), M_R2)

    C, _, _, C_R2 = movshon2005_fit(frequencies, mean, 1)  # noqa: N806
    fit_movshon_c = described(C, lambda f: movshon2005_func(f, C), C_R2)

    order = np.argsort(frequencies, kind="stable")
    spline = CubicSpline(frequencies[order], mean[order])  # not-a-knot, as in interp1
    fit_spline = described(None, spline, rsquared(mean, spline(frequencies)))

    width = 0.5 * (high - low)
    G = _gausslogfit(  # noqa: N806
        frequencies,
        mean,
        [0, highest, preferred, width if np.isfinite(width) else 1],
        [0, 0, np.min(frequencies), 0.01],
        [0, 2 * max(0, highest), np.max(frequencies), 1],
    )
    at_data = _gausslog(frequencies, G)
    fit_gausslog = described(G, lambda f: _gausslog(f, G), rsquared(mean, at_data))
    # MATLAB takes the first two elements of the fitted curve for the
    # frequencies and the responses
    fit_gausslog.update(L50=np.nan, Pref=float(at_data[0]), H50=np.nan, bandwidth=np.inf)

    return {
        "fitless": fitless,
        "fit_dog": fit_dog,
        "fit_movshon": fit_movshon,
        "fit_movshon_c": fit_movshon_c,
        "fit_spline": fit_spline,
        "fit_gausslog": fit_gausslog,
    }


def temporal_frequency_analysis(resp: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Analyze responses to temporal frequencies.

    MATLAB equivalent: ``vis.frequency.temporal_frequency_analysis``

    Args:
        resp: See :func:`spatial_frequency_analysis`.

    Returns:
        What :func:`spatial_frequency_analysis` returns, but with a 0 before
        the 4 parameters of ``fit_dog``.
    """
    props = spatial_frequency_analysis(resp)
    props["fit_dog"]["parameters"] = np.append(0, props["fit_dog"]["parameters"])
    return props
