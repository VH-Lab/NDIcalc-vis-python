"""Index values of a tuning curve that need no fit.

MATLAB equivalents: ``+vis/+oridir/+index/`` compute_fwhh.m,
oridir_vectorindexes.m
"""

from __future__ import annotations

from typing import Any

import numpy as np
from vlt.neuro.vision.oridir.index.compute_circularvariance import compute_circularvariance
from vlt.neuro.vision.oridir.index.compute_dircircularvariance import compute_dircircularvariance
from vlt.neuro.vision.oridir.index.compute_directionindex import compute_directionindex
from vlt.neuro.vision.oridir.index.compute_directionsignificancedotproduct import (
    compute_directionsignificancedotproduct,
)
from vlt.neuro.vision.oridir.index.compute_orientationindex import compute_orientationindex
from vlt.neuro.vision.oridir.index.compute_tuningwidth import compute_tuningwidth
from vlt.stats.hotellingt2test import hotellingt2test

from .angles import normalize_respstruct

__all__ = ["compute_fwhh", "oridir_vectorindexes"]


def compute_fwhh(
    x: Any, y: Any, *, Period: float = np.inf  # noqa: N803
) -> tuple[float, float, float]:
    """Compute the full width at half height of a response curve.

    MATLAB equivalent: ``vis.oridir.index.compute_fwhh``

    From the maximum response, the curve is walked outward on each side to the
    first point where it falls to half of the maximum, interpolating linearly
    between samples. A second peak farther away, such as the response to the
    null direction, does not matter.

    Args:
        x: Stimulus values, such as directions in degrees.
        y: The mean response to each. Points with a NaN are left out.
        Period: The period of x (360 for directions in degrees), so that the
            walks go around the circle. Default: x is not circular.

    Returns:
        ``(fwhh, low, high)``. low and high are the values of x below and above
        the peak where the response is half of its maximum, modulo ``Period``;
        NaN if it does not fall that far or the maximum is not positive. fwhh
        is the distance from low up to high across the peak, or inf if either
        is NaN.
    """
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    good = ~np.isnan(x) & ~np.isnan(y)
    x, y = x[good], y[good]
    circular = np.isfinite(Period)
    if circular:
        # every sample in [0, Period), without repeats such as 0 and Period
        x = np.mod(x, Period)
        first = np.sort(np.unique(x, return_index=True)[1])
        x, y = x[first], y[first]
    order = np.argsort(x, kind="stable")
    x, y = x[order], y[order]

    low = high = np.nan
    if y.size and np.max(y) > 0:
        peak = int(np.argmax(y))
        half = y[peak] / 2
        if circular:  # start from the peak in the middle of three copies
            peak += x.size
            x = np.concatenate([x - Period, x, x + Period])
            y = np.tile(y, 3)

        def crossing(a: int, b: int) -> float:
            return float(x[a] + (half - y[a]) * (x[b] - x[a]) / (y[b] - y[a]))

        below = np.flatnonzero(y[:peak] <= half)
        if below.size:
            low = crossing(below[-1], below[-1] + 1)
        below = np.flatnonzero(y[peak:] <= half) + peak
        if below.size:
            high = crossing(below[0] - 1, below[0])

    fwhh = np.inf if np.isnan(low) or np.isnan(high) else high - low
    if circular:
        low, high = float(np.mod(low, Period)), float(np.mod(high, Period))
    return fwhh, low, high


def _hotelling_p(vectors: np.ndarray) -> float:
    """P value of Hotelling's T^2 test that the mean of complex VECTORS is 0.

    NaN if there are not two different vectors, so that they have no covariance.
    """
    if np.all(vectors == vectors[0]):
        return np.nan
    return float(hotellingt2test(np.column_stack([vectors.real, vectors.imag]), [0, 0])[1])


def oridir_vectorindexes(respstruct: dict[str, Any]) -> dict[str, float]:
    """Compute orientation/direction vector index values.

    MATLAB equivalent: ``vis.oridir.index.oridir_vectorindexes``. This is not
    ``vlt.neuro.vision.oridir.index.oridir_vectorindexes``, which does not
    normalize the angles and has no half height values.

    Args:
        respstruct: ``curve``, whose rows are the directions tested (compass
            degrees), mean responses, standard deviations and standard errors;
            and ``ind``, the trial responses for each direction. If the
            directions do not have the same number of trials, the last trials
            of some are left out of the tests and preferences.

    Returns:
        A dict with

        - ``ot_HotellingT2_p``: Hotelling's T^2 test of the orientation vectors
        - ``ot_pref``: preferred orientation, in [0, 180)
        - ``ot_circularvariance``: circular variance in orientation space
          (Ringach et al. 2002)
        - ``ot_index``: see :func:`compute_orientationindex`
        - ``tuning_width``: see :func:`compute_tuningwidth`
        - ``dir_HotellingT2_p``: Hotelling's T^2 test of the direction vectors
        - ``dir_pref``: preferred direction, in [0, 360)
        - ``dir_circularvariance``: circular variance in direction space
        - ``dir_dotproduct_sig_p``: dot product test of direction selectivity
          (Mazurek et al. 2014)
        - ``half_low``, ``half_high``, ``fwhh``: see :func:`compute_fwhh`
        - ``dir_index``: see :func:`compute_directionindex`; only there if the
          curve samples direction (see :func:`normalize_respstruct`)

        The values for direction are NaN for an orientation-only curve, and
        the tests and preferences are NaN if a direction has no trials.
    """
    respstruct, hasdirection = normalize_respstruct(respstruct)
    angles, responses = respstruct["curve"][0], respstruct["curve"][1]
    tuneangles, tuneresps = angles, responses
    if not hasdirection:  # orientation only: the angles fit in a half circle; double them
        tuneangles = np.mod(np.concatenate([angles, angles + 180]), 360)
        order = np.argsort(tuneangles, kind="stable")
        tuneangles = tuneangles[order]
        tuneresps = np.concatenate([responses, responses])[order]

    vi: dict[str, float] = dict.fromkeys(
        (
            "ot_HotellingT2_p",
            "ot_pref",
            "ot_circularvariance",
            "ot_index",
            "tuning_width",
            "dir_HotellingT2_p",
            "dir_pref",
            "dir_circularvariance",
            "dir_dotproduct_sig_p",
            "half_low",
            "half_high",
            "fwhh",
        ),
        np.nan,
    )

    trials = [np.asarray(v, dtype=float).ravel() for v in respstruct["ind"]]
    trials = [v[~np.isnan(v)] for v in trials]
    smallest_n = min((v.size for v in trials), default=0)
    if smallest_n > 0:
        allresps = np.column_stack([v[:smallest_n] for v in trials])
        radians = angles * np.pi / 180
        vectors = allresps @ np.exp(2j * np.mod(radians, np.pi))
        vi["ot_HotellingT2_p"] = _hotelling_p(vectors)
        # the vector is in doubled-angle space, so halve its angle
        vi["ot_pref"] = float(np.mod(180 / np.pi * np.angle(np.mean(vectors)) / 2, 180))
        if hasdirection:
            vectors = allresps @ np.exp(1j * np.mod(radians, 2 * np.pi))
            vi["dir_HotellingT2_p"] = _hotelling_p(vectors)
            vi["dir_pref"] = float(np.mod(180 / np.pi * np.angle(np.mean(vectors)), 360))
            vi["dir_dotproduct_sig_p"] = float(
                compute_directionsignificancedotproduct(angles, allresps)
            )

    vi["ot_circularvariance"] = float(compute_circularvariance(tuneangles, tuneresps))
    vi["ot_index"] = float(compute_orientationindex(tuneangles, tuneresps))
    vi["tuning_width"] = float(compute_tuningwidth(tuneangles, tuneresps))
    if hasdirection:
        vi["dir_circularvariance"] = float(compute_dircircularvariance(tuneangles, tuneresps))
        vi["dir_index"] = float(compute_directionindex(angles, responses))
    vi["fwhh"], vi["half_low"], vi["half_high"] = compute_fwhh(tuneangles, tuneresps, Period=360)
    return vi
