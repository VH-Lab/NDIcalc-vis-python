"""Speed-tuning fits of bootstrap resamples of the single trials.

MATLAB equivalents: ``+vis/+speed/+bootstrap/`` fit.m, resample.m
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from typing import Any

import numpy as np
from vlt.neuro.vision.speed.tuningfunc import tuningfunc

from .. import fits as speed_fits

__all__ = ["fit", "resample"]

COLUMNS = ["A", "zeta", "xi", "sigma_sf", "sigma_tf", "sf0", "tf0", "sse", "r_squared"]


def resample(trials: Any, stream: Any, *, scaleResiduals: bool = True) -> np.ndarray:  # noqa: N803
    """One bootstrap resample of the per-condition mean responses.

    MATLAB equivalent: ``vis.speed.bootstrap.resample``

    For each condition with n >= 2 trials, the residuals about the condition
    mean are scaled by sqrt(n/(n-1)), n of them are drawn with replacement, and
    their mean is added to the condition mean. The scaling makes the variance
    of the resampled means, on average, the unbiased s^2/n; without it the
    variance is too small by the factor (n-1)/n.

    Args:
        trials: Single-trial responses, one row per condition (NaN where a
            condition has fewer trials).
        stream: The random numbers to use, e.g. ``np.random.RandomState(1)`` or
            ``np.random.default_rng(1)``.
        scaleResiduals: False for the classical bootstrap, which is the same as
            drawing the trials with replacement.

    Returns:
        The resampled mean of each condition. A condition with one trial
        returns that trial, and one with no trials NaN.
    """
    trials = np.atleast_2d(np.asarray(trials, dtype=float))
    means = np.full(trials.shape[0], np.nan)
    for k, row in enumerate(trials):
        x = row[~np.isnan(row)]
        n = x.size
        if n == 0:
            continue
        m = np.mean(x)
        if n == 1:
            means[k] = m
            continue
        r = x - m
        if scaleResiduals:
            r = r * np.sqrt(n / (n - 1))
        means[k] = m + np.mean(r[(stream.random(n) * n).astype(int)])
    return means


def _fit_one(
    r: np.ndarray,
    sf: np.ndarray,
    tf: np.ndarray,
    min_xi: float,
    max_xi: float,
    starts: int,
    start: np.ndarray,
) -> np.ndarray:
    """One free fit of one resample; NaN if it fails."""
    ok = ~np.isnan(r)
    if np.sum(ok) < 8:
        return np.full(9, np.nan)
    try:
        p, sse, r2 = speed_fits.fit(
            sf[ok],
            tf[ok],
            r[ok],
            min_xi,
            max_xi,
            numberStartPoints=starts,
            SpecificStartPoint=start,
        )
    except ValueError:
        return np.full(9, np.nan)
    return np.concatenate([p, [sse, r2]])


def fit(
    sf: Any,
    tf: Any,
    trials: Any,
    numBootstrap: int,  # noqa: N803
    *,
    min_xi: float = -4,
    max_xi: float = 4,
    PointEstimate: Any = None,  # noqa: N803
    pointEstimateStartPoints: int = 40,  # noqa: N803
    numberStartPoints: int = 5,  # noqa: N803
    scaleResiduals: bool = True,  # noqa: N803
    RandomSeed: int | str | None = "shuffle",  # noqa: N803
    useParallel: bool = False,  # noqa: N803
) -> tuple[np.ndarray, dict[str, Any]]:
    """Bootstrap the free speed-tuning fit over single trials.

    MATLAB equivalent: ``vis.speed.bootstrap.fit``

    Repeats ``vis.speed.fit``, with xi free, on resamples of the condition
    means (:func:`resample`). Each fit starts from the point estimate and from
    a few random points.

    Args:
        sf: Spatial frequency (cycles/deg) of each condition.
        tf: Temporal frequency (Hz) of each condition.
        trials: Single-trial responses, one row per condition (NaN where a
            condition has fewer trials).
        numBootstrap: Number of resamples.
        min_xi: Lower limit of xi. The values to be tested, e.g. 0 and 1,
            should be well inside the limits.
        max_xi: Upper limit of xi.
        PointEstimate: The 7 parameters of the fit to the observed means. If
            not given, it is computed here.
        pointEstimateStartPoints: Random starting points of that fit.
        numberStartPoints: Random starting points of each bootstrap fit.
        scaleResiduals: See :func:`resample`.
        RandomSeed: Seed of the resampling. The fits draw their own starting
            points afresh.
        useParallel: Run the fits in several processes, one per processor. A
            script that uses this needs the usual
            ``if __name__ == "__main__":`` guard.

    Returns:
        ``(B, info)``. B has one row per resample with the columns A, zeta, xi,
        sigma_sf, sigma_tf, sf0, tf0, sse, r_squared; a row is NaN if that fit
        failed. info is a dict with ``columns``, ``pointEstimate``,
        ``pointEstimateSSE``, ``pointEstimateR2``, ``resampledMeans`` (one
        column per resample), ``min_xi``, ``max_xi``, ``numberStartPoints`` and
        ``scaleResiduals``.

    Raises:
        ValueError: If sf, tf and the rows of trials do not match, or
            PointEstimate does not have 7 elements.
    """
    sf = np.asarray(sf, dtype=float).ravel()
    tf = np.asarray(tf, dtype=float).ravel()
    trials = np.atleast_2d(np.asarray(trials, dtype=float))
    if tf.size != sf.size or trials.shape[0] != sf.size:
        raise ValueError("sf, tf and the rows of trials must all have one entry per condition.")
    has_trials = np.any(~np.isnan(trials), axis=1)
    observed = np.full(sf.size, np.nan)
    observed[has_trials] = np.nanmean(trials[has_trials], axis=1)

    if PointEstimate is None or np.size(PointEstimate) == 0:
        pe, pe_sse, pe_r2 = speed_fits.fit(
            sf, tf, observed, min_xi, max_xi, numberStartPoints=pointEstimateStartPoints
        )
    else:
        pe = np.asarray(PointEstimate, dtype=float).ravel()
        if pe.size != 7:
            raise ValueError("PointEstimate must have 7 elements.")
        pe_sse = float(np.sum((observed - tuningfunc(sf, tf, pe)) ** 2))
        sst = float(np.sum((observed - np.mean(observed)) ** 2))
        pe_r2 = 1 - pe_sse / max(sst, np.finfo(float).eps)
    start = pe.copy()
    start[2] = np.clip(start[2], min_xi, max_xi)

    # every resample is drawn first, so that the result does not depend on
    # how the fits are then run
    stream = speed_fits._randomstream(RandomSeed)
    resampled = np.column_stack(
        [resample(trials, stream, scaleResiduals=scaleResiduals) for _ in range(numBootstrap)]
    )
    fit_one = partial(
        _fit_one, sf=sf, tf=tf, min_xi=min_xi, max_xi=max_xi, starts=numberStartPoints, start=start
    )
    if useParallel:
        with ProcessPoolExecutor() as pool:
            rows = list(pool.map(fit_one, resampled.T, chunksize=4))
    else:
        rows = [fit_one(r) for r in resampled.T]

    info = {
        "columns": list(COLUMNS),
        "pointEstimate": pe,
        "pointEstimateSSE": pe_sse,
        "pointEstimateR2": pe_r2,
        "resampledMeans": resampled,
        "min_xi": min_xi,
        "max_xi": max_xi,
        "numberStartPoints": numberStartPoints,
        "scaleResiduals": scaleResiduals,
    }
    return np.vstack(rows), info
