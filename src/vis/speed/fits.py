"""Fits of the Priebe et al. (2006) speed tuning function.

MATLAB equivalents: ``+vis/+speed/`` fit.m, fit_nospeed.m, fit_fullspeed.m,
fit_priebe_triplet.m, speed_nested_f.m
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import f as f_distribution
from vlt.neuro.vision.speed.tuningfunc import tuningfunc

__all__ = ["fit", "fit_fullspeed", "fit_nospeed", "fit_priebe_triplet", "speed_nested_f"]

#: Most steps from one starting point. lsqcurvefit stops after 700 evaluations
#: for 7 parameters, and needs 8 per step for its finite differences. The best
#: result is always followed to the end.
MAX_STEPS = 87


def _randomstream(seed: int | str | None) -> Any:
    """What MATLAB's ``vis.randomstream`` returns, as a NumPy generator.

    An integer gives the same numbers as ``RandStream('twister','Seed',seed)``;
    ``'shuffle'`` a fresh private stream; None NumPy's global stream.
    """
    if seed is None:
        return np.random
    if seed == "shuffle":
        return np.random.RandomState()
    return np.random.RandomState(5489 if seed == 0 else seed)  # MATLAB's meaning of 0


def _model(
    sf: np.ndarray, tf: np.ndarray, P: np.ndarray, jacobian: bool = False  # noqa: N803
) -> np.ndarray:
    """``tuningfunc(sf, tf, P)``, or its derivatives by the 7 parameters (n x 7)."""
    if not jacobian:
        return np.asarray(tuningfunc(sf, tf, P))
    A, zeta, xi, sigma_sf, sigma_tf, sf0, tf0 = P  # noqa: N806
    ln10 = np.log(10)
    with np.errstate(all="ignore"):
        u = np.log10(sf) - np.log10(sf0)
        v = np.log10(tf) - (xi * u + np.log10(tf0))
        d = sigma_tf + zeta * v
        g = np.exp(-(u**2) / (2 * sigma_sf**2))
        e = np.exp(-(v**2) / (2 * d**2))
        c = np.exp(-1 / np.float64(zeta) ** 2)
        c_zeta = c * 2 / np.float64(zeta) ** 3
        h = A * g * e
        by_v = -h * v * sigma_tf / d**3
        by_u = -A * g * (e - c) * u / sigma_sf**2
        columns = [
            g * (e - c),
            h * v**3 / d**3 - A * g * np.nan_to_num(c_zeta),
            -by_v * u,
            A * g * (e - c) * u**2 / sigma_sf**3,
            h * v**2 / d**3,
            (xi * by_v - by_u) / (sf0 * ln10),
            -by_v / (tf0 * ln10),
        ]
    # where d is 0, exp(-Inf) wins over the division and the derivative is 0
    return np.nan_to_num(np.column_stack(columns), posinf=0, neginf=0)


def fit(
    SF: Any,  # noqa: N803
    TF: Any,  # noqa: N803
    R: Any,  # noqa: N803
    min_xi: float = 0,
    max_xi: float = 1,
    *,
    numberStartPoints: int = 40,  # noqa: N803
    SpecificStartPoint: Any = None,  # noqa: N803
    RandomSeed: int | str | None = "shuffle",  # noqa: N803
    Weights: Any = None,  # noqa: N803
) -> tuple[np.ndarray, float, float]:
    """Fit a two-dimensional Gaussian function to a speed tuning data set.

    MATLAB equivalent: ``vis.speed.fit``

    Starts a bounded least-squares fit of ``vis.speed.tuningfunc`` from many
    points and keeps the best one.

    Args:
        SF: Spatial frequency of each response.
        TF: Temporal frequency of each response.
        R: The measured responses.
        min_xi: Lower limit of the speed index xi.
        max_xi: Upper limit of the speed index xi.
        numberStartPoints: How many starting points to try.
        SpecificStartPoint: A 7xN array of further starting points.
        RandomSeed: Seed of the random components of the starting points. The
            default is a fresh draw on every call, which does not disturb
            NumPy's global stream. Pass an integer to repeat a particular run.
        Weights: Optional non-negative weight of each response (typically
            1/variance of each mean). The fit then minimizes the weighted sum
            of squared errors, and sse and r_squared are the weighted ones.

    Returns:
        ``(P, sse, r_squared)`` with P the 7 parameters
        ``[A, zeta, xi, sigma_sf, sigma_tf, sf0, tf0]``.

    Raises:
        ValueError: If Weights does not match R, if a lower limit is above its
            upper limit (as when every response is negative), or if the
            responses are not finite.

    Python-specific Notes:
        Uses ``scipy.optimize.least_squares`` where MATLAB uses
        ``lsqcurvefit``, so parameters agree to the tolerance of the fits.
    """
    sf, tf, r = (np.asarray(v, dtype=float).ravel() for v in (SF, TF, R))
    if Weights is None or np.size(Weights) == 0:
        w = np.ones(r.size)
    else:
        w = np.asarray(Weights, dtype=float).ravel()
        if w.size != r.size:
            raise ValueError("Weights must have one element per response.")
        if np.any(w < 0):
            raise ValueError("Weights must be non-negative.")
    sqw = np.sqrt(w)
    if not np.all(np.isfinite(r)):
        raise ValueError("The responses must be finite.")

    # Hard limits of the parameters. The widths and zeta are scaled by log(10)
    # because the function uses log10 and these were chosen for natural log.
    ln10 = np.log(10)
    upper = np.array([2 * r.max(), 3 * ln10, max_xi, 4 / ln10, 4 / ln10, sf.max(), tf.max()])
    lower = np.array([0, -3 * ln10, min_xi, 0.1 / ln10, 0.1 / ln10, sf.min(), tf.min()])
    if np.any(lower > upper):
        raise ValueError(f"A lower limit is above its upper limit: {lower} and {upper}.")

    stream = _randomstream(RandomSeed)
    starts = []
    for i in range(numberStartPoints):
        rule = i % 10 + 1
        zeta, xi, sigma_sf, sigma_tf = (
            (upper[k] - lower[k]) * stream.random_sample() + lower[k] for k in (1, 2, 3, 4)
        )
        starts.append(
            [
                0.2 * rule * r.max(),
                zeta,
                xi,
                sigma_sf,
                sigma_tf,
                0.1 * rule * sf.max(),
                0.1 * rule * tf.max(),
            ]
        )
    if SpecificStartPoint is not None and np.size(SpecificStartPoint):
        starts.extend(np.asarray(SpecificStartPoint, dtype=float).reshape(7, -1).T)

    # lsqcurvefit allows a parameter whose two limits are equal; least_squares
    # does not, so such a parameter is left out of the search.
    free = upper > lower

    def residuals(q: np.ndarray) -> np.ndarray:
        p = lower.copy()
        p[free] = q
        return sqw * (_model(sf, tf, p) - r)

    def jacobian(q: np.ndarray) -> np.ndarray:
        p = lower.copy()
        p[free] = q
        return sqw[:, None] * _model(sf, tf, p, jacobian=True)[:, free]

    def search(start: np.ndarray, max_nfev: int | None = None) -> Any:
        return least_squares(
            residuals,
            start,
            jac=jacobian,
            bounds=(lower[free], upper[free]),
            x_scale="jac",
            max_nfev=max_nfev,
        )

    # both optimizers move a start that is outside the limits to within them
    results = [search(np.clip(q, lower, upper)[free], MAX_STEPS) for q in starts]
    result = min(results, key=lambda found: found.cost)
    if result.status == 0:  # the best one was cut short
        result = search(result.x)
    best = lower.copy()
    best[free] = result.x
    sse = float(2 * result.cost)

    sst = np.sum(w * (r - np.sum(w * r) / max(np.sum(w), np.finfo(float).eps)) ** 2)
    return best, sse, 1.0 if sst == 0 else float(1 - sse / sst)


def fit_nospeed(
    SF: Any,  # noqa: N803
    TF: Any,  # noqa: N803
    R: Any,  # noqa: N803
    *,
    numberStartPoints: int = 40,  # noqa: N803
    SpecificStartPoint: Any = None,  # noqa: N803
    RandomSeed: int | str | None = "shuffle",  # noqa: N803
    Weights: Any = None,  # noqa: N803
) -> tuple[np.ndarray, float, float]:
    """:func:`fit` with no speed parameter (xi = 0): 6 free parameters.

    MATLAB equivalent: ``vis.speed.fit_nospeed``
    """
    return fit(
        SF,
        TF,
        R,
        0,
        0,
        numberStartPoints=numberStartPoints,
        SpecificStartPoint=SpecificStartPoint,
        RandomSeed=RandomSeed,
        Weights=Weights,
    )


def fit_fullspeed(
    SF: Any,  # noqa: N803
    TF: Any,  # noqa: N803
    R: Any,  # noqa: N803
    *,
    numberStartPoints: int = 40,  # noqa: N803
    SpecificStartPoint: Any = None,  # noqa: N803
    RandomSeed: int | str | None = "shuffle",  # noqa: N803
    Weights: Any = None,  # noqa: N803
) -> tuple[np.ndarray, float, float]:
    """:func:`fit` with full speed tuning (xi = 1): 6 free parameters.

    MATLAB equivalent: ``vis.speed.fit_fullspeed``
    """
    return fit(
        SF,
        TF,
        R,
        1,
        1,
        numberStartPoints=numberStartPoints,
        SpecificStartPoint=SpecificStartPoint,
        RandomSeed=RandomSeed,
        Weights=Weights,
    )


def speed_nested_f(n_obs: int, rss_full: float, rss_reduced: float) -> float:
    """Nested F-test of the speed model against a model with xi fixed.

    MATLAB equivalent: ``vis.speed.speed_nested_f``

    Args:
        n_obs: Number of data points.
        rss_full: Sum of squared errors of the full model (7 parameters).
        rss_reduced: Sum of squared errors of the reduced model (6 parameters).

    Returns:
        The probability of an F statistic this large if the reduced model
        were true.
    """
    p_full, p_reduced = 7, 6
    df1, df2 = p_full - p_reduced, n_obs - p_full
    delta_rss = rss_reduced - rss_full
    if delta_rss < 0:
        warnings.warn("Full model has higher error than reduced model. Check fits.", stacklevel=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        F_stat = np.float64(delta_rss / df1) / np.divide(rss_full, df2)  # noqa: N806
    return float(1 - f_distribution.cdf(F_stat, df1, df2))


def fit_priebe_triplet(
    sf: Any,
    tf: Any,
    r: Any,
    min_xi: float = 0,
    max_xi: float = 1,
    *,
    FitRandomSeed: int | str | None = None,  # noqa: N803
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Fit the three nested Priebe speed-tuning models.

    MATLAB equivalent: ``vis.speed.fit_priebe_triplet``

    Fits the model with xi = 0, with xi = 1, and with xi free. The free fit is
    also started from the two constrained fits, so it is never worse than they
    are.

    Args:
        sf: Spatial frequency of each response.
        tf: Temporal frequency of each response.
        r: The mean responses.
        min_xi: Lower limit of xi in the free fit.
        max_xi: Upper limit of xi in the free fit.
        FitRandomSeed: Seed of the starting points of each fit. If not given,
            the starting points are drawn afresh on every call.

    Returns:
        ``(f, f_no_speed, f_fullspeed, stats)``: the parameters of the free
        fit, of the fit with xi = 0 and of the fit with xi = 1, and a dict with
        ``sse``, ``sse_no_speed``, ``sse_fullspeed``, ``r_squared``,
        ``r_squared_no_speed``, ``r_squared_fullspeed``,
        ``partial_r2_no_speed``, ``partial_r2_fullspeed``,
        ``nested_F_no_speed_p_value`` and ``nested_F_fullspeed_p_value``.
    """
    seed = "shuffle" if FitRandomSeed is None else FitRandomSeed
    f_no, sse_no, r2_no = fit_nospeed(sf, tf, r, RandomSeed=seed)
    f_full, sse_full, r2_full = fit_fullspeed(sf, tf, r, RandomSeed=seed)
    f, sse, r_squared = fit(
        sf,
        tf,
        r,
        min_xi,
        max_xi,
        SpecificStartPoint=np.column_stack([f_no, f_full]),
        RandomSeed=seed,
    )
    n = np.size(r)
    stats = {
        "sse": sse,
        "sse_no_speed": sse_no,
        "sse_fullspeed": sse_full,
        "r_squared": r_squared,
        "r_squared_no_speed": r2_no,
        "r_squared_fullspeed": r2_full,
        "partial_r2_no_speed": (sse_no - sse) / sse_no if sse_no != 0 else 0.0,
        "partial_r2_fullspeed": (sse_full - sse) / sse_full if sse_full != 0 else 0.0,
        "nested_F_no_speed_p_value": speed_nested_f(n, sse, sse_no),
        "nested_F_fullspeed_p_value": speed_nested_f(n, sse, sse_full),
    }
    return f, f_no, f_full, stats
