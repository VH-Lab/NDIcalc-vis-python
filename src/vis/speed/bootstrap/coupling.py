"""Tests and classifications of the coupling index xi from bootstrap fits.

MATLAB equivalents: ``+vis/+speed/+bootstrap/`` xi_test.m, indexes.m
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from scipy.stats import norm

__all__ = ["indexes", "xi_test"]

NAN = float("nan")


def _quantile(x: np.ndarray, p: list[float]) -> np.ndarray:
    x = x[~np.isnan(x)]
    return np.quantile(x, p) if x.size else np.full(len(p), np.nan)


def xi_test(
    xi_boot: Any,
    xi_hat: float,
    xi0: Any,
    *,
    method: Literal["percentile", "basic", "bc"] = "percentile",
    confidenceLevel: float = 95,  # noqa: N803
) -> dict[str, Any]:
    """Bootstrap test of whether the coupling index xi differs from a value.

    MATLAB equivalent: ``vis.speed.bootstrap.xi_test``

    Args:
        xi_boot: Bootstrap estimates of xi. NaNs are ignored.
        xi_hat: The estimate of xi from the observed data.
        xi0: The hypothesized value, or several.
        method: ``'percentile'``: xi0 is rejected if it is outside the
            percentile interval of xi_boot. ``'basic'``: that interval is
            reflected about xi_hat. ``'bc'``: the percentile interval,
            corrected for a bootstrap median that differs from xi_hat.
        confidenceLevel: Coverage of the interval, in percent.

    Returns:
        A dict with ``p`` (two-sided p-value of xi == xi0; an array if xi0 is),
        ``ci`` (low and high end of the interval), ``method``,
        ``confidenceLevel``, ``numBootstrap`` (estimates used) and ``xi0``.
    """
    if method not in ("percentile", "basic", "bc"):
        raise ValueError(f"Unknown method {method!r}: use 'percentile', 'basic' or 'bc'.")
    if not 0 < confidenceLevel < 100:
        raise ValueError("confidenceLevel must be between 0 and 100.")
    x = np.asarray(xi_boot, dtype=float).ravel()
    x = x[~np.isnan(x)]
    S = x.size  # noqa: N806
    alpha = 1 - confidenceLevel / 100
    values = np.asarray(xi0, dtype=float)
    out = {
        "method": method,
        "confidenceLevel": confidenceLevel,
        "numBootstrap": S,
        "xi0": xi0,
        "p": np.full(values.shape, np.nan)[()],
        "ci": np.full(2, np.nan),
    }
    if S == 0:
        return out

    def percentile_p(v: float) -> float:
        return min(1.0, 2 * min(1 + np.sum(x <= v), 1 + np.sum(x >= v)) / (S + 1))

    def z_of(v: float) -> float:
        # mid-rank empirical CDF, kept where its inverse normal is finite
        F = (np.sum(x < v) + 0.5 * np.sum(x == v)) / S  # noqa: N806
        return float(norm.ppf(np.clip(F, 1 / (S + 1), S / (S + 1))))

    if method == "bc":
        z0, z_a = z_of(xi_hat), norm.ppf(1 - alpha / 2)
        out["ci"] = _quantile(x, [norm.cdf(2 * z0 - z_a), norm.cdf(2 * z0 + z_a)])
        p = [min(1.0, 2 * norm.sf(abs(z_of(v) - 2 * z0))) for v in values.ravel()]
    else:
        out["ci"] = _quantile(x, [alpha / 2, 1 - alpha / 2])
        if method == "percentile":
            p = [percentile_p(v) for v in values.ravel()]
        else:
            out["ci"] = 2 * xi_hat - out["ci"][::-1]
            p = [percentile_p(2 * xi_hat - v) for v in values.ravel()]
    out["p"] = np.reshape(p, values.shape)[()]
    return out


def _threshold(value: Any, name: str) -> Any:
    v = np.asarray(value, dtype=float)
    if v.size == 0 or np.any(v < 0):
        raise ValueError(f"{name} must be one or more numbers that are not negative.")
    return float(v) if v.ndim == 0 else v.ravel()


def indexes(
    B: Any,  # noqa: N803
    pointEstimate: Any,  # noqa: N803
    *,
    alpha: float = 0.05,
    method: Literal["percentile", "basic", "bc"] = "percentile",
    deltaInseparable: Any = 0.2,  # noqa: N803
    deltaSpeedTuned: Any = 0.5,  # noqa: N803
    tfShiftOctaves: Any = 1,  # noqa: N803
    speedConstancyOctaves: Any = 1,  # noqa: N803
    min_xi: float = -4,
    max_xi: float = 4,
    sfRange: Any = None,  # noqa: N803
) -> dict[str, Any]:
    """Spatiotemporal coupling indexes and classifications from bootstrap fits.

    MATLAB equivalent: ``vis.speed.bootstrap.indexes``

    Nothing is fit, so indexes can be computed again from stored fits. In the
    model the preferred temporal frequency varies as SF^xi, so across a cell's
    spatial frequency passband of B octaves (its full width at half maximum)
    the preferred temporal frequency shifts by ``xi*B`` octaves and the
    preferred speed by ``(xi-1)*B`` octaves.

    Args:
        B: The bootstrap fits, from ``vis.speed.bootstrap.fit``. Rows with NaN
            parameters are ignored.
        pointEstimate: The 7 parameters of the fit to the observed data.
        alpha: Significance level. Two-sided tests use the (1-alpha) interval;
            equivalence and minimum-effect tests the (1-2*alpha) interval.
        method: Method of the interval and p-values of xi; see
            :func:`xi_test`. Derived quantities use percentile intervals.
        deltaInseparable: Smallest coupling that counts, for the minimum-effect
            rule of inseparability.
        deltaSpeedTuned: Margin around xi = 1 of the equivalence rule of speed
            tuning.
        tfShiftOctaves: The preferred temporal frequency must shift by more
            than this across the passband, for the passband rule of
            inseparability.
        speedConstancyOctaves: The preferred speed must change by less than
            this across the passband, for the passband rule of speed tuning.
        min_xi: Lower limit of xi in the fits.
        max_xi: Upper limit of xi in the fits.
        sfRange: Lowest and highest spatial frequency shown, to find fits whose
            sf0 is at an edge of the range.

        Each of the four thresholds may be a list; the results that depend on
        it are then arrays with one element per value.

    Returns:
        A dict of dicts:

        - ``xi``: ``estimate``, ``bootstrapMedian``, ``se``, ``ci``, ``ci90``,
          ``ciWidth``, ``p0`` and ``p1`` (p-values of xi == 0 and xi == 1),
          ``probPositive``, ``probNegative``, ``fracAtBound``
        - ``inseparable``: ``differentFrom0``, ``minimumEffect``, ``passband``
        - ``speedTuned``: ``priebe`` (the interval of xi excludes 0 and
          includes 1), ``equivalence``, ``passband``, ``probNearOne``
        - ``tfShiftOctaves``, ``speedChangeOctaves``, ``passbandOctaves``,
          ``preferredSpeed``: ``estimate``, ``ci``, ``ci90``
        - ``quality``: ``numBootstrap`` (fits used), ``medianR2``,
          ``fracSF0AtLowEdge``, ``fracSF0AtHighEdge`` (NaN without sfRange)
        - ``parameters``: the options used
    """
    pe = np.asarray(pointEstimate, dtype=float).ravel()
    if pe.size != 7:
        raise ValueError("pointEstimate must have 7 elements.")
    if not 0 < alpha < 0.5:
        raise ValueError("alpha must be between 0 and 0.5.")
    B = np.asarray(B, dtype=float)  # noqa: N806
    if B.ndim != 2 or B.shape[1] != 9:
        raise ValueError("B must have 9 columns.")
    dI = _threshold(deltaInseparable, "deltaInseparable")  # noqa: N806
    dS = _threshold(deltaSpeedTuned, "deltaSpeedTuned")  # noqa: N806
    shift_limit = _threshold(tfShiftOctaves, "tfShiftOctaves")
    speed_limit = _threshold(speedConstancyOctaves, "speedConstancyOctaves")

    B = B[~np.any(np.isnan(B[:, :7]), axis=1)]  # noqa: N806
    S = B.shape[0]  # noqa: N806

    def fraction(which: np.ndarray) -> float:
        return float(np.sum(which) / S) if S else NAN

    def median(x: np.ndarray) -> float:
        x = x[~np.isnan(x)]
        return float(np.median(x)) if x.size else NAN

    def summary(estimate: float, samples: np.ndarray) -> dict[str, Any]:
        return {
            "estimate": float(estimate),
            "ci": _quantile(samples, [alpha / 2, 1 - alpha / 2]),
            "ci90": _quantile(samples, [alpha, 1 - alpha]),
        }

    def outside(ci: np.ndarray, d: Any) -> Any:
        return np.all(np.isfinite(ci)) & ((ci[0] > d) | (ci[1] < -np.asarray(d)))

    def inside(ci: np.ndarray, low: Any, high: Any) -> Any:
        return np.all(np.isfinite(ci)) & (ci[0] >= low) & (ci[1] <= high)

    octaves = 2 * np.sqrt(2 * np.log(2)) / np.log10(2)  # full width per unit of sigma_sf
    xi, width = B[:, 2], octaves * B[:, 3]
    xi_hat, width_hat = float(pe[2]), octaves * pe[3]

    two_sided = xi_test(xi, xi_hat, [0, 1], method=method, confidenceLevel=100 * (1 - alpha))
    one_sided = xi_test(xi, xi_hat, 0, method=method, confidenceLevel=100 * (1 - 2 * alpha))
    ci, ci90 = two_sided["ci"], one_sided["ci"]
    p0, p1 = (float(p) for p in two_sided["p"])
    tf_shift = summary(xi_hat * width_hat, xi * width)
    speed_change = summary((xi_hat - 1) * width_hat, (xi - 1) * width)
    different = p0 < alpha

    quality = {
        "numBootstrap": S,
        "medianR2": median(B[:, 8]),
        "fracSF0AtLowEdge": NAN,
        "fracSF0AtHighEdge": NAN,
    }
    if sfRange is not None and np.size(sfRange):
        log_sf0 = np.log10(B[:, 5])
        quality["fracSF0AtLowEdge"] = fraction(np.abs(log_sf0 - np.log10(np.min(sfRange))) < 1e-3)
        quality["fracSF0AtHighEdge"] = fraction(np.abs(log_sf0 - np.log10(np.max(sfRange))) < 1e-3)

    near_one = [fraction(np.abs(xi - 1) <= d) for d in np.atleast_1d(dS)]
    return {
        "xi": {
            "estimate": xi_hat,
            "bootstrapMedian": median(xi),
            "se": float(np.std(xi, ddof=1)) if S > 1 else NAN,
            "ci": ci,
            "ci90": ci90,
            "ciWidth": float(ci[1] - ci[0]),
            "p0": p0,
            "p1": p1,
            "probPositive": fraction(xi > 0),
            "probNegative": fraction(xi < 0),
            "fracAtBound": fraction((np.abs(xi - min_xi) < 1e-3) | (np.abs(xi - max_xi) < 1e-3)),
        },
        "tfShiftOctaves": tf_shift,
        "speedChangeOctaves": speed_change,
        "passbandOctaves": summary(width_hat, width),
        "preferredSpeed": summary(pe[6] / pe[5], B[:, 6] / B[:, 5]),
        "inseparable": {
            "differentFrom0": different,
            "minimumEffect": outside(ci90, dI),
            "passband": outside(tf_shift["ci90"], shift_limit),
        },
        "speedTuned": {
            "priebe": different and p1 >= alpha,
            "equivalence": different & inside(ci90, 1 - np.asarray(dS), 1 + np.asarray(dS)),
            "passband": different
            & inside(speed_change["ci90"], -np.asarray(speed_limit), speed_limit),
            "probNearOne": near_one[0] if np.ndim(dS) == 0 else np.array(near_one),
        },
        "quality": quality,
        "parameters": {
            "alpha": alpha,
            "method": method,
            "deltaInseparable": dI,
            "deltaSpeedTuned": dS,
            "tfShiftOctaves": shift_limit,
            "speedConstancyOctaves": speed_limit,
            "min_xi": min_xi,
            "max_xi": max_xi,
            "sfRange": sfRange,
        },
    }
