"""The significance of a spike-triggered average, and its colors.

MATLAB equivalents: ``+vis/+revcorr/`` calc_significance.m, get_cdf_val.m,
get_sigma.m, get_cmap.m, rescale_p_image.m
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import norm
from vlt.math.rescale import rescale as vlt_rescale

__all__ = ["calc_significance", "get_cdf_val", "get_cmap", "get_sigma", "rescale_p_image"]


def get_sigma(spike_num: float) -> float:
    """The standard deviation of the sum of SPIKE_NUM values of a Hartley stimulus.

    MATLAB equivalent: ``vis.revcorr.get_sigma``
    """
    return float(np.sqrt(0.5) * np.sqrt(spike_num))


def get_cdf_val(x: Any, spike_num: float) -> Any:
    """The probability of a value below X in an average over SPIKE_NUM spikes.

    MATLAB equivalent: ``vis.revcorr.get_cdf_val``

    It is that of the normal distribution with mean 0 and standard deviation
    ``sqrt(0.5/spike_num)``. Without spikes it is NaN.
    """
    if spike_num == 0:
        return np.full(np.shape(x), np.nan)
    return norm.cdf(x, 0, np.sqrt(0.5) / np.sqrt(spike_num))


def _signed_log(cdf: np.ndarray) -> np.ndarray:
    """log10 of the two-sided p value: negative below the mean, positive above it."""
    with np.errstate(divide="ignore"):
        return np.where(cdf >= 0.5, -np.log10(2 * (1 - cdf)), np.log10(2 * cdf))


def calc_significance(sta: Any, spike_num: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The significance of every value of a spike-triggered average.

    MATLAB equivalent: ``vis.revcorr.calc_significance``

    Args:
        sta: The spike-triggered average.
        spike_num: The number of spikes it was made from.

    Returns:
        ``(p_val, cdf, rescale)``, arrays of the size of ``sta``. ``cdf`` is
        from :func:`get_cdf_val`. ``p_val`` is log10 of the two-sided p value,
        with the sign turned to positive for values above 0. ``rescale`` is
        ``p_val`` as numbers of colors in :func:`get_cmap`, and 0 where the
        value is not significant at 0.05.
    """
    cdf = np.asarray(get_cdf_val(np.asarray(sta, dtype=float), spike_num))
    p_val = _signed_log(cdf)
    weak, strong = np.log10(2 * 0.05), np.log10(2 * 1e-8)
    rescale = np.zeros(cdf.shape)
    high, low = p_val >= -weak, p_val <= weak
    rescale[high] = vlt_rescale(p_val[high], [-weak, -strong], [193, 256])
    rescale[low] = vlt_rescale(p_val[low], [strong, weak], [0, 64])
    return p_val, cdf, rescale


def rescale_p_image(
    cdf_image: Any,
    *,
    low_cut_off: float = float(np.log10(2 * 1e-5)),
    high_cut_off: float = float(np.log10(2 * 1e-10)),
    colortableentries: int = 256,
    low_entries: tuple[float, float] = (0, 64),
    high_entries: tuple[float, float] = (193, 256),
) -> np.ndarray:
    """Turn an image of probabilities into colors, with only very significant pixels colored.

    MATLAB equivalent: ``vis.revcorr.rescale_p_image``

    Args:
        cdf_image: Cumulative probabilities, such as ``p_val`` of
            ``sta_pipeline``.
        low_cut_off: log10 of the two-sided p value below which a pixel is
            colored. (The help of MATLAB has another default than its code,
            which is followed here.)
        high_cut_off: log10 of the p value at which the color is brightest.
        colortableentries: Not used, as in MATLAB.
        low_entries: The colors for values far below the mean.
        high_entries: The colors for values far above the mean.

    Returns:
        Numbers of colors in :func:`get_cmap`; 128 (black) if not significant.
    """
    adjusted = _signed_log(np.asarray(cdf_image, dtype=float))
    rescale = np.full(adjusted.shape, 128.0)
    high, low = adjusted >= -low_cut_off, adjusted <= low_cut_off
    rescale[high] = vlt_rescale(adjusted[high], [-low_cut_off, -high_cut_off], high_entries)
    rescale[low] = vlt_rescale(adjusted[low], [high_cut_off, low_cut_off], low_entries)
    return rescale


def get_cmap() -> np.ndarray:
    """The 256 colors for plots of significance, one row of red, green and blue each.

    MATLAB equivalent: ``vis.revcorr.get_cmap``

    Colors 1 to 64 go from bright blue to black, 193 to 256 from black to
    bright red, and those between are black.
    """
    cmap = np.zeros((256, 3))
    cmap[:64, 2] = np.linspace(1, 0, 64)
    cmap[192:, 0] = np.linspace(0, 1, 64)
    return cmap
