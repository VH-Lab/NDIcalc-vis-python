"""Views of a spike-triggered average.

MATLAB equivalents: ``+vis/+revcorr/`` rotate_sta.m, peak_time_profile.m,
stim_plot.m, test.m
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage
from vlt.image.prevailing_orientation import prevailing_orientation

from .reconstruction import (
    _linspace,
    calculateHartleyResponse,
    generate_STA,
    get_frames,
    hartley_stimulus_resampled_time,
    json_file_processor,
    setRF,
)

__all__ = ["peak_time_profile", "rotate_sta", "stim_plot", "test"]


def _causal(T_coords: Any) -> np.ndarray:  # noqa: N803
    T = np.asarray(T_coords, dtype=float).ravel()  # noqa: N806
    return (T >= 0) & (T <= 0.1)


def rotate_sta(
    T_coords: Any, sta: Any, prob_sta: Any  # noqa: N803
) -> tuple[float, np.ndarray, np.ndarray]:
    """Rotate a spike-triggered average to its prevailing orientation.

    MATLAB equivalent: ``vis.revcorr.rotate_sta``

    Args:
        T_coords: The lag of each plane of ``sta``, in seconds. The
            orientation is that of the mean over the lags from 0 to 0.1.
        sta: The spike-triggered average, X x Y x T.
        prob_sta: The significance of each value of ``sta``.

    Returns:
        ``(theta, sta, prob_sta)``: the orientation in radians, and the two
        arrays rotated by it. (The outermost pixels can differ from MATLAB's,
        where imrotate blends them with the 0 outside of the image.)
    """
    sta, prob_sta = np.asarray(sta, dtype=float), np.asarray(prob_sta, dtype=float)
    theta, _ = prevailing_orientation(np.mean(sta[:, :, _causal(T_coords)], axis=2))
    rotated = (
        ndimage.rotate(a, np.degrees(theta), axes=(1, 0), reshape=False, order=1, cval=0.0)
        for a in (sta, prob_sta)
    )
    return theta, *rotated


def peak_time_profile(
    T_coords: Any, sta: Any, pval_sta: Any  # noqa: N803
) -> tuple[np.ndarray, np.ndarray]:
    """The space x time profile of a receptive field at its strongest place.

    MATLAB equivalent: ``vis.revcorr.peak_time_profile``

    The strongest row of the image is found in the mean over the lags from 0
    to 0.1, after smoothing over 5 rows. The profile is the mean of that row
    and up to 4 rows on each side.

    Args:
        T_coords: The lag of each plane of ``sta``, in seconds.
        sta: The spike-triggered average, X x Y x T.
        pval_sta: The significance of each value of ``sta``.

    Returns:
        ``(t_profile, t_profile_pval)``, each Y x T.
    """
    sta, pval_sta = np.asarray(sta, dtype=float), np.asarray(pval_sta, dtype=float)
    strength = np.sum(np.abs(np.mean(sta[:, :, _causal(T_coords)], axis=2)), axis=1)
    location = int(np.argmax(np.convolve(strength, np.ones(5) / 5)[2:-2]))
    span = slice(max(0, location - 4), location + 5)
    return np.mean(sta[span], axis=0), np.mean(pval_sta[span], axis=0)


def _color_numbers(cmap: Any) -> dict[str, Any]:
    """The imshow options that draw the value k in row k of CMAP, counted from 1."""
    from matplotlib.colors import ListedColormap

    n = len(cmap)
    return {"cmap": ListedColormap(cmap), "vmin": 1, "vmax": n + 1, "interpolation": "nearest"}


def stim_plot(B: Any, cmap: Any = None, timelags: Any = None) -> dict[str, Any]:  # noqa: N803
    """Plot every plane of a stack of images in a new figure.

    MATLAB equivalent: ``vis.revcorr.stim_plot``

    Args:
        B: The stack, such as a stimulus or a spike-triggered average.
        cmap: The colors, one row each, if the values of B are numbers of
            colors. Default: gray, from the lowest to the highest value of
            each plane.
        timelags: The time of each plane, written below it.

    Returns:
        A dict with ``figure`` and ``axes``.
    """
    import matplotlib.pyplot as plt

    B = np.asarray(B)  # noqa: N806
    planes = B.shape[2]
    rows = 7 if planes <= 56 else int(np.ceil(planes / 8))
    fig = plt.figure()
    axes: list[Any] = []
    for i in range(planes):
        shared = axes[0] if axes else None
        ax = fig.add_subplot(rows, 8, i + 1, sharex=shared, sharey=shared)
        colors = {"cmap": "gray"} if cmap is None else _color_numbers(cmap)
        ax.imshow(B[:, :, i], **colors)
        ax.set_xticks([])
        ax.set_yticks([])
        if timelags is not None and i < len(timelags):
            ax.set_xlabel(f"{timelags[i]:.3f}")
        axes.append(ax)
    return {"figure": fig, "axes": axes}


def test(
    filename: str | Path,
    *,
    M: int = 200,  # noqa: N803
    reconstructionT0: float = -0.5,  # noqa: N803
    reconstructionT1: float = 0.5,  # noqa: N803
    reconstruction_deltat: float = 0.01,
    rfTimeRange: float = 0.2,  # noqa: N803
    max_TimeBlock_StartTime: float = 500,  # noqa: N803
    rfDeltaT: float = 0.005,  # noqa: N803
    rfNumTimeSteps: int = 40,  # noqa: N803
    stimPlotT0: float = -0.1,  # noqa: N803
    stimPlotT1: float = 0.1,  # noqa: N803
    stimPlotDeltaT: float = 0.01,  # noqa: N803
    responseDeltaT: float = 0.01,  # noqa: N803
    threshold: float = 1,
    Verbose: bool = True,  # noqa: N803
) -> np.ndarray:
    """Demonstrate the reverse correlation: recover the receptive field of a model cell.

    MATLAB equivalent: ``vis.revcorr.test``

    Plots the receptive field, the response with its spikes, the stimulus
    around the first five spikes and the spike-triggered average.

    Args:
        filename: A JSON file with a Hartley stimulus; see
            ``json_file_processor``. MATLAB uses a file of its own repository,
            tests/+ndi/+unittest/+calc/+vis/1_hartley.json, if none is given.
        M: The size of the stimulus, in pixels.
        reconstructionT0: The first time lag of the average.
        reconstructionT1: The last time lag of the average.
        reconstruction_deltat: The time step of the average.
        rfTimeRange: The duration of the receptive field.
        max_TimeBlock_StartTime: The response is calculated up to this time.
        rfDeltaT: The time step of the receptive field.
        rfNumTimeSteps: The number of time steps of the receptive field.
        stimPlotT0: The start of the stimulus plots, relative to the spike.
        stimPlotT1: The end of the stimulus plots, relative to the spike.
        stimPlotDeltaT: The time step of the stimulus plots.
        responseDeltaT: The time step of the response.
        threshold: There is a spike whenever the response is above this.
        Verbose: Print the percentage that is done.

    Returns:
        The spike-triggered average, with the lags in reverse order.
    """
    import matplotlib.pyplot as plt

    rf, lags = setRF(M, rfNumTimeSteps, rfDeltaT)
    stim_plot(rf, None, lags)
    s, kx_v, ky_v, frame_times, *_ = json_file_processor(filename)
    response, spikes = calculateHartleyResponse(
        s,
        kx_v,
        ky_v,
        frame_times,
        rf,
        rfDeltaT=rfDeltaT,
        rfNumTimeSteps=rfNumTimeSteps,
        responseDeltaT=responseDeltaT,
        max_TimeBlock_StartTime=max_TimeBlock_StartTime,
        threshold=threshold,
        rfTimeRange=rfTimeRange,
        Verbose=Verbose,
    )
    times = frame_times[0] + np.arange(response.size) * responseDeltaT
    ax = plt.figure().add_subplot()
    ax.plot(times, response, "b-")
    ax.plot(spikes, np.interp(spikes, times, response), "ro", fillstyle="none")

    steps = int(np.ceil(round((stimPlotT1 - stimPlotT0) / stimPlotDeltaT, 9)))
    for spike in spikes[:5]:
        start, stop = spike + stimPlotT0, spike + stimPlotT1
        frames, shown_at = get_frames(s, kx_v, ky_v, frame_times, start, stop)
        b, t = hartley_stimulus_resampled_time(M, frames, shown_at, start, stop, steps)
        stim_plot(b, None, t - spike)

    bins = round((reconstructionT1 - reconstructionT0) / reconstruction_deltat)
    lags = _linspace(reconstructionT0, reconstructionT1, bins)
    sta = generate_STA(s, kx_v, ky_v, frame_times, spikes, rfTimeRange, lags, bins, M)
    stim_plot(sta, None, lags)
    return sta


test.__test__ = False  # not a test for pytest to collect
