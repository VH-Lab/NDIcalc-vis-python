"""The spike-triggered average of a Hartley stimulus.

MATLAB equivalents: ``+vis/+revcorr/`` get_frames.m,
hartley_stimulus_resampled_time.m, generate_STA.m, recover_sta.m, get_t0.m,
sta_pipeline.m, setRF.m, calculateHartleyResponse.m, json_file_processor.m
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from vlt.math.stepfunc import stepfunc
from vlt.neuro.reverse_correlation.hartley.hartley_image import hartley_image

from .significance import calc_significance, get_cmap

__all__ = [
    "calculateHartleyResponse",
    "generate_STA",
    "get_frames",
    "get_t0",
    "hartley_stimulus_resampled_time",
    "json_file_processor",
    "recover_sta",
    "setRF",
    "sta_pipeline",
]


def _column(x: Any) -> np.ndarray:
    return np.asarray(x, dtype=float).ravel()


def _colon(first: float, step: float, last: float) -> np.ndarray:
    """MATLAB's ``first:step:last``, which counts from both ends."""
    n = int(np.floor((last - first) / step * (1 + 1e-15) + 1e-10))
    if n < 0:
        return np.zeros(0)
    end = first + n * step
    k = np.arange(n + 1)
    return np.where(k <= n // 2, first + k * step, end - (n - k) * step)


def _linspace(first: float, last: float, n: int) -> np.ndarray:
    """MATLAB's ``linspace``, with the same rounding."""
    if n < 2:
        return np.full(max(n, 0), last, dtype=float)
    t = first + np.arange(n) * (last - first) / (n - 1)
    t[-1] = last
    return t


def get_t0(t1: float, delta_t: float) -> tuple[float, float]:
    """The time to begin and end a reconstruction that lasts DELTA_T and ends at T1.

    MATLAB equivalent: ``vis.revcorr.get_t0``
    """
    return t1 - delta_t, t1


def get_frames(
    s: Any, kx_v: Any, ky_v: Any, frameTimes: Any, t0: float, t1: float  # noqa: N803
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """The frames of a Hartley stimulus in the interval from T0 to T1.

    MATLAB equivalent: ``vis.revcorr.get_frames``

    The frame that is on the screen at T0 is given the time T0, and the frame
    after the interval is added. Before the first frame and after the last one
    there are frames with s, kx and ky equal to 0 (a grey screen).

    As in MATLAB, an interval between two frames, with no frame starting in
    it, gives the single frame at T0.

    Args:
        s: The sign of each frame.
        kx_v: The kx number of each frame.
        ky_v: The ky number of each frame.
        frameTimes: The time of each frame, in increasing order.
        t0: The start of the interval.
        t1: The end of the interval.

    Returns:
        ``(hartley_stimulus_parameters, hartley_stimulus_times)``, where the
        first is a dict with ``s``, ``kx_v`` and ``ky_v``.
    """
    ft = _column(frameTimes)
    numbers = np.vstack([_column(s)[: ft.size], _column(kx_v)[: ft.size], _column(ky_v)[: ft.size]])
    if numbers.shape[1] < ft.size:
        raise ValueError(f"There are {ft.size} frame times but {numbers.shape[1]} Hartley numbers.")
    numbers, times = _get_frames(numbers, ft, t0, t1)
    return {"s": numbers[0], "kx_v": numbers[1], "ky_v": numbers[2]}, times


def _get_frames(
    numbers: np.ndarray, ft: np.ndarray, t0: float, t1: float
) -> tuple[np.ndarray, np.ndarray]:
    """get_frames, with s, kx and ky as the rows of NUMBERS."""
    grey = np.zeros((3, 1))
    if t0 < ft[0] and t1 < ft[0]:
        return np.zeros((3, 2)), np.array([t0, t1])

    # frames low to high-1 start in the interval
    low, high = np.searchsorted(ft, t0, "left"), np.searchsorted(ft, t1, "right")
    before, after = [], []
    if t0 < ft[0]:
        before = [(grey, t0)]
    if t1 > ft[-1]:
        after = [(grey, t1)]
    if t0 > ft[-1]:
        before = [(grey, t0)]

    # the frame that is shown at t0, unless a frame starts just then
    if not before and not (low < high and ft[low] == t0):
        before = [(numbers[:, low - 1 : low], t0)]
        if low >= high:
            return before[0][0], np.array([t0])

    # the frame after the interval
    last = t1 if after else ft[high - 1]
    if last != t1:
        i = min(high, ft.size - 1)
        after = [(numbers[:, i : i + 1], ft[i])]

    return (
        np.hstack([n for n, _ in before] + [numbers[:, low:high]] + [n for n, _ in after]),
        np.concatenate([[t for _, t in before], ft[low:high], [t for _, t in after]]),
    )


def _shown(
    numbers: np.ndarray, ft: np.ndarray, t0: float, t1: float, n: int
) -> tuple[np.ndarray, np.ndarray]:
    """s, kx and ky (rows) at N times from T0 to T1, and these times."""
    frames, times = _get_frames(numbers, ft, t0, t1)
    t = _linspace(t0, t1 - np.finfo(float).eps, n)
    return stepfunc(times, frames, t)[0], t


def hartley_stimulus_resampled_time(
    M: int,  # noqa: N803
    hartley_stimulus_parameters: dict[str, Any],
    hartley_stimulus_times: Any,
    t0: float,
    t1: float,
    numTimesteps: int,  # noqa: N803
) -> tuple[np.ndarray, np.ndarray]:
    """The space-time picture of the stimulus in a time interval.

    MATLAB equivalent: ``vis.revcorr.hartley_stimulus_resampled_time``

    Args:
        M: The size of the Hartley stimulus, in pixels.
        hartley_stimulus_parameters: The first output of :func:`get_frames`.
        hartley_stimulus_times: The second output of :func:`get_frames`.
        t0: The start of the picture.
        t1: The end of the picture.
        numTimesteps: The number of time steps from T0 to T1.

    Returns:
        ``(b, t)``: ``b[:, :, k]`` is the image on the screen at ``t[k]``. It
        is NaN at times that the frames do not cover.
    """
    p = hartley_stimulus_parameters
    t = _linspace(t0, t1 - np.finfo(float).eps, numTimesteps)
    numbers = np.vstack([_column(p["s"]), _column(p["kx_v"]), _column(p["ky_v"])])
    shown, _ = stepfunc(hartley_stimulus_times, numbers, t)
    return np.stack([hartley_image(*shown[:, k], M) for k in range(t.size)], axis=2), t


def generate_STA(  # noqa: N802
    s: Any,
    kx_v: Any,
    ky_v: Any,
    frameTimes: Any,  # noqa: N803
    spiketimes: Any,
    rf_range: float,
    T_coords: Any,  # noqa: N803
    tmax: int,
    M: int,  # noqa: N803
    progressFcn: Callable[[float], Any] | None = None,  # noqa: N803
) -> np.ndarray:
    """The spike-triggered average (STA) of a Hartley stimulus.

    MATLAB equivalent: ``vis.revcorr.generate_STA``

    Args:
        s: The sign of each frame.
        kx_v: The kx number of each frame.
        ky_v: The ky number of each frame.
        frameTimes: The time of each frame.
        spiketimes: The times of the spikes.
        rf_range: Not used; it is here because MATLAB has it.
        T_coords: The lags, measured backwards from each spike: a lag of 0.1
            is the stimulus 0.1 s before the spike, and -0.1 the stimulus
            0.1 s after it.
        tmax: The number of time steps of the reconstruction.
        M: The size of the stimulus, in pixels.
        progressFcn: Called with the fraction of the spikes that is done.

    Returns:
        An array of M x M x tmax. The lags are in REVERSE order: plane k holds
        the stimulus at the lag ``T_coords[tmax-1-k]``. Callers such as
        ``ndi.calc.vis.hartley`` reverse the third dimension.
    """
    T = _column(T_coords)  # noqa: N806
    spikes, ft = _column(spiketimes), _column(frameTimes)
    numbers = np.vstack([_column(s)[: ft.size], _column(kx_v)[: ft.size], _column(ky_v)[: ft.size]])

    # Adding up the image at every lag of every spike is slow. The same sum is
    # made here from how often each pair of kx and ky was shown at each lag.
    kx, x_index = np.unique(np.append(numbers[1], 0), return_inverse=True)
    ky, y_index = np.unique(np.append(numbers[2], 0), return_inverse=True)
    rows = np.vstack([numbers[0], x_index[:-1], y_index[:-1]])
    shown = np.empty((3, spikes.size, tmax))
    report_every = max(1, spikes.size // 20)
    for i, spike in enumerate(spikes):
        shown[:, i], _ = _shown(rows, ft, spike - T[-1], spike - T[0], tmax)
        if progressFcn is not None and ((i + 1) % report_every == 0 or i + 1 == spikes.size):
            progressFcn((i + 1) / spikes.size)

    plane = np.broadcast_to(np.arange(tmax), shown.shape[1:])
    known = ~np.isnan(shown[0])
    sign, xi, yi = shown[:, known]
    weights = np.zeros((ky.size, kx.size, tmax))
    np.add.at(weights, (yi.astype(int), xi.astype(int), plane[known]), sign)

    # cas(a+b) is the real plus the imaginary part of exp(ia)*exp(ib)
    pixels = 2j * np.pi * np.arange(M) / M
    total = np.einsum(
        "yr,yxt,xc->rct",
        np.exp(np.outer(ky, pixels)),
        weights,
        np.exp(np.outer(kx, pixels)),
        optimize=True,
    )
    sta = np.asarray(total.real + total.imag)
    sta[:, :, ~known.all(axis=0)] = np.nan
    if spikes.size == 0:  # 0/0 in MATLAB
        return np.full_like(sta, np.nan)
    return sta / spikes.size


def recover_sta(b: Any) -> np.ndarray:
    """The spike-triggered average from the reconstruction of every spike.

    MATLAB equivalent: ``vis.revcorr.recover_sta``

    Args:
        b: An array of M x M x tmax x N, with one reconstruction per spike.
    """
    return np.mean(np.asarray(b, dtype=float), axis=3)


def sta_pipeline(
    s: Any,
    kx_v: Any,
    ky_v: Any,
    frameTimes: Any,  # noqa: N803
    spiketimes: Any,
    T_coords: Any,  # noqa: N803
    X_coords: Any,  # noqa: N803
    Y_coords: Any,  # noqa: N803
    progressFcn: Callable[[float], Any] | None = None,  # noqa: N803
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The spike-triggered average, its significance and what is needed to plot it.

    MATLAB equivalent: ``vis.revcorr.sta_pipeline``

    Args:
        s: The sign of each frame.
        kx_v: The kx number of each frame.
        ky_v: The ky number of each frame.
        frameTimes: The time of each frame.
        spiketimes: The times of the spikes.
        T_coords: The lags; see :func:`generate_STA`.
        X_coords: The pixels of the stimulus. Only their number is used.
        Y_coords: Not used; the stimulus is square.
        progressFcn: Called with the fraction that is done.

    Returns:
        ``(sta, p_val, rescale, cmap)``. ``sta`` is as from
        :func:`generate_STA`, with the lags in reverse order. ``p_val`` is the
        cumulative probability of each value of ``sta`` if there were no
        relation to the stimulus: near 0 or near 1 is significant.
        ``rescale`` is ``p_val`` as numbers of colors in ``cmap``.
    """

    def report(fraction: float) -> None:
        if progressFcn is not None:
            progressFcn(fraction)

    T = _column(T_coords)  # noqa: N806
    rf_range = T[-1] - T[0]
    tmax = int(np.floor(rf_range / np.mean(np.diff(T)) + 0.5)) + 1
    M = np.size(X_coords)  # noqa: N806
    report(0)
    sta = generate_STA(
        s, kx_v, ky_v, frameTimes, spiketimes, rf_range, T, tmax, M, lambda f: report(0.7 * f)
    )
    report(0.7)
    _, p_val, rescale = calc_significance(sta, np.size(spiketimes))
    report(1)
    return sta, p_val, rescale, get_cmap()


def setRF(  # noqa: N802
    M: int, num_timesteps: int, dt: float  # noqa: N803
) -> tuple[np.ndarray, np.ndarray]:
    """The receptive field of a model cell: three cycles of a grating at one time lag.

    MATLAB equivalent: ``vis.revcorr.setRF``

    Args:
        M: The size of the receptive field, in pixels.
        num_timesteps: The number of time steps.
        dt: The duration of a time step.

    Returns:
        ``(rf, timelags)``: an array of M x M x num_timesteps, and the time of
        each step. The grating is at a quarter of the steps; the rest is 0.
    """
    rf = np.zeros((M, M, num_timesteps))
    impulse = max(1, int(np.floor(num_timesteps / 4 + 0.5)))
    rf[:, :, impulse - 1] = 100 * np.sin(2 * np.pi * np.arange(M) * (3 / M))
    return rf, np.arange(num_timesteps) * dt


def calculateHartleyResponse(  # noqa: N802
    s: Any,
    kx_v: Any,
    ky_v: Any,
    frameTimes: Any,  # noqa: N803
    rf: Any,
    *,
    rfDeltaT: float = 0.005,  # noqa: N803
    rfNumTimeSteps: int | None = None,  # noqa: N803
    responseDeltaT: float = 0.01,  # noqa: N803
    max_TimeBlock_StartTime: float = 500,  # noqa: N803
    threshold: float = 1,
    rfTimeRange: float | None = None,  # noqa: N803
    Verbose: bool = True,  # noqa: N803
    progressFcn: Callable[[float], Any] | None = None,  # noqa: N803
) -> tuple[np.ndarray, np.ndarray]:
    """The response of a model cell to a Hartley stimulus.

    MATLAB equivalent: ``vis.revcorr.calculateHartleyResponse``

    Args:
        s: The sign of each frame.
        kx_v: The kx number of each frame.
        ky_v: The ky number of each frame.
        frameTimes: The time of each frame.
        rf: The receptive field, M x M x time steps.
        rfDeltaT: The time step of the receptive field.
        rfNumTimeSteps: Its number of time steps. Default: the size of RF.
        responseDeltaT: The time step of the response.
        max_TimeBlock_StartTime: Only times before this one are calculated.
        threshold: There is a spike whenever the response is above this.
        rfTimeRange: The duration of the receptive field. Default:
            ``rfDeltaT`` times the number of its time steps.
        Verbose: Print the percentage that is done.
        progressFcn: Called with the fraction that is done.

    Returns:
        ``(response, spikeTimes)``: the response at each time step, starting
        at the first frame, and the times at which it is above the threshold.
    """
    rf = np.asarray(rf, dtype=float)
    M, _, steps = rf.shape  # noqa: N806
    n = steps if rfNumTimeSteps is None else rfNumTimeSteps
    if n != steps:
        raise ValueError(f"rfNumTimeSteps is {n}, but rf has {steps} time steps.")
    duration = rfDeltaT * steps if rfTimeRange is None else rfTimeRange
    ft = _column(frameTimes)
    numbers = np.vstack([_column(s)[: ft.size], _column(kx_v)[: ft.size], _column(ky_v)[: ft.size]])
    times = _colon(ft[0], responseDeltaT, ft[-1] + duration)
    times = times[times < max_TimeBlock_StartTime]

    # The mean of image times receptive field, for each kx, ky and time step.
    # The receptive field is applied backwards in time.
    kx, x_index = np.unique(np.append(numbers[1], 0), return_inverse=True)
    ky, y_index = np.unique(np.append(numbers[2], 0), return_inverse=True)
    rows = np.vstack([numbers[0], x_index[:-1], y_index[:-1]])
    pixels = 2j * np.pi * np.arange(M) / M
    product = np.einsum(
        "yr,rct,xc->yxt",
        np.exp(np.outer(ky, pixels)),
        rf[:, :, ::-1],
        np.exp(np.outer(kx, pixels)),
        optimize=True,
    )
    drive = (product.real + product.imag) / rf.size

    response = np.empty(times.size)
    k = np.arange(steps)
    report_every = max(1, times.size // 20)
    for i, t_end in enumerate(times):
        shown, _ = _shown(rows, ft, t_end - duration, t_end, steps)
        if np.isnan(shown).any():
            raise ValueError(f"The stimulus is not known at all times before {t_end} s.")
        response[i] = np.sum(shown[0] * drive[shown[2].astype(int), shown[1].astype(int), k])
        if (i + 1) % report_every == 0 or i + 1 == times.size:
            if Verbose:
                print(f"{100 * (i + 1) / times.size:.0f}%")
            if progressFcn is not None:
                progressFcn((i + 1) / times.size)
    return response, times[response > threshold]


def json_file_processor(
    filename: str | Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read the inputs of a reverse correlation from a JSON file.

    MATLAB equivalent: ``vis.revcorr.json_file_processor``

    The hartley calculator writes such files into the folder 'hartley' of the
    session.

    Returns:
        ``(s, kx_v, ky_v, frameTimes, spiketimes, T_coords, Y_coords)``
    """
    g = json.loads(Path(filename).read_text(encoding="utf-8"))
    numbers, coordinates = g["hartley_numbers"], g["reconstruction_properties"]
    return tuple(
        _column(v)
        for v in (
            numbers["S"],
            numbers["KXV"],
            numbers["KYV"],
            g["frameTimes"],
            g["spiketimes"],
            coordinates["T_coords"],
            coordinates["Y_coords"],
        )
    )
