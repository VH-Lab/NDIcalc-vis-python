"""The mean waveform of the spikes of a cell in the course of a recording.

MATLAB equivalent: ``+ndi/+fun/+spiketrains/mean_spike_waveforms.m``
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import cheby1, filtfilt

__all__ = ["mean_spike_waveforms"]


def _round(x: float) -> int:
    """MATLAB's round: halves go away from 0."""
    return int(np.copysign(np.floor(abs(x) + 0.5), x))


def mean_spike_waveforms(
    spiking_element: Any,
    epoch_id: str,
    *,
    spike_window_before_time: float = -0.001,
    spike_window_after_time: float = 0.002,
    averaging_window: float = 60,
    averaging_window_step: float = 300,
    filter_padding: float = 0.050,
    cheby_order: int = 4,
    cheby_R: float = 0.5,  # noqa: N803
    cheby_cutoff: float = 300,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """The mean and standard deviation of the spike waveforms at several times in an epoch.

    MATLAB equivalent: ndi.fun.spiketrains.mean_spike_waveforms

    The waveforms are read from the voltage recording the cell was found in,
    and high pass filtered. They are averaged over the first
    ``averaging_window`` seconds after every ``averaging_window_step``
    seconds, except that the last interval ends where the recording does.

    Args:
        spiking_element: The ndi element of type 'spikes', derived from a probe.
        epoch_id: The id of its epoch.
        spike_window_before_time: The start of a waveform, in seconds from the
            time of the spike; negative for a time before it.
        spike_window_after_time: The end of a waveform.
        averaging_window: How long each interval is, in seconds.
        averaging_window_step: The time between the starts of the intervals.
        filter_padding: How much more to read on each side of a waveform, in
            seconds, for the filter.
        cheby_order: The order of the Chebyshev type I filter.
        cheby_R: Its ripple in the pass band, in decibels.
        cheby_cutoff: Its cutoff frequency, in Hz.

    Returns:
        ``(mean_waves, std_waves, parameters)``. The first two are samples x
        channels x intervals, with NaN for an interval with no spikes.
        ``parameters`` is a dict with ``interval_center_times``,
        ``number_of_spikes_per_interval`` (without the spikes too close to an
        end of the recording), ``sample_times``, ``s0`` and ``s1``, the first
        and last sample relative to the spike, and ``sample_rate``.

    Raises:
        ValueError: If there is no such epoch, it is not derived from a probe,
            or the probe has no local clock or sample rate.
    """
    epochs = [e for e in spiking_element.epochtable()[0] if e["epoch_id"] == epoch_id]
    if not epochs:
        raise ValueError(f"The element has no epoch {epoch_id}.")
    source = epochs[0]["underlying_epochs"]
    if not source:
        raise ValueError(f"Epoch {epoch_id} of the element is not derived from a recording.")
    probe, probe_epoch = source["underlying"], source["epoch_id"]
    times = [
        t0_t1
        for clock, t0_t1 in zip(source["epoch_clock"], source["t0_t1"], strict=True)
        if str(getattr(clock, "type", clock)) == "dev_local_time"
    ]
    if not times:
        raise ValueError(f"Epoch {probe_epoch} of the recording has no clock dev_local_time.")
    t0, t1 = times[0]

    sample_rate = probe.samplerate(probe_epoch)
    if not sample_rate > 0:
        raise ValueError(f"The sample rate of epoch {probe_epoch} of the recording is not known.")
    num_channels = probe.readtimeseries(probe_epoch, t0, t0 + 1 / sample_rate)[0].shape[1]
    B, A = cheby1(cheby_order, cheby_R, cheby_cutoff / (0.5 * sample_rate), "high")  # noqa: N806
    spiketimes = np.ravel(spiking_element.readtimeseries(epoch_id, -np.inf, np.inf)[1])

    starts = np.array([t0], dtype=float)
    if t1 >= averaging_window and t1 > t0:
        starts = np.arange(t0, t1, averaging_window_step, dtype=float)
    ends = starts + averaging_window
    starts[-1], ends[-1] = t1 - averaging_window, t1

    s0 = _round(spike_window_before_time * sample_rate)
    s1 = _round(spike_window_after_time * sample_rate)
    first = _round((spike_window_before_time - filter_padding) * sample_rate)
    last = _round((spike_window_after_time + filter_padding) * sample_rate)

    means, stds = np.full((2, s1 - s0 + 1, num_channels, starts.size), np.nan)
    counts = []
    for i, (start, end) in enumerate(zip(starts, ends, strict=True)):
        waves = []
        for spike in spiketimes[(spiketimes >= start) & (spiketimes <= end)]:
            data = probe.readtimeseries(
                probe_epoch, spike + first / sample_rate, spike + last / sample_rate
            )[0]
            if data is not None and len(data) == last - first + 1:
                filtered = filtfilt(
                    B, A, data, axis=0, padtype="odd", padlen=3 * (max(len(A), len(B)) - 1)
                )
                waves.append(filtered[s0 - first : s1 - first + 1])
        counts.append(len(waves))
        if waves:
            means[:, :, i] = np.mean(waves, axis=0)
            stds[:, :, i] = np.std(waves, axis=0, ddof=min(1, len(waves) - 1))
    return (
        means,
        stds,
        {
            "interval_center_times": (starts + ends) / 2,
            "number_of_spikes_per_interval": np.array(counts),
            "sample_times": np.arange(s0, s1 + 1) / sample_rate,
            "s0": s0,
            "s1": s1,
            "sample_rate": sample_rate,
        },
    )
