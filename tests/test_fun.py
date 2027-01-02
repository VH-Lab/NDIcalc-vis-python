"""ndi.fun, ndi.test and the demonstrations of vis.speed.test."""

# ruff: noqa: N803, N806

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from ndi.element_timeseries import ndi_element_timeseries  # noqa: E402
from ndi.session.dir import ndi_session_dir  # noqa: E402
from ndi.subject import ndi_subject  # noqa: E402
from ndi.time import ndi_time_clocktype  # noqa: E402
from scipy.signal import cheby1, filtfilt  # noqa: E402

from ndi.fun.labelPlottedLine import labelPlottedLine  # noqa: E402
from ndi.fun.spiketrains import mean_spike_waveforms  # noqa: E402
from ndi.test.values_within_tolerance import values_within_tolerance  # noqa: E402
from vis.speed import tuningfunc  # noqa: E402
from vis.speed.test import fittest, responseplay  # noqa: E402

LOCAL = ndi_time_clocktype("dev_local_time")
RATE = 10000.0


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def test_label_plotted_line():
    ax = plt.figure().add_subplot()
    (line,) = ax.plot([1, 2])
    assert labelPlottedLine(line, "a fit") is line
    assert [t.get_text() for t in ax.legend().get_texts()] == ["a fit"]
    assert labelPlottedLine(None, "nothing to name") is None


@pytest.mark.parametrize(
    ("v1", "v2", "tolerance", "message"),
    [
        ([1, 2, 3], [1, 2, 3.05], 0.1, ""),
        (5, [[5]], 0.1, ""),
        ([], [], 0, ""),
        ([1, np.nan, np.inf], [1, np.nan, np.inf], 0.1, ""),
        ([1, 2, 3], [1, 2], 9, "Arrays of x are not the same size."),
        ([1, 2, 3], [[1, 2, 3]], 9, "Arrays of x are not the same size."),
        ([1, np.nan], [1, 2], 9, "Arrays of x do not have shared NaN indices"),
        ([1, np.inf], [1, -np.inf], 9, "Arrays of x do not have shared Inf indices"),
        ([1, 2], [1, 4], 1.5, "Differences in arrays of x exceed the tolerance provided 1.5"),
        ([1, 2], [1, 2], 0, ""),
        ([1, np.nan, np.inf], [1, np.nan, np.inf], 0, ""),
        ([1, 2], [1, 3], 0, "Differences in arrays of x exceed the tolerance provided 0"),
        (1, 2, 1, ""),
    ],
)
def test_values_within_tolerance(v1, v2, tolerance, message):
    assert values_within_tolerance(v1, v2, tolerance, "x") == (not message, message)


class Recording(ndi_element_timeseries):
    """A stored recording that knows its sample rate, like a probe."""

    def samplerate(self, epoch=None):
        return RATE


@pytest.fixture
def make_recording(tmp_path):
    """Makes a recording on 2 channels, with a spike at each time, and the cell it is from.

    The spikes are a wave of 1 ms, as large on channel 1 as SIZES and twice as
    large, and negative, on channel 2, on top of a slow drift.
    """

    def make(duration, times, sizes):
        S = ndi_session_dir("mock", tmp_path)
        subject = ndi_subject("mock@nosuchlab.org", "").newdocument()
        S.database_add(subject)
        probe = Recording(
            session=S, name="ctx", reference=1, type="n-trode", direct=False, subject_id=subject.id
        )
        S.database_add(probe.newdocument())
        t = np.arange(int(duration * RATE) + 1) / RATE
        voltage = np.zeros(t.size)
        for time, size in zip(times, sizes, strict=True):
            k = round(time * RATE)
            part = np.arange(max(k - 5, 0), min(k + 6, t.size))
            voltage[part] += size * np.cos(np.pi * (part - k) / 10) ** 2
        drift = 5 * np.sin(2 * np.pi * t)
        probe.addepoch(
            "t1",
            [LOCAL],
            [(0, duration)],
            t,
            np.column_stack([voltage, -2 * voltage]) + drift[:, None],
        )
        cell = ndi_element_timeseries(
            session=S,
            name="ctx_1",
            reference=1,
            type="spikes",
            underlying_element=probe,
            direct=False,
        )
        S.database_add(cell.newdocument())
        cell.addepoch("t1", [LOCAL], [(0, duration)], np.asarray(times), np.ones(len(times)))
        return cell

    return make


def test_mean_spike_waveforms(make_recording):
    # intervals of 1 s from 0 and 3, and the last second, from 5
    times = [0.2, 0.5, 1.5, 3.25, 5.5, 6.0]
    cell = make_recording(6, times, [10, 20, 99, 30, 40, 50])
    means, stds, parameters = mean_spike_waveforms(
        cell, "t1", averaging_window=1, averaging_window_step=3
    )
    assert parameters["sample_rate"] == RATE
    assert (parameters["s0"], parameters["s1"]) == (-10, 20)
    np.testing.assert_allclose(parameters["sample_times"], np.arange(-10, 21) / RATE)
    # edges at 0, 3 and 6 are two intervals, and the last one ends at 6
    np.testing.assert_allclose(parameters["interval_center_times"], [0.5, 5.5])
    # the spike at 6 is too close to the end
    assert parameters["number_of_spikes_per_interval"].tolist() == [2, 1]
    assert means.shape == stds.shape == (31, 2, 2)
    # nearly the same as if the whole recording had been filtered
    voltage = cell._underlying_element.readtimeseries("t1", 0, 6)[0]
    B, A = cheby1(4, 0.5, 300 / (RATE / 2), "high")
    whole = filtfilt(B, A, voltage, axis=0)
    expected = (whole[1990:2021] + whole[4990:5021]) / 2
    np.testing.assert_allclose(means[:, :, 0], expected, atol=0.1)
    assert means[:, 0, 0].argmax() == means[:, 0, 1].argmax() == 10
    np.testing.assert_allclose(means[:, 1], -2 * means[:, 0], atol=0.1)
    assert means[10, 0, 1] / means[10, 0, 0] == pytest.approx(40 / 15, rel=0.01)
    # the standard deviation of 2 values is their difference over the root of 2
    assert stds[10, 0, 0] / means[10, 0, 0] == pytest.approx(10 / np.sqrt(2) / 15, rel=0.01)
    np.testing.assert_array_equal(stds[:, :, 1], 0)


def test_mean_spike_waveforms_intervals(make_recording):
    cell = make_recording(6, [0.5], [10])
    means, stds, parameters = mean_spike_waveforms(
        cell, "t1", averaging_window=1, averaging_window_step=2.5
    )
    np.testing.assert_allclose(parameters["interval_center_times"], [0.5, 3, 5.5])
    assert parameters["number_of_spikes_per_interval"].tolist() == [1, 0, 0]
    assert np.isnan(means[:, :, 1:]).all() and np.isnan(stds[:, :, 1:]).all()
    assert np.isfinite(means[:, :, 0]).all()
    # as in MATLAB, an epoch shorter than the window is one interval that starts before it
    *_, parameters = mean_spike_waveforms(cell, "t1")
    assert parameters["interval_center_times"].tolist() == [6 - 30]
    assert parameters["number_of_spikes_per_interval"].tolist() == [1]
    with pytest.raises(ValueError, match="no epoch t2"):
        mean_spike_waveforms(cell, "t2")
    with pytest.raises(ValueError, match="not derived from a recording"):
        mean_spike_waveforms(cell._underlying_element, "t1")


def test_fittest(capsys):
    out = fittest()
    np.testing.assert_allclose(out["R"], tuningfunc(out["SF"], out["TF"], out["P"]))
    np.testing.assert_allclose(out["R_"], out["R"], atol=0.05)
    # xi and sigma_sf depend on the start of the fit; the others do not
    np.testing.assert_allclose(out["P_"][[0, 4, 5, 6]], out["P"][[0, 4, 5, 6]], rtol=0.02)
    assert len(out["figures"]) == 2 == len(plt.get_fignums())
    assert len(capsys.readouterr().out.splitlines()) == 2


def test_responseplay(capsys):
    out = responseplay()
    (line,) = plt.gca().lines
    np.testing.assert_allclose(line.get_xdata(), [0.5, 1, 2, 4, 8, 16, 32])
    np.testing.assert_allclose(line.get_ydata(), out["R"][:, 2])
    assert out["R"].max() == out["R"][3, 2] == 1  # at 0.1 cycles per degree and 4 Hz
    assert plt.gca().get_xlabel() == "Temporal frequency (Hz)"
    assert "SF =" in capsys.readouterr().out
