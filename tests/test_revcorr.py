"""vis.revcorr: reverse correlation with Hartley stimuli.

The tests of the time convention are those of MATLAB's
tests/+vis/+revcorr/test_generate_STA.m.
"""

# ruff: noqa: N803, N806

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from vlt.neuro.reverse_correlation.hartley.hartley_image import hartley_image  # noqa: E402

from vis import revcorr  # noqa: E402

M = 4
T = np.arange(-2, 6) * 0.05  # asymmetric, so that a reversed order is noticed


@pytest.fixture
def stimulus():
    """Frames of which any 32 in a row are all different."""
    i = np.arange(41)
    return 1 - 2 * (i // 16 % 2), i % 4, i // 4 % 4, i * 0.05


def sta(stimulus, spikes, T=T, M=M):
    return revcorr.generate_STA(*stimulus, spikes, T[-1] - T[0], T, T.size, M)


def test_lag_convention(stimulus):
    s, kx, ky, times = stimulus
    out = sta(stimulus, [0.62])[:, :, ::-1]
    assert out.shape == (M, M, T.size)
    for k, lag in enumerate(T):
        i = np.flatnonzero(times <= 0.62 - lag)[-1]
        np.testing.assert_allclose(out[:, :, k], hartley_image(s[i], kx[i], ky[i], M), atol=1e-12)


def test_only_past_stimuli_at_positive_lags():
    times = np.arange(41) * 0.05
    past = times <= 1.02
    frames = np.where(past, 1, -1), np.where(past, 1, 0), np.where(past, 0, 2), times
    out = sta(frames, [1.02], T=np.arange(5) * 0.05)
    expected = np.repeat(hartley_image(1, 1, 0, M)[:, :, None], 5, axis=2)
    np.testing.assert_allclose(out, expected, atol=1e-12)


def test_mean_over_spikes_and_blocks(stimulus):
    spikes = [0.62, 1.13, 1.9]
    each = np.stack([sta(stimulus, [t]) for t in spikes], axis=3)
    np.testing.assert_allclose(sta(stimulus, spikes), revcorr.recover_sta(each), atol=1e-12)


def test_sta_equals_mean_of_the_pictures(stimulus):
    """The fast sum is that of MATLAB's loop, before, in and after the stimulus."""
    spikes = np.array([-1, -0.12, 0.0, 0.3, 0.85, 1.99, 2.03, 2.3, 5])
    pictures = []
    for spike in spikes:
        t0, t1 = spike - T[-1], spike - T[0]
        frames = revcorr.get_frames(*stimulus, t0, t1)
        pictures.append(revcorr.hartley_stimulus_resampled_time(M, *frames, t0, t1, T.size)[0])
    np.testing.assert_allclose(sta(stimulus, spikes), np.mean(pictures, axis=0), atol=1e-12)


def test_get_frames():
    frames = [1, -1, 1], [1, 2, 3], [4, 5, 6], [1.0, 2.0, 3.0]

    def get(t0, t1):
        p, times = revcorr.get_frames(*frames, t0, t1)
        assert p["s"].size == p["kx_v"].size == p["ky_v"].size == times.size
        return p["kx_v"].tolist(), times.tolist()

    assert get(1.5, 2.5) == ([1, 2, 3], [1.5, 2, 3])
    assert get(1, 2) == ([1, 2], [1, 2])  # frames that start at the limits
    assert get(-1, 0) == ([0, 0], [-1, 0])  # before the stimulus
    assert get(0, 1.5) == ([0, 1, 2], [0, 1, 2])
    assert get(2.5, 4) == ([2, 3, 0], [2.5, 3, 4])
    assert get(4, 5) == ([0, 0], [4, 5])  # after it
    assert get(1.2, 1.4) == ([1], [1.2])  # between two frames
    with pytest.raises(ValueError, match="3 frame times but 2"):
        revcorr.get_frames([1, 1], [1, 1], [1, 1], [1, 2, 3], 0, 1)


def test_response_and_reconstruction_of_a_model_cell():
    rng = np.random.default_rng(0)
    n, size = 4000, 16
    kx, ky = rng.integers(-4, 5, (2, n))
    frames = rng.choice([-1, 1], n), kx, ky, np.arange(n) * 0.05
    rf, lags = revcorr.setRF(size, 8, 0.05)
    assert np.flatnonzero(rf.any(axis=(0, 1))).tolist() == [1] and lags[1] == 0.05
    done = []
    response, spikes = revcorr.calculateHartleyResponse(
        *frames, rf, rfDeltaT=0.05, responseDeltaT=0.05, Verbose=False, progressFcn=done.append
    )
    assert done[-1] == 1
    # one response, from its definition
    t1 = 300 * 0.05
    p = revcorr.get_frames(*frames, t1 - 0.4, t1)
    b, _ = revcorr.hartley_stimulus_resampled_time(size, *p, t1 - 0.4, t1, 8)
    assert response[300] == pytest.approx(np.mean(b * rf[:, :, ::-1]))

    lags = np.arange(-2, 5) * 0.05
    out, p_val, rescale, cmap = revcorr.sta_pipeline(
        *frames, spikes, lags, np.arange(size), np.arange(size)
    )
    out, p_val, rescale = out[:, :, ::-1], p_val[:, :, ::-1], rescale[:, :, ::-1]
    strongest = np.abs(out).max(axis=(0, 1)).argmax()
    assert lags[strongest] in (pytest.approx(0.05), pytest.approx(0.1))
    grating = rf[:, :, 1]
    assert np.corrcoef(out[:, :, strongest].ravel(), grating.ravel())[0, 1] > 0.95
    assert p_val.min() < 1e-6 and p_val.max() > 1 - 1e-6
    assert rescale[:, :, strongest].max() == 256 and cmap.shape == (256, 3)


def test_significance():
    # with 50 spikes the standard deviation of the average is 0.1
    assert revcorr.get_cdf_val(0.1, 50) == pytest.approx(0.841344746)
    assert revcorr.get_sigma(50) == pytest.approx(5)
    p_val, cdf, rescale = revcorr.calc_significance([0.0, 0.1, 0.8, -0.8], 50)
    np.testing.assert_allclose(p_val[:2], [0, -np.log10(2 * (1 - 0.841344746))], atol=1e-8)
    assert p_val[2] == pytest.approx(-p_val[3], rel=0.01)
    np.testing.assert_array_equal(rescale, [0, 0, 256, 0])

    image = revcorr.rescale_p_image([0.5, 1e-4, 1e-20, 1 - 1e-12, 1.0])
    np.testing.assert_array_equal(image, [128, 128, 0, 256, 256])
    np.testing.assert_allclose(
        revcorr.rescale_p_image([0.001], low_cut_off=-1, high_cut_off=-3), [64 * 0.30103 / 2]
    )
    cmap = revcorr.get_cmap()
    np.testing.assert_array_equal(cmap[[0, 63, 128, 192, 255]].sum(axis=1), [1, 0, 0, 0, 1])
    assert cmap[0, 2] == cmap[255, 0] == 1
    assert revcorr.get_t0(3, 1) == (2, 3)


def test_rotation_and_profile():
    size, lags = 40, np.array([-0.1, 0.0, 0.1, 0.2])
    y, x = np.mgrid[:size, :size]
    grating = np.cos(2 * np.pi * (2 * x + 2 * y) / size)
    stack = grating[:, :, None] * [0, 1, 1, 0]
    theta, rotated, marks = revcorr.rotate_sta(lags, stack, np.ones_like(stack))
    assert theta % np.pi == pytest.approx(np.pi / 4)
    # the grating now varies along one dimension only
    middle = rotated[12:28, 12:28, 1]
    assert min(np.ptp(middle, axis=0).max(), np.ptp(middle, axis=1).max()) < 0.2
    assert marks[0, 0, 0] == 0 and marks[20, 20, 0] == pytest.approx(1)

    spot = np.zeros((20, 10, 4))
    spot[1, :, 1:3] = 9
    profile, marks = revcorr.peak_time_profile(lags, spot, 2 * spot)
    assert profile.shape == (10, 4)
    # the first strongest row is 0, and rows 0 to 4 are averaged
    np.testing.assert_allclose(profile[0], [0, 9 / 5, 9 / 5, 0])
    np.testing.assert_allclose(marks, 2 * profile)


def test_stim_plot():
    h = revcorr.stim_plot(np.random.default_rng(0).random((5, 6, 9)), timelags=[0, 0.1])
    assert len(h["axes"]) == 9 and h["axes"][1].get_xlabel() == "0.100"
    h = revcorr.stim_plot(np.full((2, 2, 1), 256), revcorr.get_cmap())
    image = h["axes"][0].images[0]
    np.testing.assert_allclose(
        image.to_rgba(np.array([[1, 256]]))[0, :, :3], [[0, 0, 1], [1, 0, 0]]
    )
    h["figure"].canvas.draw()
    plt.close("all")


def test_demonstration(tmp_path):
    rng = np.random.default_rng(1)
    n = 400
    kx, ky = rng.integers(-4, 5, (2, n)).tolist()
    contents = {
        "hartley_numbers": {"S": rng.choice([-1, 1], n).tolist(), "KXV": kx, "KYV": ky},
        "frameTimes": (np.arange(n) * 0.1).tolist(),
        "spiketimes": [1.0],
        "reconstruction_properties": {"T_coords": [0, 0.1], "Y_coords": [1, 2]},
    }
    path = tmp_path / "stim.json"
    path.write_text(json.dumps(contents))
    out = revcorr.test(path, M=16, reconstructionT0=-0.1, reconstructionT1=0.2, Verbose=False)
    assert out.shape == (16, 16, 30) and np.abs(out).max() > 0.5
    plt.close("all")


@pytest.mark.skipif(
    not os.environ.get("NDICALC_VIS_MATLAB_PATH"), reason="NDICALC_VIS_MATLAB_PATH is not set"
)
def test_against_matlab():
    """The average that MATLAB calculated in the self-test of the hartley calculator."""
    base = Path(os.environ["NDICALC_VIS_MATLAB_PATH"]) / "+ndi/+calc/+vis/mock/hartley"
    d = json.loads((base / "mock.1.json").read_text())["hartley_reverse_correlation"]
    h, r = d["hartley_numbers"], d["reconstruction_properties"]
    expected = np.fromfile(base / "mock.1_hartley_results.ngrid", "<f8")
    expected = expected.reshape((200, 200, 36, 2), order="F")
    out, p_val, *_ = revcorr.sta_pipeline(
        h["S"],
        h["KXV"],
        h["KYV"],
        d["frameTimes"],
        d["spiketimes"],
        r["T_coords"],
        r["X_coords"],
        r["Y_coords"],
    )
    np.testing.assert_allclose(out[:, :, ::-1], expected[..., 0], atol=1e-10)
    np.testing.assert_allclose(p_val[:, :, ::-1], expected[..., 1], atol=1e-10)
