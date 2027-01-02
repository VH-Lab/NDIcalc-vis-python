"""vis.frequency: the functions, what is measured on a curve, and the fits."""

# ruff: noqa: N803, N806

from __future__ import annotations

import numpy as np
import pytest

from vis import frequency

F = np.logspace(-2, np.log10(60), 40)


def test_bandwidth():
    assert frequency.bandwidth(1, 8) == 3
    for low, high in ((np.nan, 8), (1, np.nan), (np.inf, 8), (1, -np.inf)):
        assert frequency.bandwidth(low, high) == np.inf


def test_functions():
    expected = 3 * np.exp(-4 / (2 * 1.5**2)) - 2 * np.exp(-4 / (2 * 0.5**2))
    assert frequency.dog(2, [3, 1.5, 2, 0.5]) == pytest.approx(expected)
    k, fc, fh, B, C = P = [10, 5, 12, 2, -1]
    expected = k * np.exp(-((F / fc) ** 2)) / (1 + (fh / F) ** B)
    np.testing.assert_allclose(frequency.movshon2005_func(F, P[:4]), expected)
    np.testing.assert_allclose(frequency.movshon2005_func(F, P), expected + C)


def test_dog_error():
    x, P = np.array([0.0, 1, 2, 4]), [1, 3, 1.5, 2, 0.5]
    y = 1 + frequency.dog(x, P[1:])
    assert frequency.dog_error(P, x, y) == 0
    assert frequency.dog_error(-np.array(P), x, y) == 0  # absolute values count
    wrong = y + [0, 1, 0, 2]
    assert frequency.dog_error(P, x, wrong) == pytest.approx(5)
    ste = np.array([1, 0.5, 1, 2])
    relative = ((wrong - y) / ((ste + 0.001) / (wrong + 0.001))) ** 2
    assert frequency.dog_error(P, x, wrong, ste) == pytest.approx(relative.sum())
    # the function is -1 at 0, which multiplies the error by 1+2
    assert frequency.dog_error([0, 1, 1, 2, 1], [1, 2], [0, 0]) == pytest.approx(
        3 * (np.exp(-1) + np.exp(-4))
    )


def test_compute_halfwidth():
    x, y = [1, 2, 3, 4, 5, 6], [1, 6, 10, 8, 4, 0]
    assert frequency.compute_halfwidth(x, y) == (1, 3, 5)
    low, peak, high = frequency.compute_halfwidth_interp(x, y)
    assert (low, peak, high) == (pytest.approx(1.8), 3, pytest.approx(4.75))
    # a second peak does not count, and a side that stays high gives NaN
    low, peak, high = frequency.compute_halfwidth(x, [6, 7, 10, 2, 9, 1])
    assert (peak, high) == (3, 4) and np.isnan(low)
    for function in (frequency.compute_halfwidth, frequency.compute_halfwidth_interp):
        low, peak, high = function(x, [np.nan] * 6)
        assert peak == 1 and np.isnan(low) and np.isnan(high)
    low, peak, high = frequency.compute_halfwidth_interp(x, [-2, -1, -3, -4, -5, -6])
    assert peak == 2 and np.isnan(low) and np.isnan(high)


def test_rsquared():
    y = np.array([1.0, 2, 3, 4])
    assert frequency.rsquared(y, y) == 1
    assert frequency.rsquared(y, y + 1) == pytest.approx(1 - 1 / 1.25)
    for other in ([], [1, 2]):
        assert np.isnan(frequency.rsquared(y, other))
    assert np.isnan(frequency.rsquared([2, 2], [2, 2]))


@pytest.mark.parametrize("P", [[2, 2, 1, 0.5], [10, 8, 9, 3], [1, 1, 0.5, 2]])
def test_dog_fit(P):
    y = frequency.dog(F, P)
    found, err = frequency.dog_fit(F, y)
    assert err < 1e-8
    np.testing.assert_allclose(frequency.dog(F, found), y, atol=1e-3)


def test_dog_fit_weights_and_starts():
    y = frequency.dog(F, [2, 2, 1, 0.5])
    wrong, s = y.copy(), np.zeros(F.size)
    wrong[10] += 1
    s[10] = 1e9
    found, err = frequency.dog_fit(F, wrong, s)
    np.testing.assert_allclose(found, [2, 2, 1, 0.5], atol=1e-3)
    assert err < 1e-6
    # the error is the weighted one
    found, err = frequency.dog_fit(F, wrong, np.ones(F.size))
    assert err == pytest.approx(np.sum((frequency.dog(F, found) - wrong) ** 2) / 2)
    state = np.random.get_state()[1].copy()
    a = frequency.dog_fit(F, wrong, start_positions=3, RandomSeed=1)
    b = frequency.dog_fit(F, wrong, start_positions=3, RandomSeed=1)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(state, np.random.get_state()[1])
    # no response at all
    assert frequency.dog_fit(F, -y)[0][[0, 2]].tolist() == [0, 0]


@pytest.mark.parametrize("C", [None, -1])
def test_movshon2005_fit(C):
    P = [10, 10, 6, 2] + ([] if C is None else [C])
    r = frequency.movshon2005_func(F, P)
    found, rfit, mse, r2 = frequency.movshon2005_fit(F, r, C is not None)
    np.testing.assert_allclose(found, P, rtol=1e-3)
    np.testing.assert_allclose(rfit, r, atol=1e-3)
    assert mse < 1e-8 and r2 == pytest.approx(1)


def test_movshon2005_cells():
    for cell, peak in zip(frequency.movshon2005_cells(), (1.3415, 3.4365), strict=True):
        assert np.all(np.diff(cell[:, 0]) > 0)
        assert cell[np.argmax(cell[:, 1]), 0] == peak
        P, _, mse, r2 = frequency.movshon2005_fit(cell[:, 0], cell[:, 1])
        assert P.shape == (4,)
        assert r2 > 0.98
        assert r2 == pytest.approx(
            frequency.rsquared(cell[:, 1], frequency.movshon2005_func(cell[:, 0], P))
        )


def test_analysis():
    mean = frequency.movshon2005_func(F, [10, 10, 6, 2, -1])
    resp = {"curve": np.array([F, mean, 0 * mean, 0 * mean])}
    sf = frequency.spatial_frequency_analysis(resp)
    tf = frequency.temporal_frequency_analysis(resp)
    assert sf["fit_dog"]["parameters"].shape == (4,)
    np.testing.assert_array_equal(tf["fit_dog"]["parameters"], [0, *sf["fit_dog"]["parameters"]])
    assert sf["fitless"]["low_pass_index"] == sf["fitless"]["high_pass_index"] == 0
    assert sf["fitless"]["bandwidth"] == np.log2(sf["fitless"]["H50"] / sf["fitless"]["L50"])
    for name in ("fit_dog", "fit_movshon", "fit_movshon_c", "fit_spline", "fit_gausslog"):
        fit = sf[name]
        assert fit["values"].shape == fit["fit"].shape == (100,)
        assert fit["values"][[0, -1]].tolist() == pytest.approx([0.01, 120])
    assert sf["fit_movshon_c"]["R2"] == pytest.approx(1)
    assert sf["fit_movshon_c"]["Pref"] == pytest.approx(F[np.argmax(mean)], rel=0.1)
    assert sf["fit_spline"]["R2"] == pytest.approx(1)


@pytest.mark.parametrize(
    "analysis", [frequency.spatial_frequency_analysis, frequency.temporal_frequency_analysis]
)
def test_gausslog_analysis(analysis):
    """A log-Gaussian with a known peak and a known width, in decades."""
    peak, width = 1.5, 0.3
    f = 0.1 * 2 ** np.arange(0, 7.5, 0.5)
    r = 10 * np.exp(-(np.log10(f / peak) ** 2) / (2 * width**2))
    spread = np.full(f.size, 0.1)
    fit = analysis({"curve": np.array([f, r, spread, spread])})["fit_gausslog"]
    np.testing.assert_allclose(fit["parameters"], [0, 10, peak, width], rtol=1e-3)
    half = 10 ** (width * np.sqrt(2 * np.log(2)))
    # the 100 frequencies at which the fit is examined are 10% apart
    assert fit["Pref"] == pytest.approx(peak, rel=0.1)
    assert fit["L50"] == pytest.approx(peak / half, rel=0.1)
    assert fit["H50"] == pytest.approx(peak * half, rel=0.1)
    assert fit["bandwidth"] == pytest.approx(np.log2(fit["H50"] / fit["L50"]))


def test_analysis_of_a_cell_with_no_positive_response():
    curve = np.array([F, -np.linspace(1, 2, F.size), np.ones(F.size), np.ones(F.size)])
    props = frequency.spatial_frequency_analysis({"curve": curve})
    assert np.isnan(props["fitless"]["low_pass_index"])  # 0/0
    assert props["fitless"]["bandwidth"] == np.inf
    assert np.all(props["fit_dog"]["fit"] == 0)
    assert np.all(props["fit_gausslog"]["fit"] == 0)
