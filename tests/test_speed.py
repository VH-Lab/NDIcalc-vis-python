"""vis.speed and vis.speed.bootstrap: the cases of the MATLAB tests."""

# ruff: noqa: N803, N806

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from scipy.stats import norm  # noqa: E402

import vis.speed as speed  # noqa: E402

SF, TF = (m.ravel() for m in np.meshgrid([0.05, 0.1, 0.2, 0.4, 0.8], [1, 2, 4, 8, 16]))


@pytest.mark.parametrize("xi", [0, 0.4, 1])
def test_fit_recovers_parameters(xi):
    P = [10, 0.2, xi, 0.4, 0.35, 0.2, 4]
    found, sse, r2 = speed.fit(SF, TF, speed.tuningfunc(SF, TF, P))
    np.testing.assert_allclose(found, P, atol=1e-4)
    assert sse < 1e-8
    assert r2 == pytest.approx(1)


def test_constrained_fits_hold_xi():
    r = speed.tuningfunc(SF, TF, [10, 0, 0.5, 0.4, 0.35, 0.2, 4])
    f, f_no, f_full, stats = speed.fit_priebe_triplet(SF, TF, r)
    assert (f_no[2], f_full[2]) == (0, 1)
    assert f[2] == pytest.approx(0.5, abs=1e-4)
    assert stats["sse"] < stats["sse_no_speed"]
    assert stats["nested_F_no_speed_p_value"] < 0.05
    assert stats["partial_r2_fullspeed"] == pytest.approx(1)


def test_fit_seed_weights_and_errors():
    r = speed.tuningfunc(SF, TF, [10, 0, 0.5, 0.4, 0.35, 0.2, 4])
    state = np.random.get_state()[1].copy()
    a = speed.fit(SF, TF, r, RandomSeed=3, numberStartPoints=2)
    b = speed.fit(SF, TF, r, RandomSeed=3, numberStartPoints=2)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(state, np.random.get_state()[1])
    # a wrong response with no weight changes nothing
    wrong, w = r.copy(), np.ones(r.size)
    wrong[3] += 5
    w[3] = 0
    P, sse, _ = speed.fit(SF, TF, wrong, Weights=w)
    assert P[2] == pytest.approx(0.5, abs=1e-3)
    assert sse < 1e-6
    with pytest.raises(ValueError, match="one element per response"):
        speed.fit(SF, TF, r, Weights=[1, 2])
    with pytest.raises(ValueError, match="finite"):
        speed.fit(SF, TF, np.where(np.arange(r.size) == 0, np.nan, r))


def test_nested_f():
    assert speed.speed_nested_f(100, 10, 100) < 0.05
    assert speed.speed_nested_f(100, 10, 10.1) > 0.05
    with pytest.warns(UserWarning, match="higher error"):
        speed.speed_nested_f(100, 10, 9)


@pytest.mark.parametrize("P", [[10, 0, 0, 0.5, 0.5, 0.1, 4], [5, 0.15, 1, 0.5, 0.5, 0.1, 4]])
def test_half_peak_contour(P):
    X, Y, peak_sf, peak_tf = speed.halfpeakcontour(P)
    assert X.shape == Y.shape == (360,)
    assert (peak_sf, peak_tf) == (0.1, 4)
    half = speed.tuningfunc(0.1, 4, P) / 2
    np.testing.assert_allclose(speed.tuningfunc(X, Y, P), half, atol=1e-2)
    if P[1] == P[2] == 0:  # a circle in log space
        radius = np.hypot(np.log10(X / 0.1), np.log10(Y / 4))
        np.testing.assert_allclose(radius, 0.5 * np.sqrt(2 * np.log(2)), atol=1e-3)


def test_half_peak_contour_errors():
    with pytest.raises(ValueError, match="7-element"):
        speed.halfpeakcontour([10, 0, 0, 0.5, 0.5, 0.1])
    with pytest.raises(ValueError, match="positive"):
        speed.halfpeakcontour([10, 0, 0, 0.5, 0.5, 0, 4])


def test_plottuning():
    P = [10, 0, 0.5, 0.4, 0.35, 0.2, 4]
    sf, tf = np.meshgrid([0.1, 0.2, 0.4], [1.0, 2, 4, 8])
    fig = plt.figure()
    speed.plottuning(sf, tf, speed.tuningfunc(sf, tf, P), marker="none", linestyle="-", fig=fig)
    h = speed.plottuning(sf, tf, speed.tuningfunc(sf, tf, P), half_contour_params=P, fig=fig)
    assert len(fig.axes) == 2  # the second call draws on the axes of the first
    assert len(h["axes"][0].lines) == 6
    np.testing.assert_allclose(h["lines"][0].get_xdata(), tf[:, 0] / 0.1)
    assert h["surf"].get_array().size == sf.size
    assert h["peak"].get_xdata()[0] == 0.2
    fig.canvas.draw()
    plt.close(fig)


# --- bootstrap --------------------------------------------------------------


def test_resample():
    stream = np.random.RandomState(0)
    constant = np.array([[3.0] * 5, [7.0] * 5])
    np.testing.assert_allclose(speed.bootstrap.resample(constant, stream), [3, 7])
    nan = np.nan
    m = speed.bootstrap.resample([[1, 2, 3, nan], [5, nan, nan, nan], [nan] * 4], stream)
    assert 2 - np.sqrt(1.5) - 1e-12 <= m[0] <= 2 + np.sqrt(1.5) + 1e-12
    assert m[1] == 5
    assert np.isnan(m[2])


def test_resampled_variance():
    x = np.array([0.0, 1, 4, 9, 16])
    rows = np.tile(x, (40000, 1))
    scaled = speed.bootstrap.resample(rows, np.random.default_rng(1))
    raw = speed.bootstrap.resample(rows, np.random.default_rng(1), scaleResiduals=False)
    assert np.mean(scaled) == pytest.approx(6, abs=0.1)
    assert np.var(scaled) == pytest.approx(8.5, rel=0.05)
    assert np.var(raw) == pytest.approx(8.5 * 4 / 5, rel=0.05)


def test_bootstrap_fit():
    P = [20, 0, 0.5, 0.25, 0.4, 0.2, 4]
    mu = speed.tuningfunc(SF, TF, P)
    B, info = speed.bootstrap.fit(
        SF, TF, np.tile(mu[:, None], 5), 3, PointEstimate=P, numberStartPoints=1
    )
    assert B.shape == (3, 9)
    np.testing.assert_allclose(B[:, :7], np.tile(P, (3, 1)), atol=1e-3)
    assert np.all(B[:, 7] < 1e-6)

    trials = mu[:, None] + np.random.default_rng(0).normal(size=(mu.size, 5))
    options = {"numberStartPoints": 1, "RandomSeed": 11}
    B, info = speed.bootstrap.fit(SF, TF, trials, 20, **options)
    again = speed.bootstrap.fit(SF, TF, trials, 20, PointEstimate=P, useParallel=True, **options)
    np.testing.assert_array_equal(info["resampledMeans"], again[1]["resampledMeans"])
    np.testing.assert_allclose(B[:, 2], again[0][:, 2], atol=1e-3)
    assert abs(np.median(B[:, 2]) - 0.5) < 0.25
    assert np.std(B[:, 2]) > 0
    with pytest.raises(ValueError, match="one entry per condition"):
        speed.bootstrap.fit(SF, TF[:-1], trials, 2)


QUANTILES = norm.ppf((np.arange(1999) + 0.5) / 1999)


def test_xi_test():
    x, edge = 0.5 + 0.1 * QUANTILES, 0.5 + 0.1 * 1.959964
    out = speed.bootstrap.xi_test(x, 0.5, [0.5, 0, edge])
    assert out["p"][1] == pytest.approx(2 / 2000)
    np.testing.assert_allclose(out["p"], [1, 0.001, 0.05], atol=5e-3)
    np.testing.assert_allclose(out["ci"], [0.304, 0.696], atol=3e-3)
    basic = speed.bootstrap.xi_test(x, 0.7, 0.9, method="basic")
    assert np.mean(basic["ci"]) == pytest.approx(0.9, abs=3e-3)
    assert basic["p"] == pytest.approx(1, abs=1e-3)
    bc = speed.bootstrap.xi_test(x, 0.5, [0.3, edge], method="bc")
    np.testing.assert_allclose(bc["ci"], out["ci"], atol=3e-3)
    np.testing.assert_allclose(bc["p"], [0.0455, 0.05], atol=5e-3)
    shifted = speed.bootstrap.xi_test(x, 0.55, 0.5, method="bc")
    assert shifted["ci"][0] > out["ci"][0]
    ninety = speed.bootstrap.xi_test(x, 0.5, 0, confidenceLevel=90)
    np.testing.assert_allclose(ninety["ci"], [0.3355, 0.6645], atol=3e-3)
    empty = speed.bootstrap.xi_test([np.nan] * 5, 0.5, 0)
    assert np.isnan(empty["p"]) and np.all(np.isnan(empty["ci"]))


SIGMA_2_OCTAVES = 2 * np.log10(2) / (2 * np.sqrt(2 * np.log(2)))


def _indexes(xi, sd, sigma=SIGMA_2_OCTAVES, change=None, **options):
    B = np.tile([10, 0, 0, sigma, 0.4, 0.2, 4, 1, 0.9], (1999, 1))
    B[:, 2] = xi + sd * QUANTILES
    if change:
        change(B)
    return speed.bootstrap.indexes(B, [10, 0, xi, sigma, 0.4, 0.2, 4], **options)


@pytest.mark.parametrize(
    ("xi", "sd", "sigma", "inseparable", "speed_tuned"),
    [
        (0.02, 0.1, SIGMA_2_OCTAVES, (0, 0, 0), (0, 0, 0)),  # separable
        (1, 0.1, SIGMA_2_OCTAVES, (1, 1, 1), (1, 1, 1)),  # well-constrained speed tuning
        (1.4, 0.6, SIGMA_2_OCTAVES, (1, 1, 0), (1, 0, 0)),  # poorly constrained
        (0.5, 0.08, SIGMA_2_OCTAVES, (1, 1, 0), (0, 0, 0)),  # intermediate
        (0.15, 0.03, SIGMA_2_OCTAVES, (1, 0, 0), (0, 0, 0)),  # small coupling
        (0.3, 0.05, SIGMA_2_OCTAVES / 2, (1, 1, 0), (0, 0, 1)),  # narrow passband
    ],
)
def test_indexes_classify(xi, sd, sigma, inseparable, speed_tuned):
    out = _indexes(xi, sd, sigma)
    i, s = out["inseparable"], out["speedTuned"]
    assert (i["differentFrom0"], i["minimumEffect"]) == inseparable[:2]
    if (xi, sd) != (1.4, 0.6):  # MATLAB's tests do not state this one
        assert i["passband"] == inseparable[2]
    assert (s["priebe"], s["equivalence"], s["passband"]) == speed_tuned


def test_indexes_values():
    out = _indexes(0.5, 0.08)
    assert out["passbandOctaves"]["estimate"] == pytest.approx(2)
    assert out["tfShiftOctaves"]["estimate"] == pytest.approx(1)
    assert out["speedChangeOctaves"]["estimate"] == pytest.approx(-1)
    assert out["preferredSpeed"]["estimate"] == pytest.approx(20)
    out = _indexes(
        0.15,
        0.03,
        deltaInseparable=[0.05, 0.2],
        deltaSpeedTuned=[0.25, 0.5, 1],
        tfShiftOctaves=[0.1, 1],
        speedConstancyOctaves=[0.5, 2],
    )
    assert out["inseparable"]["minimumEffect"].tolist() == [True, False]
    assert out["inseparable"]["passband"].tolist() == [True, False]
    assert out["speedTuned"]["equivalence"].tolist() == [False, False, True]
    assert out["speedTuned"]["passband"].tolist() == [False, True]
    assert out["speedTuned"]["probNearOne"].shape == (3,)


def test_indexes_quality():
    def change(B):
        B[:100, 2] = 4
        B[:200, 5] = 0.04
        B[-10:] = np.nan

    out = _indexes(0.5, 0.1, change=change, sfRange=[0.04, 1.25])
    assert out["quality"]["numBootstrap"] == 1989
    assert out["xi"]["fracAtBound"] == pytest.approx(100 / 1989)
    assert out["quality"]["fracSF0AtLowEdge"] == pytest.approx(200 / 1989)
    assert out["quality"]["fracSF0AtHighEdge"] == 0
    assert np.isnan(_indexes(0.5, 0.1)["quality"]["fracSF0AtLowEdge"])
