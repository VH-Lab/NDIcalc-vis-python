"""vis.oridir, its index and plot packages, and vis.vector2nasaltemporal.

Ports MATLAB's tests/+vis/+oridir/+index/ test_compute_fwhh.m,
test_oridir_vectorindexes.m and the rest of test_angle_normalization.m.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from vis import oridir  # noqa: E402
from vis.oridir import index  # noqa: E402
from vis.vector2nasaltemporal import vector2nasaltemporal  # noqa: E402

DIRECTIONS = np.arange(16) * 22.5
FIT_ANGLES = np.arange(360.0)


def _around(d, period):
    """Difference D around a circle, from -period/2 to period/2."""
    return np.mod(d + period / 2, period) - period / 2


# ----------------------------------------------------------------- compute_fwhh


def test_fwhh_of_a_gaussian():
    x = np.linspace(1, 10, 100)
    fwhh, low, high = index.compute_fwhh(x, np.exp(-((x - 4) ** 2) / 4))
    half = np.sqrt(4 * np.log(2))
    assert (low, high) == (pytest.approx(4 - half, abs=0.05), pytest.approx(4 + half, abs=0.05))
    assert fwhh == pytest.approx(high - low, abs=1e-12)


def test_fwhh_ignores_the_null_direction():
    angles, sigma = np.arange(0, 360, 10), 20
    y = 20 * np.exp(-((angles - 90) ** 2) / (2 * sigma**2))
    y += 10 * np.exp(-((angles - 270) ** 2) / (2 * sigma**2))
    fwhh, low, high = index.compute_fwhh(angles, y)
    half = sigma * np.sqrt(2 * np.log(2))
    np.testing.assert_allclose([fwhh / 2, 90 - low, high - 90], half, atol=1)


def test_fwhh_stops_at_the_first_crossing():
    fwhh, low, high = index.compute_fwhh(range(11), [0, 2, 9, 1, 3, 10, 4, 1, 8, 2, 0])
    assert low == pytest.approx(4 + 2 / 7, abs=1e-12)
    assert high == pytest.approx(5 + 5 / 6, abs=1e-12)
    assert fwhh == pytest.approx(high - low, abs=1e-12)


def test_fwhh_goes_around_the_circle_with_a_period():
    angles = np.arange(0, 360, 30)

    def shape(preferred):
        return 10 * np.exp(-(_around(angles - preferred, 360) ** 2) / (2 * 25**2))

    expected = index.compute_fwhh(angles, shape(180), Period=360)[0]
    fwhh, low, high = index.compute_fwhh(angles, shape(0), Period=360)
    assert fwhh == pytest.approx(expected, abs=1e-9)
    assert 300 < low < 360 and 0 < high < 60
    fwhh, low, high = index.compute_fwhh(angles, shape(330), Period=360)
    assert fwhh == pytest.approx(expected, abs=1e-9)
    assert 270 < low < 330 < high
    # a repeat of the first angle (0 and 360) changes nothing
    again = index.compute_fwhh([*angles, 360], [*shape(330), 99], Period=360)
    assert again == pytest.approx((fwhh, low, high))
    # without a period there is nothing below 0
    fwhh, low, _ = index.compute_fwhh(angles, shape(0))
    assert fwhh == np.inf and np.isnan(low)


@pytest.mark.parametrize("y", [[6, 7, 8, 10, 9, 8], [0] * 6, [-1] * 6, [np.nan] * 6])
def test_fwhh_is_infinite_without_two_crossings(y):
    fwhh, low, high = index.compute_fwhh(range(6), y)
    assert fwhh == np.inf and np.isnan(low) and np.isnan(high)


# --------------------------------------------------------- oridir_vectorindexes


def _tuned_cell(angles, preferred, period):
    """A cell tuned to PREFERRED, 5 trials per angle with small fixed variation."""
    angles = np.asarray(angles, dtype=float)
    m = 1 + 10 * np.exp(-(_around(angles - preferred, period) ** 2) / (2 * 25**2))
    trials = m + 0.1 * np.sin(np.outer(np.arange(1, 6), np.arange(1, angles.size + 1)))
    std = trials.std(axis=0, ddof=1)
    curve = np.vstack([angles, trials.mean(axis=0), std, std / np.sqrt(5)])
    return {"curve": curve, "ind": list(trials.T)}


@pytest.mark.parametrize("preferred", [0, 10, 45, 90, 135, 170, 181, 225, 300])
def test_vector_preferences_of_directions(preferred):
    vi = index.oridir_vectorindexes(_tuned_cell(DIRECTIONS, preferred, 360))
    assert 0 <= vi["ot_pref"] < 180
    assert _around(vi["ot_pref"] - preferred, 180) == pytest.approx(0, abs=1)
    assert _around(vi["dir_pref"] - preferred, 360) == pytest.approx(0, abs=1)
    assert vi["dir_HotellingT2_p"] < 1e-3 and vi["dir_dotproduct_sig_p"] < 1e-3
    assert vi["fwhh"] == pytest.approx(66, abs=5)


def test_orientation_index_of_the_responses():
    # the responses are 11 at the preferred angle and 1 far from it
    vi = index.oridir_vectorindexes(_tuned_cell(DIRECTIONS, 45, 360))
    assert vi["ot_index"] == pytest.approx((11 + 1 - 2) / (11 + 1), abs=0.03)
    vi = index.oridir_vectorindexes(_tuned_cell(DIRECTIONS[:8], 45, 180))
    assert vi["ot_index"] == pytest.approx((11 + 11 - 2) / (11 + 11), abs=0.03)


@pytest.mark.parametrize("preferred", [0, 10, 45, 90, 135, 170])
def test_vector_preferences_of_orientations(preferred):
    vi = index.oridir_vectorindexes(_tuned_cell(DIRECTIONS[:8], preferred, 180))
    assert _around(vi["ot_pref"] - preferred, 180) == pytest.approx(0, abs=1)
    assert vi["ot_HotellingT2_p"] < 1e-3
    assert np.isnan(vi["dir_pref"]) and np.isnan(vi["dir_circularvariance"])
    assert "dir_index" not in vi


def test_signed_directions_give_the_same_vector_indexes():
    expected = index.oridir_vectorindexes(_tuned_cell(DIRECTIONS, 45, 360))
    r = _tuned_cell(DIRECTIONS, 45, 360)
    r["curve"][0] = np.where(DIRECTIONS > 180, DIRECTIONS - 360, DIRECTIONS)
    order = np.argsort(r["curve"][0])
    r = {"curve": r["curve"][:, order], "ind": [r["ind"][i] for i in order]}
    assert index.oridir_vectorindexes(r) == pytest.approx(expected, nan_ok=True)


def test_vector_indexes_with_missing_few_or_identical_trials():
    r = _tuned_cell(DIRECTIONS, 45, 360)
    short = {**r, "ind": [v[:4] for v in r["ind"]]}
    uneven = {**r, "ind": [v[:4] for v in r["ind"]]}
    uneven["ind"][0] = r["ind"][0]
    uneven["ind"][3] = np.insert(short["ind"][3], 1, np.nan)
    expected = index.oridir_vectorindexes(short)
    assert index.oridir_vectorindexes(uneven) == pytest.approx(expected, nan_ok=True)
    for ind in ([v[:1] for v in r["ind"]], [[v] * 3 for v in r["curve"][1]]):
        vi = index.oridir_vectorindexes({**r, "ind": ind})
        assert vi["dir_pref"] == pytest.approx(45, abs=1)
        assert np.isnan(vi["ot_HotellingT2_p"]) and np.isnan(vi["dir_HotellingT2_p"])
    vi = index.oridir_vectorindexes({**r, "ind": [[], *r["ind"][1:]]})
    assert np.isnan(vi["ot_pref"]) and np.isnan(vi["dir_pref"])
    assert vi["ot_circularvariance"] == expected["ot_circularvariance"]


# ------------------------------------------------- the functions that vlt also has


def test_vector_measures_against_their_formulas():
    # responses 10, 0, 4, 0 to 0, 90, 180, 270
    angles, rates = [0, 90, 180, 270], [10, 0, 4, 0]
    assert index.compute_circularvariance(angles, rates) == pytest.approx(0)
    assert index.compute_dircircularvariance(angles, rates) == pytest.approx(0.57)  # 1-6/14
    assert index.compute_directionindex(angles, rates) == pytest.approx(0.6)
    assert index.compute_orientationindex(angles, rates) == pytest.approx(1)
    assert index.compute_orientationvector(angles, rates) == pytest.approx(7)
    assert index.compute_orientationvector([0, 90], [10, 4]) == pytest.approx(6)
    assert index.compute_dirvecdotorivec(angles, rates) == pytest.approx(np.sqrt(6 / 14))
    di, preferred, dv = index.compute_dirvecconstrainedori(angles, rates)
    assert (di, preferred, dv) == (pytest.approx(0.6), pytest.approx(0), pytest.approx(0.6))


def test_dot_product_test():
    from scipy.stats import ttest_1samp

    # the preferred orientation is 0, so the dot products are r(0) - r(180)
    rates = np.array([[10, 0, 4, 0], [12, 1, 3, 1], [9, 0, 5, 0.0]])
    p = index.compute_directionsignificancedotproduct([0, 90, 180, 270], rates)
    assert p == pytest.approx(ttest_1samp([6, 9, 4], 0).pvalue)


def test_widths():
    x = np.arange(501.0)
    y = np.maximum(0, 100 - np.abs(x - 200))
    assert index.compute_halfwidth(x, y) == (150, 200, 250)
    # a triangle falls to 1/sqrt(2) of its peak at 0.2929 of its half base of 90
    rates = np.maximum(0, 90 - np.abs(FIT_ANGLES - 180))
    assert index.compute_tuningwidth(FIT_ANGLES, rates) == pytest.approx(90 * 0.2929, abs=1)
    assert index.compute_tuningwidth(DIRECTIONS, np.ones(16)) == 90


def test_indexes_of_a_fit():
    # MATLAB reads the index of the peak (from 1) as an angle: 1 degree past it
    r = np.zeros(360)
    r[[100, 101, 281, 191, 11]] = [10, 9, 4, 1, 2]
    fit = np.vstack([FIT_ANGLES, r])
    assert index.fit2pref(fit) == index.fit2pref(r) == 10
    assert index.fit2null(fit) == 4
    assert index.fit2orth(fit) == 1.5
    assert index.fit2fitdi(fit) == pytest.approx(5 / 9)
    assert index.fit2fitdidiffsum(fit) == pytest.approx(5 / 13)
    assert index.fit2fitoi(fit) == pytest.approx(10 / 13)
    assert index.fit2fitoidiffsum(fit) == pytest.approx(10 / 16)
    parameters = [1, 10, 90, 20, 5]  # Rsp Rp Op sigma Rn
    for f in (index.fit2fitdibr, index.fit2fitdibr_orig):
        assert f(parameters, 0) == pytest.approx(5 / 11, abs=1e-6)
        assert f(parameters, 7) == pytest.approx(1, abs=1e-6)
    assert index.fit2fitdr_angle(parameters, 1, 90) == pytest.approx(10 / 15, abs=1e-6)
    assert index.fit2fitdr_angle(parameters, 8, 270) == 0


def test_classic_fitindexes_agree_with_the_new_ones():
    m = oridir.doublegaussianfunc(DIRECTIONS, [1, 10, 4, 45, 25])
    r = {"curve": np.vstack([DIRECTIONS, m, 0 * m, 0 * m])}
    classic, new = index.oridir_fitindexes_classic(r), index.oridir_fitindexes(r)
    assert set(classic) == set(new)
    for name, value in new.items():
        np.testing.assert_allclose(classic[name], value, rtol=0.01, atol=0.05, err_msg=name)


def test_parameters_of_a_given_selectivity():
    for wanted in np.arange(0, 1.01, 0.25):
        for function, angle in ((oridir.osi2oriparams, 90), (oridir.osi2oriparams2, 90)):
            rsp, rp, op, sigma, rn = function(wanted, sigma=25)
            r = oridir.doublegaussianfunc([0, angle], [rsp, rp, rn, op, sigma])
            assert (r[0] - r[1]) / r[0] == pytest.approx(wanted, abs=1e-12)
        rsp, rp, op, sigma, rn = oridir.dsi2dirparams(wanted)
        r = oridir.doublegaussianfunc([0, 180], [rsp, rp, rn, op, sigma])
        assert (r[0] - r[1]) / r[0] == pytest.approx(wanted, abs=1e-3)


def test_curves_in_orientation_space_and_rotated():
    angles, responses = oridir.dirspace2orispace([0, 90, 180, 270, 360], [1, 2, 3, 4, 5])
    np.testing.assert_array_equal(angles, [0, 90])
    np.testing.assert_array_equal(responses, [[1, 3, 5], [2, 4, np.nan]])
    angles = [0, 90, 180, 270]
    np.testing.assert_array_equal(oridir.rotatedircurve(angles, [1, 2, 9, 3], 90), [2, 9, 3, 1])
    np.testing.assert_array_equal(
        oridir.rotatedircurve(angles, [1, 2, 9, 3], 0, [0, 1, 0, 0]), [2, 9, 3, 1]
    )
    # 170 and 190 are 10 degrees to either side of 0
    mean, dispersion = oridir.rotated_oripref_stats([170, 190], 180)
    assert mean == pytest.approx(0, abs=1e-9)
    assert dispersion == pytest.approx(np.degrees(np.sqrt(2 * (1 - np.cos(np.radians(20))))))


def test_polar_plots():
    angles = [0, 90, 180, 270]
    line, out = oridir.plot.polarplot_dir(angles, [1, 10, 1, 4], showmeanvector=1)
    assert out["vectorpref"] == pytest.approx(90) and out["vectormag"] == pytest.approx(6)
    assert out["dircircularvariance"] == pytest.approx(0.63)  # 1 - 6/16, rounded
    np.testing.assert_allclose(line.get_xdata(), np.radians([0, 90, 180, 270, 0]))
    assert out["h_meanvector"] is not None and out["h_circularvariance"] is None
    plt.figure()
    line, out = oridir.plot.polarplot_ori([0, 45, 90, 135], [1, 10, 1, 4], showcircularvariance=1)
    assert out["vectorpref"] == pytest.approx(45)
    np.testing.assert_allclose(line.get_xdata(), np.radians([0, 90, 180, 270, 0]))
    plt.close("all")


# ------------------------------------------------------- vector2nasaltemporal


def test_vector2nasaltemporal():
    assert vector2nasaltemporal(90, "right") == pytest.approx(270)
    for eye in ("left", "LEFT", 0, False):
        np.testing.assert_allclose(vector2nasaltemporal([0, 90, -45, 400], eye), [0, 90, 315, 40])
    for eye in ("right", "Right", 1, True):
        np.testing.assert_allclose(
            np.cos(np.radians(vector2nasaltemporal([0, 90, 45, 180], eye) - [0, 270, 315, 180])), 1
        )
    assert 0 <= vector2nasaltemporal(-1e-14, "left") < 360
    for eye in ("both", 2):
        with pytest.raises(ValueError, match="viewing_eye"):
            vector2nasaltemporal(90, eye)
