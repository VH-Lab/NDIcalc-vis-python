"""vis.oridir.index and vis.oridir.fit.

The first half ports MATLAB's tests/+vis/+oridir/+index/test_angle_normalization.m
(except its test of oridir_vectorindexes, which is not ported here). MATLAB has
no test of doublegaussian; the second half checks it on curves whose parameters
are known.
"""

from __future__ import annotations

import numpy as np
import pytest
from vlt.neuro.vision.oridir.doublegaussianfunc import doublegaussianfunc

from vis.oridir.fit import doublegaussian
from vis.oridir.index import angular_span, normalize_respstruct, oridir_fitindexes

DIRECTIONS = np.arange(16) * 22.5
SIGNED = np.arange(16) * 22.5 - 157.5


@pytest.mark.parametrize(
    ("angles", "span"),
    [
        ([0, 45, 90, 135], 135),
        ([270, 315, 0, 45], 135),  # -90:45:45, wrapped
        (SIGNED, 337.5),
        (DIRECTIONS, 337.5),
        ([0, 45, 90, 135, 180], 180),
        ([], 0),
    ],
)
def test_angular_span(angles, span):
    assert angular_span(angles) == span


def test_normalize_reorders_curve_and_trials():
    curve = np.array([[180, -90, 0], [1, 2, 3], [0.1, 0.2, 0.3], [0.01, 0.02, 0.03]])
    r = {"curve": curve.copy(), "ind": [[1, 1], [2, 2], [3, 3]]}
    n, hasdirection = normalize_respstruct(r)
    np.testing.assert_array_equal(n["curve"][0], [0, 180, 270])
    np.testing.assert_array_equal(n["curve"][1:], curve[1:, [2, 0, 1]])
    assert n["ind"] == [[3, 3], [1, 1], [2, 2]]
    assert hasdirection
    # the caller's own struct is left alone, as in MATLAB
    np.testing.assert_array_equal(r["curve"], curve)
    assert r["ind"] == [[1, 1], [2, 2], [3, 3]]


def test_orientation_only_has_no_direction():
    n, hasdirection = normalize_respstruct({"curve": [[-90, -45, 0, 45], [1, 2, 3, 4]]})
    assert not hasdirection
    np.testing.assert_array_equal(n["curve"][0], [0, 45, 270, 315])
    assert "ind" not in n


def test_duplicate_angles_are_an_error():
    with pytest.raises(ValueError, match="same after wrapping"):
        normalize_respstruct({"curve": [[0, 90, 360], [1, 2, 3]]})


def _curve(angles, parameters):
    m = doublegaussianfunc(np.asarray(angles, dtype=float), parameters)
    return {"curve": np.vstack([angles, m, 0 * m, 0 * m])}


def test_signed_directions_give_the_same_fit():
    p = [1, 10, 4, 45, 25]
    fi0 = oridir_fitindexes(_curve(DIRECTIONS, p))
    fi1 = oridir_fitindexes(_curve(SIGNED, p))
    assert fi1["dirpref"] == pytest.approx(fi0["dirpref"], abs=1)
    assert fi1["tuning_width"] == pytest.approx(fi0["tuning_width"], abs=1)
    assert fi1["ot_index"] == pytest.approx(fi0["ot_index"], abs=0.02)
    assert fi1["dir_index"] == pytest.approx(fi0["dir_index"], abs=0.02)


@pytest.mark.parametrize("preferred", [0.5, 45, 100, 200, 350])
def test_doublegaussian_recovers_known_parameters(preferred):
    p = [1, 10, 4, preferred, 25]
    fitted, fitcurve, msse, r2 = doublegaussian(DIRECTIONS, doublegaussianfunc(DIRECTIONS, p))
    np.testing.assert_allclose(fitted, p, atol=0.01)
    np.testing.assert_array_equal(fitcurve[0], np.arange(360))
    np.testing.assert_allclose(fitcurve[1], doublegaussianfunc(np.arange(360.0), p), atol=0.01)
    assert msse == pytest.approx(0, abs=1e-6)
    assert r2 == pytest.approx(1, abs=1e-6)


def test_doublegaussian_is_no_worse_than_the_truth_on_noisy_data():
    p = [2, 12, 5, 130, 30]
    y = doublegaussianfunc(DIRECTIONS, p) + np.random.default_rng(0).normal(0, 0.5, 16)
    fitted, _, msse, _ = doublegaussian(DIRECTIONS, y)
    assert msse <= np.mean((doublegaussianfunc(DIRECTIONS, p) - y) ** 2)
    assert fitted[3] == pytest.approx(130, abs=5)
    assert fitted[2] <= fitted[1]


def test_doublegaussian_says_so_when_it_cannot_fit():
    with pytest.raises(ValueError, match="could not be fit"):
        doublegaussian(DIRECTIONS, np.full(16, 3.0))


def test_fitindexes_values():
    fi = oridir_fitindexes(_curve(DIRECTIONS, [1, 10, 4, 45, 25]))
    np.testing.assert_allclose(fi["fit_parameters"], [1, 10, 45, 25, 4], atol=0.01)
    assert fi["tuning_width"] == pytest.approx(25 * np.sqrt(np.log(4)), abs=0.01)
    # pref 11, null 5, orth just over 1 (the index is read 1 degree past the peak)
    assert fi["dir_index"] == pytest.approx(6 / 11, abs=0.01)
    assert fi["ot_index"] == pytest.approx(14 / 16, abs=0.01)
    assert 0 <= fi["dir_index_rectified"] <= 1


@pytest.mark.parametrize("angles", [np.arange(8) * 22.5, np.arange(8) * 22.5 - 90])
def test_orientation_only_curve_is_doubled(angles):
    fi = oridir_fitindexes(_curve(angles, [1, 10, 10, 45, 20]))
    assert fi["dirpref"] % 180 == pytest.approx(45, abs=0.1)
    assert fi["dir_index"] == pytest.approx(0, abs=0.01)
