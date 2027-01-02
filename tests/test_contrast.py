"""vis.contrast and vis.contrast.indexes, against the MATLAB source."""

# ruff: noqa: N803, N806

from __future__ import annotations

import numpy as np
import pytest

from vis import contrast
from vis.contrast import indexes

C = np.arange(101) / 100


def test_naka_rushton_func():
    # MATLAB: sign(c).*abs(c).^n./(abs(c).^(s*n)+c50.^(s*n))
    assert contrast.naka_rushton_func(0.3, 0.3) == pytest.approx(0.5)
    assert contrast.naka_rushton_func(-0.3, 0.3) == pytest.approx(-0.5)
    assert contrast.naka_rushton_func(0.5, 0.2, 2, 1.5) == pytest.approx(0.25 / (0.125 + 0.008))
    assert contrast.naka_rushton_func([0.0, 1], 0.5).tolist() == [0, pytest.approx(2 / 3)]


@pytest.mark.parametrize(
    ("nargout", "P"), [(2, (10, 0.45, 1, 1)), (3, (10, 0.45, 1.5, 1)), (4, (10, 0.45, 1.5, 2))]
)
def test_naka_rushton_fit(nargout, P):
    rm, *rest = P
    r = rm * contrast.naka_rushton_func(C, *rest)
    np.testing.assert_allclose(contrast.naka_rushton_fit(C, r, nargout=nargout), P, rtol=1e-4)


def test_indexes_of_a_curve():
    r = 2 + 10 * contrast.naka_rushton_func(C, 0.2)
    # the response at 0 contrast counts for c50interpolated only
    assert indexes.c50interpolated(C, r) == pytest.approx(C[r >= r[-1] / 2][0])
    assert indexes.c50interpolated(C * 100, r) == pytest.approx(100 * C[r >= r[-1] / 2][0])
    half = C[r - 2 >= (r[-1] - 2) / 2][0]
    assert indexes.contrastfit2c50(C, r) == half
    assert indexes.contrastfit2c50(C * 100, r) == 100 * half
    slope = (r[1] - r[0]) / (r[-1] - r[0]) / 0.01
    for contrasts in (C, C * 100):
        gain, where = indexes.contrastfit2relativemaximumgain(contrasts, r)
        assert gain == pytest.approx(slope)
        assert where == 0
        step = np.arange(101) > 30  # between 30 and 31 percent
        gain, where = indexes.contrastfit2relativemaximumgain(contrasts, step)
        assert gain == pytest.approx(100)
        assert where == contrasts[30]
    assert indexes.contrastfit2saturationindex(C, r) == 0
    supersaturated = 10 * contrast.naka_rushton_func(C, 0.45, 1.5, 2)
    peak = supersaturated.max()
    assert indexes.contrastfit2saturationindex(C, supersaturated) == pytest.approx(
        (peak - supersaturated[-1]) / peak
    )
    assert np.isnan(indexes.contrastfit2saturationindex(C, np.ones(101)))


def test_contrastfit2sensitivity():
    # 10*c/(0.3+c) is 2 at c = 0.075
    s, c = indexes.contrastfit2sensitivity([10, 0.3], 2)
    assert c == pytest.approx(0.075, abs=1.01e-4)
    assert s == 1 / c
    assert indexes.contrastfit2sensitivity([10, 0.3, 2], 2)[1] == pytest.approx(0.15, abs=1.01e-4)
    assert indexes.contrastfit2sensitivity([10, 0.3], 11) == (0, np.inf)


@pytest.mark.parametrize("terms", [2, 3, 4])
def test_fitindexes(terms):
    P = [10, 0.3, 1.5, 1.2][:terms]
    c = np.logspace(-1, 0, 10)
    r = P[0] * contrast.naka_rushton_func(c, *P[1:])
    resp = {"curve": np.array([c, r, 0 * r, 0 * r]), "ind": [[1, 2, 3, 4]] * 10}
    fi = indexes.fitindexes({**resp, "blankresp": [0, 0.5, 0.1]}, terms)
    np.testing.assert_allclose(fi["fit_parameters"], P, rtol=1e-3)
    assert fi["fit"].shape == (2, 101)
    assert fi["r2"] == pytest.approx(1)
    assert fi["empirical_C50"] == indexes.contrastfit2c50(*fi["fit"])
    assert fi["relative_max_gain"] == indexes.contrastfit2relativemaximumgain(*fi["fit"])[0]
    assert fi["saturation_index"] == indexes.contrastfit2saturationindex(*fi["fit"])
    expected = [
        indexes.contrastfit2sensitivity(fi["fit_parameters"], 0.5 * k)[0] for k in range(1, 11)
    ]
    np.testing.assert_array_equal(fi["sensitivity"], expected)
    # no spread of the control: as if one of 5 trials had had a response of 1
    fi = indexes.fitindexes({**resp, "blankresp": [0, 0, 0]}, terms)
    criterion = np.std([1, 0, 0, 0, 0], ddof=1)
    assert (
        fi["sensitivity"][0] == indexes.contrastfit2sensitivity(fi["fit_parameters"], criterion)[0]
    )
    with pytest.raises(ValueError, match="FITTERMS"):
        indexes.fitindexes({**resp, "blankresp": [0, 1, 1]}, 5)
