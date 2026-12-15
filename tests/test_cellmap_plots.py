"""vis.oridir.cellmap: drawing. Mirrors NDIcalc-vis-matlab's test_angleColors
and test_drawing, plus plotField on a session."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

import vis.oridir.cellmap as cellmap  # noqa: E402
from tests.conftest import X, Y  # noqa: E402


@pytest.fixture
def ax():
    fig, ax = plt.subplots()
    yield ax
    plt.close(fig)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


class TestAngleColors:
    def test_period_and_nan(self):
        c, cmap = cellmap.angleColors([0, 360, 180, np.nan], 360)
        assert c.shape == (4, 3)
        np.testing.assert_array_equal(c[0], c[1])  # 0 and 360 are the same direction
        assert not np.array_equal(c[0], c[2])
        np.testing.assert_array_equal(c[3], [0, 0, 0])  # NaN is black
        np.testing.assert_array_equal(c[0], cmap[0])

    def test_orientation_period(self):
        c, _ = cellmap.angleColors([45, 225], 180)
        np.testing.assert_array_equal(c[0], c[1])  # same orientation

    def test_the_default_map_is_matlabs_hsv(self):
        _, cmap = cellmap.angleColors([0], 360, NumColors=6)
        # hsv(6): red, yellow, green, cyan, blue, magenta
        np.testing.assert_allclose(
            cmap, [[1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 1, 1], [0, 0, 1], [1, 0, 1]], atol=1e-12
        )

    def test_a_given_color_map(self):
        c, cmap = cellmap.angleColors([0, 200], 360, ColorMap=np.array([[1, 0, 0], [0, 0, 1]]))
        np.testing.assert_array_equal(c, [[1, 0, 0], [0, 0, 1]])


class TestDrawBarsAndArrows:
    def test_bars_and_arrows(self, ax):
        # two cells, one with an arrow, plus one with no position
        h = cellmap.drawBarsAndArrows(
            ax,
            [10, 20, np.nan],
            [10, 20, 5],
            [0, 90, 45],
            [False, True, True],
            np.tile([1, 0, 0], (3, 1)),
            SymbolSize=4,
        )
        assert len(h) == 3  # bar, bar and arrow

        # direction 0 is up: the bar is horizontal
        np.testing.assert_allclose(h[0].get_ydata(), [10, 10], atol=1e-9)
        np.testing.assert_allclose(h[0].get_xdata(), [6, 14], atol=1e-9)

        # direction 90 is right: the arrow goes from the centre to the right
        np.testing.assert_allclose(h[2].get_xdata()[:2], [20, 24], atol=1e-9)
        np.testing.assert_allclose(h[2].get_ydata()[:2], [20, 20], atol=1e-9)

    def test_direction_zero_points_up_in_an_image(self, ax):
        # y increases downward in an image, so "up" is toward smaller y
        h = cellmap.drawBarsAndArrows(ax, [10], [10], [0], [True], [[1, 1, 0]], SymbolSize=4)
        np.testing.assert_allclose(h[1].get_xdata()[:2], [10, 10], atol=1e-9)
        np.testing.assert_allclose(h[1].get_ydata()[:2], [10, 6], atol=1e-9)

    def test_arrow_length_per_cell(self, ax):
        h = cellmap.drawBarsAndArrows(
            ax, [0, 0], [0, 0], [90, 90], [True, True], np.zeros((2, 3)), ArrowLength=[2, 5]
        )
        assert h[1].get_xdata()[1] == pytest.approx(2)
        assert h[3].get_xdata()[1] == pytest.approx(5)


class TestPlotSymbols:
    table = pd.DataFrame(
        {
            "x": [10.0, 20.0, 30.0],
            "y": [10.0, 20.0, 30.0],
            "directionPreference": [0.0, 90.0, 180.0],
            "directionIndex": [0.2, 0.8, 0.9],
            "visualResponseP": [0.01, 0.01, 0.5],
        }
    )

    def test_plotted_and_has_arrow(self, ax):
        T, colorbar = cellmap.plotSymbols(ax, self.table)  # noqa: N806
        assert list(T.plotted) == [True, True, False]
        assert list(T.hasArrow) == [False, True, False]
        assert colorbar is not None
        assert colorbar.ax.get_ylabel() == "Preferred direction (compass degrees)"
        assert "plotted" not in self.table.columns, "the input table is not changed"
        assert len(ax.lines) == 3  # two bars and one arrow

    def test_thresholds(self, ax):
        T, _ = cellmap.plotSymbols(  # noqa: N806
            ax, self.table, PThreshold=1, DirectionIndexThreshold=0.1
        )
        assert list(T.plotted) == [True, True, True]
        assert list(T.hasArrow) == [True, True, True]

    def test_colors(self, ax):
        cellmap.plotSymbols(ax, self.table, ColorBy="none", ShowColorbar=False)
        bar_without_arrow, bar_with_arrow = ax.lines[0], ax.lines[1]
        assert matplotlib.colors.to_rgb(bar_without_arrow.get_color()) == (0.7, 0.7, 0.7)
        assert matplotlib.colors.to_rgb(bar_with_arrow.get_color()) == (1, 1, 0)

    def test_color_by_depth(self, ax):
        T, colorbar = cellmap.plotSymbols(  # noqa: N806
            ax, self.table.assign(depth=[100.0, 200.0, 300.0]), ColorBy="depth"
        )
        assert colorbar.ax.get_ylabel() == "Depth"
        assert (colorbar.vmin, colorbar.vmax) == (100, 200)  # of the plotted cells

    def test_scale_arrow_by_index(self, ax):
        cellmap.plotSymbols(ax, self.table, ScaleArrowByIndex=True, SymbolSize=10)
        arrow = ax.lines[2]  # cell 2: direction 90, index 0.8
        assert arrow.get_xdata()[1] == pytest.approx(20 + 8)


class TestCumulativeHistogram:
    def test_two_groups(self, ax):
        h = cellmap.cumulativeHistogram(
            ax, [[0.1, 0.5, np.nan], [0.2, 0.4, 0.9]], ["a", "b"], XLabel="index"
        )
        assert len(h) == 2
        assert h[0].get_ydata()[-1] == 1
        assert len(h[0].get_xdata()) == 4  # two values and the two ends
        np.testing.assert_allclose(h[0].get_xdata(), [0, 0.1, 0.5, 1])
        np.testing.assert_allclose(h[0].get_ydata(), [0, 0.5, 1, 1])
        assert ax.get_xlabel() == "index" and ax.get_ylabel() == "Fraction of cells"
        assert [t.get_text() for t in ax.get_legend().get_texts()] == ["a (n=2)", "b (n=3)"]
        assert ax.get_xlim() == (0, 1) and ax.get_ylim() == (0, 1)

    def test_an_empty_group_is_skipped_and_values_are_clipped(self, ax):
        h = cellmap.cumulativeHistogram(ax, [[np.nan], [-0.5, 2.0]], ["none", "wide"])
        assert len(h) == 1
        np.testing.assert_allclose(h[0].get_xdata(), [0, 0, 1, 1])
        assert [t.get_text() for t in ax.get_legend().get_texts()] == ["wide (n=2)"]


class TestPlotField:
    def test_the_field_after_training(self, li2008_like):
        fig, T, im = cellmap.plotField(  # noqa: N806
            li2008_like["session"], Epoch=li2008_like["afterEpoch"], NumFrames=3
        )
        # the reference image is the mean of the first three frames
        np.testing.assert_allclose(
            im, li2008_like["movie"][:, :, 0, 0, :3].astype(float).mean(axis=2)
        )
        assert im.shape == (Y, X)
        t = T.set_index("elementName")
        # p <= 0.05: cells 1, 2, 3; direction index >= 0.5: cells 1 and 2
        assert list(t.loc[["cell_1", "cell_2", "cell_3", "cell_4"], "plotted"]) == [
            True,
            True,
            True,
            False,
        ]
        assert list(t.loc[["cell_1", "cell_2", "cell_3", "cell_4"], "hasArrow"]) == [
            True,
            True,
            False,
            False,
        ]
        ax = fig.axes[0]
        assert len(ax.images) == 1
        assert len(ax.lines) == 5  # three bars and two arrows
        assert ax.get_title() == (
            f"f576, tp | 1, {li2008_like['afterEpoch']}: 3 of 4 cells (p <= 0.05), "
            "2 with arrows (DI >= 0.5)"
        )
        # cell 1 prefers 90 (right): its arrow starts at its drift-corrected centre
        arrows = [ln for ln in ax.lines if len(ln.get_xdata()) == 6]
        starts = sorted((ln.get_xdata()[0], ln.get_ydata()[0]) for ln in arrows)
        assert starts == [(7.0, 5.5), (19.0, 9.5)]

    def test_outlines_and_options(self, li2008_like):
        fig, T, _ = cellmap.plotField(  # noqa: N806
            li2008_like["session"],
            Epoch=li2008_like["afterEpoch"],
            ShowOutlines=True,
            PThreshold=1,
            ColorBy="orientation",
        )
        assert int(T.plotted.sum()) == 4
        assert len(fig.axes[0].lines) == 4 + 4 + int(T.hasArrow.sum())  # outlines, bars, arrows

    def test_the_before_field_with_the_after_image(self, li2008_like):
        # the "before" recording has no frames here; borrow the other image
        with pytest.warns(UserWarning, match="no imageFieldRegistration"):
            fig, T, _ = cellmap.plotField(  # noqa: N806
                li2008_like["session"],
                Epoch=li2008_like["beforeEpoch"],
                ImageEpoch=li2008_like["afterEpoch"],
            )
        t = T.set_index("elementName")
        assert list(t.loc[["cell_1", "cell_2", "cell_3", "cell_4"], "plotted"]) == [
            True,
            False,
            True,
            True,
        ]
